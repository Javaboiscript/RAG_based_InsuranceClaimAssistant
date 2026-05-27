"""
=============================================================================
🔗 HYBRID GRAPHRAG QUERY BACKEND - Neo4j + Gemini 2.5 Flash
=============================================================================

This module implements the query processing pipeline for Hybrid GraphRAG:

1. ENTITY EXTRACTION: Gemini 2.5 Flash extracts structured query metadata
2. HYBRID RETRIEVAL: 
   - Vector search: Find 3 semantically similar chunks
   - Graph traversal: Follow entity relationships 2 hops from matched chunks
   - Result fusion: Combine vector + graph results for comprehensive context
3. STRUCTURED OUTPUT: Gemini's native structured output mode enforces JSON schema
   for entities and decisions, eliminating regex parsing

Key Features:
  - Cypher-based graph queries for entity relationships
  - Native Gemini structured outputs (JSON schema enforcement)
  - Hybrid context combining semantic + graph information
  - Full traceability of decision logic with source reference
"""

import os
import json
import re
from typing import Dict, Any, List, Optional, Tuple
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain

# Neo4j graph querying
from langchain_neo4j import Neo4jGraph, Neo4jVector

# Gemini LLM (already imported in main app)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# ============================================================================
# PYDANTIC MODELS FOR STRUCTURED OUTPUT
# ============================================================================
# These models enforce the JSON schema that Gemini 2.5 Flash will respect

class ExtractedEntities(BaseModel):
    """Structured entity extraction from query."""
    age: Optional[str] = Field(default="N/A", description="Patient/claimant age")
    procedure: Optional[str] = Field(default="N/A", description="Medical procedure or treatment")
    location: Optional[str] = Field(default="N/A", description="Geographic location of procedure")
    duration_days: Optional[int] = Field(default=None, description="Policy duration or days since purchase")

class ClaimDecision(BaseModel):
    """Structured claim decision output."""
    claim_status: str = Field(description="'Approved', 'Denied', or 'Conditional'")
    confidence_score: float = Field(description="0.0 to 1.0 confidence in decision")
    primary_reason: str = Field(description="Main clause supporting the decision")
    supporting_clauses: List[str] = Field(default_factory=list, description="List of relevant clause references")
    payout_amount: Optional[str] = Field(default="N/A", description="Estimated payout or 'Not specified'")
    explanation: str = Field(description="Detailed explanation of the decision")

# ============================================================================
# HYBRID RETRIEVAL ENGINE
# ============================================================================

class HybridRetriever:
    """
    Combines vector search, BM25 (optional) and graph traversal for comprehensive retrieval.

    The retriever accepts an optional BM25 index (as a dict with keys `bm25`, `docs`, `tokenized`) and
    fuses candidates from BM25 and vector search, runs 2-hop graph traversal for context enrichment,
    applies entity-based boosting, then returns a ranked list of Documents plus graph_context.
    """

    def __init__(self, graph: Neo4jGraph, vector_store: Neo4jVector, bm25_index: Optional[Dict[str, Any]] = None):
        self.graph = graph
        self.vector_store = vector_store
        self.bm25_index = bm25_index

    def retrieve_hybrid(self, query: str, entities: Dict[str, Any], top_k: int = 5) -> Tuple[List[Document], Dict[str, Any]]:
        import numpy as _np

        try:
            # ---------- Phase 1: Vector candidates ----------
            vector_docs = []
            vector_scores = []
            try:
                vector_docs = self.vector_store.similarity_search(query, k=top_k)
                # If the vector store returns scored tuples, try to extract scores
                if vector_docs and isinstance(vector_docs[0], tuple):
                    docs_only = [t[0] for t in vector_docs]
                    scores_only = [float(t[1]) for t in vector_docs]
                    vector_docs = docs_only
                    vector_scores = scores_only
                else:
                    # fallback: use positional reciprocal as heuristic
                    vector_scores = [1.0 / (i + 1) for i in range(len(vector_docs))]
            except Exception as e:
                print(f"Vector search error: {e}")

            # ---------- Phase 2: BM25 candidates (optional) ----------
            bm25_docs = []
            bm25_scores = []
            if self.bm25_index:
                try:
                    bm25 = self.bm25_index.get("bm25")
                    tokenized_query = query.lower().split()
                    scores = _np.array(bm25.get_scores(tokenized_query))
                    top_idxs = _np.argsort(scores)[::-1][:top_k]
                    for idx in top_idxs:
                        bm25_docs.append(self.bm25_index["docs"][int(idx)])
                        bm25_scores.append(float(scores[int(idx)]))
                except Exception as e:
                    print(f"BM25 retrieval error: {e}")

            # ---------- Phase 3: Merge candidates ----------
            merged = {}

            def _add_candidates(docs, scores, label):
                for d, s in zip(docs, scores):
                    key = d.page_content[:200]
                    if key not in merged:
                        merged[key] = {"doc": d, "vector_score": 0.0, "bm25_score": 0.0, "sources": set()}
                    merged[key][f"{label}_score"] = merged[key].get(f"{label}_score", 0.0) + float(s)
                    merged[key]["sources"].add(label)

            _add_candidates(vector_docs, vector_scores, "vector")
            _add_candidates(bm25_docs, bm25_scores, "bm25")

            merged_list = list(merged.values())

            # ---------- Phase 4: Graph traversal to enrich context ----------
            graph_context = {"entities": {}, "relationships": []}
            for entry in merged_list[: top_k * 2]:
                doc = entry["doc"]
                try:
                    cypher_query = """
                    MATCH (chunk:Chunk {page_content: $chunk_text})
                    OPTIONAL MATCH (chunk)-[r1]-(entity1:Entity)
                    OPTIONAL MATCH (entity1)-[r2]-(entity2:Entity)
                    RETURN collect(DISTINCT entity1.name) as direct_entities,
                           collect(DISTINCT entity2.name) as two_hop_entities
                    LIMIT 50
                    """
                    result = self.graph.query(cypher_query, {"chunk_text": doc.page_content[:200]})
                    if result:
                        graph_context[doc.metadata.get("source", "unknown")] = {
                            "direct": result[0].get("direct_entities", []),
                            "two_hop": result[0].get("two_hop_entities", []),
                        }
                except Exception as e:
                    # continue with partial graph context
                    print(f"Graph traversal error: {e}")

            # ---------- Phase 5: Entity-based boosting ----------
            for entry in merged_list:
                d = entry["doc"]
                content = d.page_content.lower()
                boost = 0.0
                if entities.get("procedure") and entities["procedure"] != "N/A":
                    proc = entities["procedure"].lower()
                    if proc in content:
                        boost += 2.0
                    if "surgery" in proc and any(s in content for s in ["surgery", "surgical", "operation"]):
                        boost += 1.0
                if entities.get("location") and entities["location"] != "N/A":
                    if entities["location"].lower() in content:
                        boost += 1.0
                if entities.get("duration_days"):
                    if "waiting period" in content or "days" in content:
                        boost += 0.5
                entry["entity_boost"] = boost

            # ---------- Phase 6: Normalize and combine scores ----------
            vec_arr = _np.array([e.get("vector_score", 0.0) for e in merged_list], dtype=float)
            bm_arr = _np.array([e.get("bm25_score", 0.0) for e in merged_list], dtype=float)
            ent_arr = _np.array([e.get("entity_boost", 0.0) for e in merged_list], dtype=float)

            def _minmax(a):
                if a.size == 0:
                    return a
                if a.max() - a.min() > 0:
                    return (a - a.min()) / (a.max() - a.min())
                return a

            vec_n = _minmax(vec_arr)
            bm_n = _minmax(bm_arr)
            ent_n = _minmax(ent_arr)

            # Tunable weights
            w_vec, w_bm25, w_ent = 0.6, 0.3, 0.1

            combined = w_vec * vec_n + w_bm25 * bm_n + w_ent * ent_n

            for i, e in enumerate(merged_list):
                e["combined_score"] = float(combined[i])

            merged_list.sort(key=lambda x: x.get("combined_score", 0.0), reverse=True)

            # Return top-k Documents and graph_context
            top_docs = [e["doc"] for e in merged_list[:top_k]]
            return top_docs, graph_context

        except Exception as e:
            print(f"Hybrid retrieval error: {e}")
            return [], {}

# ============================================================================
# ENTITY EXTRACTION WITH STRUCTURED OUTPUT
# ============================================================================

def extract_entities_structured(query: str, llm: ChatGoogleGenerativeAI) -> Dict[str, Any]:
    """
    Extract structured entities using Gemini 2.5 Flash's native structured output.
    
    This uses JsonOutputParser to enforce the ExtractedEntities schema,
    ensuring Gemini always returns valid JSON matching our structure.
    """
    try:
        # Create structured output parser
        parser = JsonOutputParser(pydantic_object=ExtractedEntities)
        
        # Extraction prompt
        entity_prompt = PromptTemplate(
            template="""Extract the following structured fields from the user's insurance claim query.
            
Query: "{user_query}"

Extract and return ONLY valid JSON matching this format:
{{
  "age": "<age in years or 'N/A'>",
  "procedure": "<medical procedure or 'N/A'>",
  "location": "<location or 'N/A'>",
  "duration_days": <number of days or null>
}}

IMPORTANT: Return ONLY valid JSON, no markdown, no extra text.
""",
            input_variables=["user_query"]
        )
        
        # Create chain with structured output
        entity_chain = entity_prompt | llm | parser
        
        # Execute extraction
        entities = entity_chain.invoke({"user_query": query})
        
        # Convert Pydantic model to dict
        return entities.dict() if hasattr(entities, 'dict') else entities
    
    except Exception as e:
        print(f"Entity extraction error: {e}")
        # Return default empty entities
        return {
            "age": "N/A",
            "procedure": "N/A",
            "location": "N/A",
            "duration_days": None
        }

# ============================================================================
# CLAIM DECISION WITH STRUCTURED OUTPUT
# ============================================================================

# def make_structured_decision(
#     query: str,
#     rephrased_query: str,
#     entities: Dict[str, Any],
#     retrieved_context: str,
#     graph_context: Dict[str, Any],
#     llm: ChatGoogleGenerativeAI
# ) -> Dict[str, Any]:
#     """
#     Generate a structured claim decision using Gemini 2.5 Flash's JSON mode.
    
#     This enforces the ClaimDecision schema, ensuring we get properly formatted
#     decisions with all required fields.
#     """
#     try:
#         # Create structured output parser for decisions
#         parser = JsonOutputParser(pydantic_object=ClaimDecision)
        
#         # Build decision prompt with all context
#         decision_prompt = PromptTemplate(
#             template="""You are an expert **Insurance Claim Decision System**.

# **Query Details:**
# - Original Query: {user_query}
# - Rephrased Query: {rephrased_query}
# - Extracted Entities: Age={age}, Procedure={procedure}, Location={location}, Duration={duration_days} days

# **Policy Context (Retrieved Clauses):**
# {retrieved_context}

# **Graph Context (Entity Relationships):**
# {graph_context}

# ---

# **Your Task:**
# Analyze the claim against the policy clauses and make a decision.

# Decision Requirements:
# 1. claim_status: Must be exactly 'Approved', 'Denied', or 'Conditional'
# 2. confidence_score: Your confidence (0.0 to 1.0) based on clause clarity
# 3. primary_reason: The main clause supporting your decision (quote exact clause reference)
# 4. supporting_clauses: List of other relevant clause references
# 5. payout_amount: Extract or estimate payout from policy, or 'Not specified'
# 6. explanation: Detailed reasoning with clause references

# Return ONLY valid JSON matching the structure below, no markdown, no extra text:
# {{
#   "claim_status": "Approved|Denied|Conditional",
#   "confidence_score": 0.85,
#   "primary_reason": "Clause X.Y states...",
#   "supporting_clauses": ["Clause A", "Clause B"],
#   "payout_amount": "$XXX or Not specified",
#   "explanation": "Detailed reasoning..."
# }}
# """,
#             input_variables=[
#                 "user_query",
#                 "rephrased_query",
#                 "age",
#                 "procedure",
#                 "location",
#                 "duration_days",
#                 "retrieved_context",
#                 "graph_context"
#             ]
#         )
        
#         # Create chain with structured output
#         decision_chain = decision_prompt | llm | parser
        
#         # Execute decision
#         decision = decision_chain.invoke({
#             "user_query": query,
#             "rephrased_query": rephrased_query,
#             "age": entities.get("age", "N/A"),
#             "procedure": entities.get("procedure", "N/A"),
#             "location": entities.get("location", "N/A"),
#             "duration_days": entities.get("duration_days", "N/A"),
#             "retrieved_context": retrieved_context[:3000],  # Limit context size
#             "graph_context": json.dumps(graph_context, default=str)[:1000]  # Limit to prevent token overflow
#         })
        
#         # Convert to dict
#         return decision.dict() if hasattr(decision, 'dict') else decision
    
#     except Exception as e:
#         print(f"Decision generation error: {e}")
#         return {
#             "claim_status": "Conditional",
#             "confidence_score": 0.5,
#             "primary_reason": "Unable to analyze fully",
#             "supporting_clauses": [],
#             "payout_amount": "Requires manual review",
#             "explanation": f"Error during processing: {str(e)}"
#         }

# import json

def make_structured_decision(
    query: str,
    rephrased_query: str,
    entities: Dict[str, Any],
    retrieved_context: str,
    graph_context: Dict[str, Any],
    llm: ChatGoogleGenerativeAI
) -> Dict[str, Any]:
    """
    Generate a structured claim decision using Gemini 2.5 Flash's JSON mode.
    Optimized for natural, scenario-applied, non-robotic synthesis.
    """
    try:
        # Create structured output parser for decisions
        parser = JsonOutputParser(pydantic_object=ClaimDecision)
        
        # Build decision prompt with all context
        decision_prompt = PromptTemplate(
            template="""You are an expert, empathetic **Insurance Claim Decision Specialist**. Your job is to evaluate whether a claim query is supported by the policy documentation.

**Query Details:**
- Original Claim Query: {user_query}
- Clarified Intent: {rephrased_query}
- Extracted Scenario Variables: Age={age}, Procedure={procedure}, Location={location}, Duration={duration_days} days

**Policy Document Text Fragments:**
{retrieved_context}

**Knowledge Graph Semantic Paths:**
{graph_context}

---

### YOUR INSTRUCTIONS:
Analyze the specific situation using both the exact policy rules and the connected entity graph paths. Formulate a professional judgment.

When generating the fields below, adhere strictly to these professional tone rules:
1. **No Logical Programmatic Blueprints:** Do NOT say things like "If conditions X, Y, and Z are provided...". Talk directly about the specific procedure, user details, and timelines provided in the query details.
2. **Apply the Rules Directly:** Instead of lazily listing out the policy exclusions as a checklist, actively project them onto the user's situation. (e.g., instead of "The policy has a 30-day waiting period for illnesses," write: "Because the surgery occurred 20 days after policy inception, it falls within the 30-day waiting period exception clause.")
3. **Be Definitive Yet Accessible:** Provide a smooth, authoritative narrative explanation. Write in clear, complete sentences like a helpful customer service lead, not an API validation schema.

Return ONLY valid JSON matching the structure below, no markdown formatting wrappers, no extra conversational preamble:
{{
  "claim_status": "Approved|Denied|Conditional",
  "confidence_score": 0.95,
  "primary_reason": "Provide a single-sentence direct reference to the core governing rule (e.g., 'Clause 4.2 explicitly limits pre-existing conditions within the initial 90 days').",
  "supporting_clauses": ["List explicit clause headers or tags used here"],
  "payout_amount": "$XXX, Co-pay percentage, or 'Not explicitly stated in provided fragments'",
  "explanation": "Write a highly conversational, fluid paragraph directly synthesizing the facts. Explicitly explain exactly how the timelines, medical definitions, and conditions impact their situation, addressing them as an applicant."
}}
""",
            input_variables=[
                "user_query",
                "rephrased_query",
                "age",
                "procedure",
                "location",
                "duration_days",
                "retrieved_context",
                "graph_context"
            ]
        )
        
        # Create chain with structured output
        decision_chain = decision_prompt | llm | parser
        
        # Execute decision
        decision = decision_chain.invoke({
            "user_query": query,
            "rephrased_query": rephrased_query,
            "age": entities.get("age", "N/A"),
            "procedure": entities.get("procedure", "N/A"),
            "location": entities.get("location", "N/A"),
            "duration_days": entities.get("duration_days", "N/A"),
            "retrieved_context": retrieved_context[:3000],  # Limit context size
            "graph_context": json.dumps(graph_context, default=str)[:1000]  # Limit to prevent token overflow
        })
        
        # Convert to dict
        return decision.dict() if hasattr(decision, 'dict') else decision
    
    except Exception as e:
        print(f"Decision generation error: {e}")
        return {
            "claim_status": "Conditional",
            "confidence_score": 0.5,
            "primary_reason": "Unable to analyze fully",
            "supporting_clauses": [],
            "payout_amount": "Requires manual review",
            "explanation": f"Error during processing: {str(e)}"
        }
# ============================================================================
# MAIN QUERY PROCESSING FUNCTION
# ============================================================================

def process_user_query_graphrag(
    raw_query: str,
    graph_db: Neo4jGraph,
    vector_store: Neo4jVector,
    llm: ChatGoogleGenerativeAI,
    bm25_index: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Complete GraphRAG query pipeline:
    
    1. Rephrase user query for clarity
    2. Extract structured entities (Gemini structured output)
    3. Hybrid retrieval: vector search + graph traversal
    4. Generate structured decision (Gemini JSON mode)
    5. Return complete result with traceability
    """
    try:
        # ========== STEP 1: REPHRASE QUERY ==========
        rephrase_prompt = PromptTemplate.from_template(
            """You are an internal analytical assistant. Your job is to translate a raw user insurance query into a search-optimized query for a Vector and Graph database. 

CRITICAL: Do NOT ask the user for more information, do NOT create a checklist of missing parameters, and do NOT turn this into a conditional questionnaire. Instead, identify the core medical/legal event and the timeline facts already provided, and frame it as a direct lookup question.

Original Query: "{user_query}"

Optimized Database Search Query:"""
        )
        rephrase_chain = LLMChain(llm=llm, prompt=rephrase_prompt)
        rephrased_query = rephrase_chain.run({"user_query": raw_query}).strip()
        
        # ========== STEP 2: EXTRACT STRUCTURED ENTITIES ==========
        entities = extract_entities_structured(raw_query, llm)
        
        # ========== STEP 3: HYBRID RETRIEVAL ==========
        retriever = HybridRetriever(graph_db, vector_store, bm25_index=bm25_index)
        retrieved_docs, graph_context = retriever.retrieve_hybrid(rephrased_query, entities)
        
        # Build context string from retrieved documents
        retrieved_context = "\n\n".join([
            f"[{doc.metadata.get('source', 'Unknown')}] {doc.page_content}"
            for doc in retrieved_docs
        ])
        
        # ========== STEP 4: MAKE STRUCTURED DECISION ==========
        decision = make_structured_decision(
            raw_query,
            rephrased_query,
            entities,
            retrieved_context,
            graph_context,
            llm
        )
        
        # ========== STEP 5: BUILD RESPONSE ==========
        return {
            "success": True,
            "rephrased_query": rephrased_query,
            "structured_entities": entities,
            "response_json": decision,
            "sources": [{"type": "vector_search", "content": doc.page_content} for doc in retrieved_docs],
            "graph_context": graph_context,
            "error": None
        }
    
    except Exception as e:
        print(f"Query processing error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e),
            "rephrased_query": raw_query,
            "structured_entities": {},
            "response_json": {}
        }
