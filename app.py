"""
=============================================================================
💼 HYBRID GRAPHRAG - Insurance Claim Assistant (Neo4j + Gemini 2.5 Flash)
=============================================================================
"""

import os
import hashlib
import inspect
import time
import streamlit as st
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

# ============================================================================
# IMPORTS: Document Processing, Graph & Vector Store, LLM
# ============================================================================
from module.file_loader import load_uploaded_files
from module.pdf_loader import load_and_chunk_pdfs
from module.embed_store import (
    load_all_documents,
    split_and_tag_chunks,
    get_embedding_model,
)

try:
    from langchain_core.documents import Document
except Exception:
    from langchain.schema import Document

# Neo4j Graph & Vector imports
from langchain_neo4j import Neo4jGraph, Neo4jVector

try:
    from langchain_experimental.graph_transformers import LLMGraphTransformer
except Exception:
    LLMGraphTransformer = None

    class LLMGraphTransformer:
        def __init__(self, llm=None):
            self.llm = llm

        def convert_to_graph_documents(self, chunks):
            return []

# Gemini 2.5 Flash LLM
from langchain_google_genai import ChatGoogleGenerativeAI

# Query backend with hybrid GraphRAG
from query_backend_graphrag import process_user_query_graphrag

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================
PDF_FOLDER_PATH = "data"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
BATCH_SIZE = 50  # Prevents HuggingFace Inference API from throwing 504 timeouts

# Neo4j connection parameters
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")

# Google Generative AI API key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ============================================================================
# STREAMLIT PAGE CONFIG & INITIALIZATION
# ============================================================================
st.set_page_config(page_title="Insurance Claim Assistant (GraphRAG)", page_icon="💼", layout="wide")
st.title("💼 Insurance Claim Assistant (Hybrid GraphRAG)")

st.sidebar.header("Configuration")
st.sidebar.write("**Neo4j Backend:** Hybrid Graph + Vector Storage")
st.sidebar.write(f"**LLM:** Gemini 2.5 Flash (Structured Outputs)")

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
def initialize_session_state():
    if "graph_db" not in st.session_state:
        st.session_state.graph_db = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "llm" not in st.session_state:
        st.session_state.llm = None
    if "chunks_preview" not in st.session_state:
        st.session_state.chunks_preview = []
    if "graph_initialized" not in st.session_state:
        st.session_state.graph_initialized = False
    if "last_query_result" not in st.session_state:
        st.session_state.last_query_result = None
    if "bm25" not in st.session_state:
        st.session_state.bm25 = None

initialize_session_state()

# ============================================================================
# NEO4J & GEMINI INITIALIZATION HELPERS
# ============================================================================
@st.cache_resource(show_spinner=False)
def _cached_gemini_llm():
    if not GOOGLE_API_KEY:
        st.error("GOOGLE_API_KEY environment variable not set. Please add it to .env")
        return None
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3,
        max_output_tokens=2048,
    )

def connect_to_neo4j():
    try:
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        database_name = os.getenv("NEO4J_DATABASE")
        
        if not all([uri, username, password, database_name]):
            raise ValueError("Missing required Neo4j credentials in your .env file.")

        graph = Neo4jGraph(
            url=uri,
            username=username,
            password=password,
            database=database_name,
            refresh_schema=False
        )
        print(f"✅ Connected successfully to database instance: {database_name}!")
        return graph, True
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return None, False

# ----------------------------------------------------------------------------
# 🛠️ FIXED BATCHED INITIALIZATION: Bypasses the Hugging Face 504 Timeout
# ----------------------------------------------------------------------------
def initialize_vector_index(graph: Neo4jGraph, llm_instance, chunks: Optional[List[Document]] = None):
    try:
        embedding_model = get_embedding_model()
        
        if chunks:
            total_chunks = len(chunks)
            vector_store = None
            
            # Setup visual feedback in Streamlit dashboard for the chunks
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Ingest to Neo4j using safe batch sizing allocations
            for i in range(0, total_chunks, BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
                status_text.text(f"📦 Embedding and uploading chunks {i} to {min(i + BATCH_SIZE, total_chunks)} of {total_chunks}...")
                
                try:
                    if i == 0:
                        vector_store = Neo4jVector.from_documents(
                            documents=batch,
                            embedding=embedding_model,
                            url=NEO4J_URI,
                            username=NEO4J_USERNAME,
                            password=NEO4J_PASSWORD,
                            database=NEO4J_DATABASE,
                            index_name="insurance_chunks_vector",
                            node_label="Chunk",
                            
                        )
                    else:
                        vector_store.add_documents(batch)
                    
                    # Update Progress Indicator UI smoothly
                    progress_bar.progress(min((i + BATCH_SIZE) / total_chunks, 1.0))
                    time.sleep(1.5)  # Cooldown padding to reset the serverless gateway rate counter
                    
                except Exception as batch_err:
                    status_text.text(f"⚠️ Network stuttered at chunk range {i}. Pausing for a clear retry execution...")
                    time.sleep(5)
                    if i == 0:
                        vector_store = Neo4jVector.from_documents(
                            batch, embedding_model, url=NEO4J_URI, username=NEO4J_USERNAME,
                            password=NEO4J_PASSWORD, database=NEO4J_DATABASE,
                            index_name="insurance_chunks_vector", node_label="Chunk", refresh_schema=False
                        )
                    else:
                        vector_store.add_documents(batch)
            
            status_text.empty()
            progress_bar.empty()
            return vector_store

        # Connection logic for pre-existing cloud vector space structures
        try:
            vector_store = Neo4jVector.from_existing_index(
                embedding=embedding_model,
                index_name="insurance_chunks_vector",
                url=NEO4J_URI,
                username=NEO4J_USERNAME,
                password=NEO4J_PASSWORD,
                database=NEO4J_DATABASE,
                text_node_properties=["text"],
            )
            return vector_store
        except Exception:
            vector_store = Neo4jVector.from_existing_graph(
                embedding=embedding_model,
                node_label="Chunk",
                embedding_node_property="embedding",
                text_node_properties=["text"],
                url=NEO4J_URI,
                username=NEO4J_USERNAME,
                password=NEO4J_PASSWORD,
                database=NEO4J_DATABASE,
                index_name="insurance_chunks_vector",
            )
            return vector_store
            
    except Exception as e:
        st.warning(f"Could not initialize vector index: {e}")
        return None

st.sidebar.header("Data source")
data_option = st.sidebar.radio("Choose data:", ("Use sample dataset (data/)", "Upload my documents"))

# ============================================================================
# GRAPH & VECTOR CONSTRUCTION FUNCTIONS
# ============================================================================
def files_fingerprint(uploaded_files):
    m = hashlib.sha256()
    for f in uploaded_files:
        m.update(f.name.encode() + b"::" + f.getbuffer()[:1024])
    return m.hexdigest()

@st.cache_resource(show_spinner=False)
def _cached_embedding_model():
    return get_embedding_model()

def load_or_build_sample_index_graphrag():
    try:
        if st.session_state.graph_db is None or not st.session_state.graph_initialized:
            with st.spinner("Connecting to Neo4j..."):
                graph, success = connect_to_neo4j()
                if not success:
                    return None, None, [], "Failed to connect to Neo4j"
                st.session_state.graph_db = graph
        else:
            graph = st.session_state.graph_db

        try:
            existing_nodes = graph.query("MATCH (n) RETURN COUNT(n) as count")
            if existing_nodes and existing_nodes[0]['count'] > 0:
                st.info("Found existing Neo4j knowledge graph — using it.")
                if st.session_state.vector_store is None:
                    llm = st.session_state.llm or _cached_gemini_llm()
                    vector_store = initialize_vector_index(graph, llm)
                    st.session_state.vector_store = vector_store
                return graph, st.session_state.vector_store, [], "loaded"
        except Exception:
            pass

        st.info("Loading PDFs from data/ and building hybrid graph+vector index...")
        raw_docs = load_all_documents(PDF_FOLDER_PATH)
        chunks = split_and_tag_chunks(raw_docs)

        if not chunks:
            return None, None, [], "No documents found in data/"

        try:
            if BM25Okapi is not None:
                tokenized_texts = [c.page_content.lower().split() for c in chunks]
                bm25_obj = BM25Okapi(tokenized_texts)
                st.session_state.bm25 = {"bm25": bm25_obj, "docs": chunks, "tokenized": tokenized_texts}
        except Exception as e:
            st.warning(f"BM25 index build failed: {e}")

        llm = st.session_state.llm or _cached_gemini_llm()
        if llm is None:
            return None, None, [], "Failed to initialize Gemini LLM"
        st.session_state.llm = llm

        st.info("Extracting entities and relationships using Gemini 2.5 Flash...")
        transformer = LLMGraphTransformer(llm=llm)

        graph_documents = []
        for idx, chunk in enumerate(chunks):
            try:
                graph_doc = transformer.convert_to_graph_documents([chunk])
                if graph_doc:
                    graph_documents.extend(graph_doc)
                if (idx + 1) % 10 == 0:
                    st.write(f"  ✓ Processed {idx + 1}/{len(chunks)} chunks")
            except Exception as e:
                st.warning(f"Could not extract graph for chunk {idx}: {e}")
                continue

        st.info(f"Merging {len(graph_documents)} graph documents into Neo4j...")
        try:
            graph.add_graph_documents(graph_documents)
            st.session_state.graph_initialized = True
        except Exception as e:
            st.warning(f"Issue merging some documents: {e}")

        st.info("Building vector index within Neo4j...")
        vector_store = initialize_vector_index(graph, llm, chunks=chunks)
        st.session_state.vector_store = vector_store

        st.session_state.chunks_preview = chunks[:5]
        return graph, vector_store, chunks, "built"

    except Exception as e:
        st.error(f"Error while building hybrid graph+vector index: {e}")
        import traceback
        st.write(traceback.format_exc())
        return None, None, [], "error"

def build_index_from_uploaded_text_graphrag(text: str, llm_instance):
    chunks = []
    i = 0
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP
    
    while start < len(text):
        chunk_text = text[start:start + CHUNK_SIZE].strip()
        chunks.append(Document(
            page_content=chunk_text,
            metadata={"source": "uploaded", "chunk_id": i}
        ))
        i += 1
        start += step

    if not chunks:
        return None, None, []

    try:
        if st.session_state.graph_db is None:
            graph, success = connect_to_neo4j()
            if not success:
                return None, None, chunks
            st.session_state.graph_db = graph
        else:
            graph = st.session_state.graph_db

        transformer = LLMGraphTransformer(llm=llm_instance)
        graph_documents = []
        
        for chunk in chunks:
            try:
                graph_doc = transformer.convert_to_graph_documents([chunk])
                if graph_doc:
                    graph_documents.extend(graph_doc)
            except Exception as e:
                st.warning(f"Could not extract graph: {e}")
                continue

        if graph_documents:
            graph.add_graph_documents(graph_documents)
            st.session_state.graph_initialized = True

        vector_store = initialize_vector_index(graph, llm_instance, chunks=chunks)
        
        st.session_state.chunks_preview = chunks[:5]
        st.session_state.vector_store = vector_store

        try:
            if BM25Okapi is not None:
                tokenized_texts = [c.page_content.lower().split() for c in chunks]
                bm25_obj = BM25Okapi(tokenized_texts)
                st.session_state.bm25 = {"bm25": bm25_obj, "docs": chunks, "tokenized": tokenized_texts}
        except Exception as e:
            st.warning(f"BM25 build for uploads failed: {e}")

        return graph, vector_store, chunks

    except Exception as e:
        st.error(f"Error building graph from uploaded text: {e}")
        return None, None, chunks

# ============================================================================
# UI: DATA LOADING SECTION
# ============================================================================
if data_option == "Use sample dataset (data/)":
    if st.session_state.vector_store is None:
        with st.spinner("Loading and processing sample dataset into hybrid graph+vector index..."):
            try:
                graph_db, vector_db, chunks, status = load_or_build_sample_index_graphrag()
                st.session_state.graph_db = graph_db
                st.session_state.vector_store = vector_db
                
                if graph_db and vector_db:
                    st.success(f"✅ Hybrid index ready ({status}).")
                else:
                    st.error("Failed to initialize hybrid index.")
            except Exception as e:
                st.error(f"Could not prepare hybrid index: {e}")
    
    # Display statistics if database connects cleanly
    if st.session_state.graph_db:
        try:
            node_count = st.session_state.graph_db.query("MATCH (n) RETURN COUNT(n) as count")[0]['count']
            rel_count = st.session_state.graph_db.query("MATCH (n)-[r]-(m) RETURN COUNT(r) as count")[0]['count']
            st.markdown(f"**Graph Statistics:** {node_count} nodes, {rel_count} relationships")
        except Exception:
            pass

else:
    st.info("Upload PDF / DOCX / EML / TXT files (multiple allowed).")
    uploaded_files = st.file_uploader(
        "Upload files", 
        type=["pdf", "docx", "eml", "txt"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        fingerprint = files_fingerprint(uploaded_files)
        st.write(f"Files uploaded — fingerprint `{fingerprint[:12]}...`")
        
        with st.spinner("Reading and processing uploaded files into hybrid graph+vector index..."):
            try:
                all_text = load_uploaded_files(uploaded_files)
                if not all_text.strip():
                    st.error("No readable text was extracted from uploaded files.")
                else:
                    llm = st.session_state.llm or _cached_gemini_llm()
                    graph_db, vector_db, chunks = build_index_from_uploaded_text_graphrag(all_text, llm)
                    
                    if graph_db and vector_db:
                        st.session_state.graph_db = graph_db
                        st.session_state.vector_store = vector_db
                        st.success(f"✅ Created hybrid index from uploads ({len(chunks)} chunks).")
            except Exception as e:
                st.error(f"Failed to process uploaded files: {e}")

st.markdown("---")
st.subheader("Ask a question about the policy")
user_query = st.text_area("Enter your query here", height=120)

# ============================================================================
# QUERY EXECUTION WITH HYBRID RETRIEVAL
# ============================================================================
if st.button("🔍 Run Query"):
    if st.session_state.graph_db is None or st.session_state.vector_store is None:
        st.warning("⚠️ Please load a dataset (sample or upload files) before running a query.")
    elif not user_query.strip():
        st.warning("⚠️ Please enter a query.")
    else:
        with st.spinner("Processing query with Hybrid GraphRAG engine..."):
            try:
                llm = st.session_state.llm or _cached_gemini_llm()
                if llm is None:
                    st.error("LLM not initialized. Check GOOGLE_API_KEY.")
                else:
                    result = process_user_query_graphrag(
                        user_query,
                        st.session_state.graph_db,
                        st.session_state.vector_store,
                        llm,
                        bm25_index=st.session_state.get("bm25")
                    )

                    if isinstance(result, dict):
                        if result.get("success"):
                            st.success("✅ Query processed successfully")
                            st.markdown("**Rephrased Query:**")
                            st.write(result.get("rephrased_query", "N/A"))

                            st.markdown("**Extracted Entities (Structured):**")
                            if "structured_entities" in result:
                                st.json(result["structured_entities"])
                            else:
                                st.write("No structured entities extracted.")

                            st.markdown("**Decision (Gemini Structured Output):**")
                            st.json(result.get("response_json", {}))

                            st.markdown("**Retrieved Source Clauses (via Hybrid Search):**")
                            sources = result.get("sources", [])
                            for i, source in enumerate(sources[:6]):
                                st.write(f"--- Source {i+1} ---")
                                if isinstance(source, dict):
                                    st.write(f"**Type:** {source.get('type', 'unknown')}")
                                    st.write(f"**Content:** {source.get('content', '')[:800]}")
                                else:
                                    st.write(source[:800])

                            if "graph_context" in result:
                                st.markdown("**Graph Traversal Context (2-hop neighbors):**")
                                st.json(result["graph_context"])
                        else:
                            st.error("❌ Query processing failed")
                            st.text(result.get("error", "Unknown error"))
                    else:
                        st.write(result)
            except Exception as e:
                st.error(f"Unexpected error while querying: {e}")