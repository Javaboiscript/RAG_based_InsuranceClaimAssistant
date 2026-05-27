from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict
import os
from dotenv import load_dotenv

# Neo4j graph and vector store
from langchain_neo4j import Neo4jGraph, Neo4jVector

# Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI

# Query backend
from query_backend_graphrag import process_user_query_graphrag

# Load environment variables
load_dotenv()

app = FastAPI()

# Initialize Neo4j and LLM once on startup
@app.on_event("startup")
async def startup_event():
    global graph_db, vector_store, llm
    
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USERNAME")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")
    google_api_key = os.getenv("GOOGLE_API_KEY")
    
    # Initialize Neo4j graph
    graph_db = Neo4jGraph(url=neo4j_uri, username=neo4j_user, password=neo4j_pass, database="neo4j")
    
    # Initialize Neo4j vector store (for hybrid retrieval)
    vector_store = Neo4jVector.from_existing_graph(
        embedding=None,  # Using endpoint embeddings from query_backend_graphrag
        graph=graph_db,
        index_name="insurance_embedding_index",
        embedding_node_property="embedding",
        text_node_property="text",
    )
    
    # Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=google_api_key,
        temperature=0.3
    )

# Define request body model
class QueryRequest(BaseModel):
    query: str

@app.post("/process_query")
async def handle_query(request: QueryRequest):
    # Call query processing function with all required arguments
    result: Dict[str, Any] = process_user_query_graphrag(
        raw_query=request.query,
        graph_db=graph_db,
        vector_store=vector_store,
        llm=llm,
        bm25_index=None
    )

    # Return the JSON-serializable dictionary as response
    return result
