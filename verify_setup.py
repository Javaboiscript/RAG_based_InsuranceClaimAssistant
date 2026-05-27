#!/usr/bin/env python3
"""
Setup Verification Script for Hybrid GraphRAG
Verifies all dependencies, configurations, and connections are properly set up.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")

def print_check(status, message):
    symbol = "✅" if status else "❌"
    print(f"{symbol} {message}")

def check_environment():
    """Check environment configuration."""
    print_header("1. ENVIRONMENT CONFIGURATION")
    
    env_file = Path(".env")
    if not env_file.exists():
        print_check(False, ".env file not found")
        print("   → Run: cp .env.example .env")
        return False
    
    print_check(True, ".env file exists")
    
    load_dotenv()
    
    google_key = os.getenv("GOOGLE_API_KEY")
    if not google_key:
        print_check(False, "GOOGLE_API_KEY not set in .env")
        print("   → Add your Gemini API key to .env")
        return False
    
    print_check(True, "GOOGLE_API_KEY is configured")
    
    neo4j_uri = os.getenv("NEO4J_URI")
    if not neo4j_uri:
        print_check(False, "NEO4J_URI not set in .env")
        return False
    
    print_check(True, f"NEO4J_URI configured: {neo4j_uri}")
    
    neo4j_user = os.getenv("NEO4J_USERNAME")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")
    
    if not neo4j_user or not neo4j_pass:
        print_check(False, "Neo4j credentials not set")
        return False
    
    print_check(True, f"Neo4j credentials configured (user: {neo4j_user})")
    
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        print_check(False, "HUGGINGFACEHUB_API_TOKEN not set in .env")
        print("   → Get your token from https://huggingface.co/settings/tokens")
        print("   → Add it to your .env file")
        return False
    
    print_check(True, "HUGGINGFACEHUB_API_TOKEN is configured")
    
    return True

def check_dependencies():
    """Check Python dependencies."""
    print_header("2. PYTHON DEPENDENCIES")
    
    required_packages = [
        ("streamlit", "Streamlit framework"),
        ("langchain", "LangChain core"),
        ("langchain_google_genai", "Gemini integration"),
        ("langchain_neo4j", "Neo4j integration"),
        ("langchain_huggingface", "HuggingFace embeddings API"),
        ("langchain_community", "LangChain community utilities"),
        ("neo4j", "Neo4j Python driver"),
        ("PyPDF2", "PDF processing"),
        ("pdfplumber", "PDF text extraction"),
        ("docx", "DOCX processing"),
        ("rank_bm25", "BM25 ranking"),
        ("pydantic", "Data validation"),
    ]
    
    all_ok = True
    for package, description in required_packages:
        try:
            __import__(package.replace("-", "_").replace(".", "_"))
            print_check(True, f"{description} ({package})")
        except Exception as e:
            message = f"{description} ({package}) - NOT INSTALLED"
            if isinstance(e, ImportError):
                message = f"{description} ({package}) - NOT INSTALLED"
            else:
                message = f"{description} ({package}) - failed to import: {e}"
            print_check(False, message)
            all_ok = False
    
    if not all_ok:
        print("\n⚠️  Missing dependencies detected!")
        print("   → Run: pip install -r requirements_graphrag.txt")
    
    return all_ok

def check_neo4j_connection():
    """Test Neo4j connection."""
    print_header("3. NEO4J CONNECTION TEST")
    
    try:
        from langchain_neo4j import Neo4jGraph
        
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        username = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")
        
        if not password:
            print_check(False, "Neo4j password not configured")
            return False
        
        print(f"  Attempting to connect to {uri}...")
        graph = Neo4jGraph(url=uri, username=username, password=password)
        
        # Test query
        result = graph.query("RETURN 'Connected!' as message")
        print_check(True, f"Neo4j connection successful: {result[0]['message']}")
        
        # Check node/relationship counts
        nodes = graph.query("MATCH (n) RETURN COUNT(n) as count")[0]['count']
        rels = graph.query("MATCH (n)-[r]-(m) RETURN COUNT(r) as count")[0]['count']
        print(f"   Database contains {nodes} nodes and {rels} relationships")
        
        return True
        
    except ImportError:
        print_check(False, "langchain_neo4j not installed")
        return False
    except Exception as e:
        print_check(False, f"Neo4j connection failed: {e}")
        print("   → Ensure Neo4j is running at the configured URI")
        print(f"   → Verify credentials are correct")
        return False

def check_gemini_api():
    """Test Gemini API."""
    print_header("4. GEMINI API TEST")
    
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print_check(False, "GOOGLE_API_KEY not set")
            return False
        
        print("  Initializing Gemini 2.5 Flash...")
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.3
        )
        
        print("  Sending test query...")
        response = llm.invoke("Say 'Connected!' in one word.")
        
        if response:
            print_check(True, f"Gemini API working: {response.content[:50]}")
            return True
        else:
            print_check(False, "Gemini API returned empty response")
            return False
            
    except ImportError:
        print_check(False, "langchain_google_genai not installed")
        return False
    except Exception as e:
        print_check(False, f"Gemini API test failed: {e}")
        print("   → Verify GOOGLE_API_KEY is valid")
        print("   → Check internet connection")
        return False

def check_embeddings():
    """Test embedding model via HuggingFace Inference API."""
    print_header("5. HUGGINGFACE EMBEDDING API TEST")
    
    try:
        from langchain_huggingface import HuggingFaceEndpointEmbeddings
        
        api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not api_token:
            print_check(False, "HUGGINGFACEHUB_API_TOKEN not configured")
            return False
        
        print("  Initializing HuggingFace Inference API embeddings...")
        embeddings = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            task="feature-extraction",
            huggingfacehub_api_token=api_token,
        )
        
        print("  Generating test embedding...")
        embedding = embeddings.embed_query("test query")
        
        if embedding is not None and len(embedding) > 0:
            print_check(True, f"HuggingFace Inference API working (dimensions: {len(embedding)})")
            return True
        else:
            print_check(False, "Embedding API returned empty response")
            return False
            
    except ImportError:
        print_check(False, "langchain_huggingface not installed")
        return False
    except Exception as e:
        print_check(False, f"HuggingFace API test failed: {e}")
        print("   → Verify HUGGINGFACEHUB_API_TOKEN is valid")
        print("   → Check internet connection to api-inference.huggingface.co")
        return False

def check_files():
    """Check required files exist."""
    print_header("6. REQUIRED FILES")
    
    required_files = [
        ("app.py", "Main Streamlit application"),
        ("query_backend_graphrag.py", "Hybrid retrieval backend"),
        ("requirements_graphrag.txt", "Dependencies list"),
        (".env", "Environment configuration"),
    ]
    
    all_ok = True
    for filename, description in required_files:
        path = Path(filename)
        if path.exists():
            size = path.stat().st_size
            print_check(True, f"{description} ({filename}) - {size} bytes")
        else:
            print_check(False, f"{description} ({filename}) - NOT FOUND")
            all_ok = False
    
    # Check data folder
    data_folder = Path("data")
    if data_folder.exists():
        pdf_count = len(list(data_folder.glob("*.pdf")))
        if pdf_count > 0:
            print_check(True, f"Sample PDFs in data/ folder ({pdf_count} files)")
        else:
            print_check(False, "No PDFs found in data/ folder")
    else:
        print_check(False, "data/ folder not found")
    
    return all_ok

def check_modules():
    """Check module files."""
    print_header("7. MODULE FILES")
    
    required_modules = [
        ("module/file_loader.py", "File loading"),
        ("module/pdf_loader.py", "PDF processing"),
        ("module/embed_store.py", "Embedding & storage"),
        ("module/preprocess.py", "Text preprocessing"),
    ]
    
    all_ok = True
    for filepath, description in required_modules:
        path = Path(filepath)
        if path.exists():
            print_check(True, f"{description} ({filepath})")
        else:
            print_check(False, f"{description} ({filepath}) - NOT FOUND")
            all_ok = False
    
    return all_ok

def run_full_integration_test():
    """Run a full integration test."""
    print_header("8. FULL INTEGRATION TEST")
    
    try:
        print("  Testing imports...")
        from module.file_loader import load_uploaded_files
        from module.pdf_loader import load_and_chunk_pdfs
        from module.embed_store import get_embedding_model
        from query_backend_graphrag import (
            HybridRetriever,
            extract_entities_structured,
            make_structured_decision
        )
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_neo4j import Neo4jGraph, Neo4jVector
        
        print_check(True, "All imports successful")
        
        print("\n  Testing embedding model initialization...")
        emb = get_embedding_model()
        print_check(True, "Embedding model initialized")
        
        print("\n  Testing LLM initialization...")
        api_key = os.getenv("GOOGLE_API_KEY")
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.3
        )
        print_check(True, "LLM initialized")
        
        print("\n  Testing Neo4j connection...")
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        graph = Neo4jGraph(url=uri, username=username, password=password)
        print_check(True, "Neo4j connection established")
        
        print_check(True, "Full integration test passed!")
        return True
        
    except Exception as e:
        print_check(False, f"Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all checks."""
    print("\n" + "="*60)
    print("  Hybrid GraphRAG Setup Verification")
    print("="*60)
    
    results = {
        "Environment": check_environment(),
        "Dependencies": check_dependencies(),
        "Neo4j Connection": check_neo4j_connection(),
        "Gemini API": check_gemini_api(),
        "Embeddings": check_embeddings(),
        "Files": check_files(),
        "Modules": check_modules(),
        "Integration": run_full_integration_test(),
    }
    
    print_header("SUMMARY")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check_name, result in results.items():
        symbol = "✅" if result else "❌"
        print(f"{symbol} {check_name}")
    
    print(f"\nResult: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n" + "🎉 "*10)
        print("All checks passed! Your setup is ready to go.")
        print("Run: streamlit run app.py")
        print("🎉 "*10)
        return 0
    else:
        print("\n⚠️  Some checks failed. Please address the issues above.")
        print("See QUICK_START.md for setup instructions.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
