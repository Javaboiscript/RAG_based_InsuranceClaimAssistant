# 💼 Insurance Claim Assistant - Hybrid GraphRAG

**A document-based question answering system leveraging Neo4j Knowledge Graphs and Google Gemini 2.5 Flash for intelligent insurance claim processing.**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Docker Setup](#docker-setup)

- [QUICK_RUN](#Docker Run Instead)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Streamlit UI](#streamlit-ui)
  - [FastAPI REST API](#fastapi-rest-api)
- [Architecture](#architecture)
- [Troubleshooting](#troubleshooting)

---

## Overview

The Insurance Claim Assistant is an AI-powered system designed to process insurance policy documents and provide intelligent, interpretable answers to claim-related queries. It combines:

- **Semantic Search**: Vector embeddings from HuggingFace for semantic similarity
- **Knowledge Graph**: Neo4j for entity relationships and policy structure
- **Advanced LLM**: Google Gemini 2.5 Flash for reasoning and decision-making
- **Hybrid Retrieval**: Combines vector search and graph traversal for comprehensive context

This results in accurate, auditable claim decisions with full source traceability.

---

## Key Features

✅ **Hybrid Retrieval Architecture**
- Semantic vector search for relevant policy sections
- Knowledge graph traversal for entity relationships
- BM25 ranking for additional relevance boosting

✅ **Structured Output**
- JSON-enforced claim decisions via Gemini's native structured outputs
- Eliminates parsing errors and ensures consistency

✅ **Full Traceability**
- Source clause references for audit compliance
- Explicit entity extraction (age, procedure, location, coverage duration)
- Confidence scores for each decision

✅ **Natural Language Processing**
- Handles vague, incomplete, or plain English queries
- Automatic prompt rewriting for improved relevance
- Multi-entity extraction with named entity recognition

✅ **User-Friendly Interface**
- Streamlit web UI for interactive queries
- REST API (FastAPI) for system integration
- Real-time visualization of retrieval process

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | Interactive web UI |
| **Backend** | FastAPI | REST API server |
| **LLM** | Google Gemini 2.5 Flash | Query reasoning & decision making |
| **Embeddings** | HuggingFace Inference | Semantic vectors for documents |
| **Knowledge Graph** | Neo4j 5.15+ | Entity and relationship storage |
| **Document Processing** | PyPDF2, pdfplumber | PDF extraction and chunking |
| **NLP** | LangChain, rank-bm25 | Query processing and ranking |
| **Containerization** | Docker & Docker Compose | Deployment orchestration |

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Neo4j 5.15+** (local instance or Docker)
- **Google Gemini API Key** ([Get it here](https://ai.google.dev/))
- **HuggingFace API Token** ([Get it here](https://huggingface.co/settings/tokens))
- **Docker & Docker Compose** (for containerized deployment)

### Local Setup

#### 1. Clone and Install Dependencies

```bash
# Clone the repository
git clone <repo-url>
cd insurance-claim-upgrade

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. Set Up Neo4j Database

**Option A: Local Neo4j Installation**

```bash
# Download from https://neo4j.com/download/
# Install and start Neo4j
# Default: bolt://localhost:7687, username: neo4j

# Access Neo4j Browser: http://localhost:7474
```

**Option B: Docker Container**

```bash
docker run -d \
  --name insurance-neo4j \
  -p 7474:7474 \
  -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:5.15-enterprise
```

#### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
# Neo4j Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_secure_password
NEO4J_DATABASE=neo4j

# Google Gemini API
GOOGLE_API_KEY=your_google_api_key

# HuggingFace API
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

#### 4. Add Insurance Policy Documents

```bash
# Create data directory and add PDF files
mkdir -p data
cp your_insurance_policies.pdf data/
```

#### 5. Run the Application

```bash
# Start Streamlit UI (recommended for first-time use)
streamlit run app.py
# Opens: http://localhost:8501

# OR start FastAPI server
uvicorn api_server:app --host 0.0.0.0 --port 8000
# API available: http://localhost:8000/docs
```

---

### Docker Run Instead

You can run the application either as a quick standalone runtime container from Docker Hub or orchestrate all services locally using Docker Compose.

#### Option A: Running the Standalone Image from Docker Hub (Recommended)

This method lets you pull the pre-built application image from Docker Hub and execute it instantly without handling local build files.

**1. Prepare Your Environment File**
Create a file named `.env` in your active working directory (`G:\AI\insurancetest`) and add your active system keys:

```env
GEMINI_API_KEY=your_actual_api_key_here
NEO4J_URI=bolt://host.docker.internal:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_secure_password
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here

```
**2. Pull the Image**
Download the latest application image layers from the cloud registry:

```bash
docker pull laxmanhuh/improved_insurance-app:v1.0
```
**3. Launch the Container**
Spin up the running instance, injecting your environment configurations and mapping the Streamlit port:

```bash
docker run -d -p 8501:8501 --env-file .env --name insurance_live_app laxmanhuh/improved_insurance-app:v1.0
```

**4. Access the Application**

Open your browser and navigate to: http://localhost:8501

## Configuration

### Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `NEO4J_URI` | Neo4j connection URL | `bolt://neo4j:7687` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | `your_secure_password` |
| `NEO4J_DATABASE` | Neo4j database name | `neo4j` |
| `GOOGLE_API_KEY` | Google Gemini API key | `AIzaSy...` |
| `HUGGINGFACEHUB_API_TOKEN` | HuggingFace API token | `hf_...` |

### Application Settings

Edit constants in `app.py`:

```python
PDF_FOLDER_PATH = "data"           # Where to load PDFs
CHUNK_SIZE = 500                   # Chunk size in tokens
CHUNK_OVERLAP = 100                # Overlap between chunks
BATCH_SIZE = 50                    # HuggingFace batch size
```

---

## Usage

### Streamlit UI

1. **Upload Insurance Policies**
   - Click "Upload PDF Files" to add policy documents
   - System extracts text and creates knowledge graph

2. **Ask Questions**
   - Enter your claim query in natural language
   - Example: "Is a 45-year-old eligible for hernia surgery coverage?"

3. **Review Results**
   - View claim decision (Approved/Denied/Conditional)
   - See supporting clauses and confidence scores
   - Inspect source documents used in decision

### FastAPI REST API

#### Health Check

```bash
curl http://localhost:8000/health
```

#### Process Query

```bash
curl -X POST http://localhost:8000/process_query \
  -H "Content-Type: application/json" \
  -d '{"query": "Is hernia surgery covered for a 40-year-old?"}'
```

**Response:**

```json
{
  "claim_status": "Approved",
  "confidence_score": 0.92,
  "primary_reason": "Clause 3.2: Surgical procedures are covered",
  "supporting_clauses": ["Age requirement: 18-70 years", "Coverage type: Major procedures"],
  "payout_amount": "$5,000",
  "explanation": "Based on policy review, hernia surgery is covered for eligible age groups..."
}
```

---

## Architecture

### System Pipeline

```
Insurance Policy Documents (PDFs)
            ↓
    ┌───────────────────┐
    │  Document Chunking │  (PyPDF2, pdfplumber)
    └───────────────────┘
            ↓
    ┌───────────────────────────────┐
    │ Knowledge Graph Construction  │  (Gemini 2.5 Flash)
    │ Extract entities & relations  │  (LLMGraphTransformer)
    └───────────────────────────────┘
            ↓
    ┌──────────────┐      ┌──────────────┐
    │  Neo4j Graph │      │ Vector Index │  (HuggingFace)
    │ (Entities &  │      │ (Semantic    │
    │ Relationships)│      │  embeddings) │
    └──────────────┘      └──────────────┘
            │                    │
            └────────┬───────────┘
                     ↓
        ┌─────────────────────────────┐
        │  Hybrid Retrieval Engine     │
        │  (Vector + Graph + BM25)    │
        └─────────────────────────────┘
                     ↓
        ┌─────────────────────────────┐
        │  Query Processing           │
        │  - Entity Extraction        │
        │  - Context Compilation      │
        │  - Prompt Engineering       │
        └─────────────────────────────┘
                     ↓
        ┌─────────────────────────────┐
        │  Gemini 2.5 Flash LLM       │
        │  (Structured JSON Output)   │
        └─────────────────────────────┘
                     ↓
        ┌─────────────────────────────┐
        │  Claim Decision with:        │
        │  - Status & Confidence      │
        │  - Source Traceability      │
        │  - Detailed Explanation     │
        └─────────────────────────────┘
```

### Data Flow

1. **Ingestion**: PDFs → Chunks → Entities extracted via Gemini 2.5 Flash
2. **Storage**: Entities & relationships stored in Neo4j + Vector embeddings
3. **Retrieval**: Hybrid search combining semantic + graph-based context
4. **Reasoning**: Gemini 2.5 Flash generates structured claim decisions
5. **Output**: JSON-formatted decision with audit trail

---
