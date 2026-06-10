


# Semantic RAG & Vector Search — Context-Aware Retrieval Engine 

> ** Gen AI Assessment** — Embeddings, Vector Databases, Retrieval Logic, and Benchmarking

## Overview

A production-quality local **Retrieval-Augmented Generation (RAG)** pipeline that ingests technical documents, generates semantic embeddings, stores them in a FAISS vector database, and compares two retrieval strategies:

| Strategy | Description |
|----------|-------------|
| **Strategy A** — Raw Vector Search | Traditional embedding-based cosine similarity search |
| **Strategy B** — AI-Enhanced Retrieval | Mock query expansion using a simulated GenerativeModel before search |

## Architecture

```
User Query
    │
    ├── Strategy A ──→ Embed(query) ──→ FAISS Search ──→ Top-K Results
    │
    └── Strategy B ──→ MockGenerativeModel.expand(query)
                            │
                            └──→ Embed(expanded_query) ──→ FAISS Search ──→ Top-K Results
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector DB | FAISS (`IndexFlatIP`) |
| API | FastAPI + Uvicorn |
| Testing | Pytest |
| Benchmarking | Pandas, NumPy |
| Config | python-dotenv, pydantic-settings |

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
python main.py

# 4. Open API docs
# http://localhost:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Ingest documents from data directory |
| `POST` | `/search/raw` | Strategy A — Raw Vector Search |
| `POST` | `/search/enhanced` | Strategy B — AI-Enhanced Retrieval |
| `GET` | `/benchmark` | Run benchmark comparison |

## Running Tests

```bash
pytest tests/ -v
```

## Similarity Metric: Cosine vs Euclidean

### Why Cosine Similarity?

| Property | Cosine Similarity | Euclidean Distance |
|----------|------------------|--------------------|
| **Measures** | Angle between vectors | Absolute distance between points |
| **Range** | [-1, 1] (0 to 1 for positive embeddings) | [0, ∞) |
| **Magnitude sensitivity** | ❌ Invariant to magnitude | ✅ Affected by magnitude |
| **Best for** | Semantic text similarity | Spatial clustering |

**Cosine similarity is preferred for text embeddings** because:

1. **Magnitude invariance**: Text length affects embedding magnitude but not semantic direction. A short phrase "load balancing" and a paragraph about load balancing point in a similar direction but have different magnitudes. Cosine captures their similarity; Euclidean penalizes the difference.

2. **Normalized comparison**: By L2-normalizing embeddings, we convert FAISS's inner product to cosine similarity: `cos(a, b) = a · b` when `||a|| = ||b|| = 1`.

3. **Consistent scoring**: Cosine scores are bounded [0, 1] for positive embeddings, providing intuitive relevance percentages.

## Cloud Migration Path: Local → GCP Production

| Local Component | GCP Production | Notes |
|----------------|----------------|-------|
| `sentence-transformers` (all-MiniLM-L6-v2) | **Vertex AI Embeddings** (`textembedding-gecko@003`) | Managed API, no GPU management |
| FAISS (local index) | **Vertex AI Matching Engine** (Vector Search) | Auto-scaling ANN index, billion-scale vectors |
| Mock Query Expansion | **Gemini API** / Vertex AI Gemini | Real generative query expansion |
| FastAPI (local server) | **Cloud Run** | Serverless, auto-scaling containers |
| Local file system | **Google Cloud Storage (GCS)** | Durable object storage |
| `.env` file | **Secret Manager** | Secure credential management |
| Local Pytest | **Cloud Build + Cloud Testing** | CI/CD pipeline |

### Migration Steps

1. **Embeddings**: Replace `EmbeddingEngine` with Vertex AI SDK calls:
   ```python
   from vertexai.language_models import TextEmbeddingModel
   model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
   embeddings = model.get_embeddings(texts)
   ```

2. **Vector Search**: Deploy FAISS index to Vertex AI Matching Engine:
   - Export vectors to GCS in supported format
   - Create a Matching Engine Index with appropriate ANN config
   - Deploy to an Index Endpoint for serving

3. **Query Expansion**: Replace `MockGenerativeModel` with Gemini:
   ```python
   from vertexai.generative_models import GenerativeModel
   model = GenerativeModel("gemini-1.5-pro")
   response = model.generate_content(expansion_prompt)
   ```

4. **Deployment**: Containerize with Docker, push to Artifact Registry, deploy to Cloud Run.

## Project Structure

```
semantic-rag-system/
├── app/
│   ├── ingestion/loader.py        # Document loading & chunking
│   ├── embeddings/engine.py       # Embedding generation (sentence-transformers)
│   ├── vectorstore/faiss_store.py # FAISS vector operations
│   ├── retrieval/engine.py        # Orchestration (Strategy A & B)
│   ├── benchmarking/benchmark.py  # Comparison reports
│   ├── mocks/vertex_mocks.py      # Mock Vertex AI models
│   ├── utils/helpers.py           # Text cleaning, chunking utilities
│   └── config/settings.py         # Environment configuration
├── data/documents.txt             # Technical corpus (10 documents)
├── tests/                         # Pytest suites
├── main.py                        # FastAPI entry point
├── requirements.txt               # Dependencies
├── retrieval_benchmark.md         # Generated benchmark report
└── README.md                      # This file
```

## Mocked GCP SDK Components

| Vertex AI Class | Mock Implementation | Purpose |
|----------------|---------------------|---------|
| `TextEmbeddingModel` | `MockTextEmbeddingModel` | Routes to local sentence-transformers |
| `GenerativeModel` | `MockGenerativeModel` | Deterministic query expansion via keyword mapping |

The mocks maintain the same interface as the Vertex AI SDK, enabling seamless migration to production by swapping imports.

## License 

This project is part of a Gen AI Engineering assessment.
