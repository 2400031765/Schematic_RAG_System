"""
Semantic RAG System — FastAPI Application
==========================================
Main entry point providing REST API endpoints for the
Context-Aware Retrieval Engine.

Endpoints:
    POST /ingest       — Ingest documents from the data directory
    POST /search/raw   — Strategy A: Raw Vector Search
    POST /search/enhanced — Strategy B: AI-Enhanced Retrieval
    GET  /benchmark    — Run and return benchmark comparison
    GET  /health       — Health check
"""

import os
import sys
from pathlib import Path
from typing import Optional, List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.retrieval.engine import RetrievalEngine
from app.benchmarking.benchmark import BenchmarkRunner


# ---------------------------------------------------------------
# Pydantic Models for Request/Response Validation
# ---------------------------------------------------------------

class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    data_dir: Optional[str] = Field(
        None, description="Path to document directory. Uses default if not provided."
    )


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    status: str
    documents_loaded: int
    chunks_created: int
    vectors_indexed: int
    embedding_dimension: int


class SearchRequest(BaseModel):
    """Request model for search endpoints."""
    query: str = Field(..., description="The search query text.")
    top_k: Optional[int] = Field(3, description="Number of results to return.")


class SearchResult(BaseModel):
    """Individual search result."""
    rank: int
    chunk: str
    score: float
    chunk_id: str


class SearchResponse(BaseModel):
    """Response model for search endpoints."""
    strategy: str
    query: str
    expanded_query: Optional[str] = None
    results: List[SearchResult]
    latency_ms: float
    top_k: int


class BenchmarkComparison(BaseModel):
    """Single query benchmark comparison."""
    query: str
    strategy_a: SearchResponse
    strategy_b: SearchResponse


class BenchmarkResponse(BaseModel):
    """Response model for benchmark endpoint."""
    status: str
    total_queries: int
    comparisons: List[BenchmarkComparison]
    report_saved: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    initialized: bool
    total_vectors: int


# ---------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------

app = FastAPI(
    title="Semantic RAG & Vector Search API",
    description=(
        "Context-Aware Retrieval Engine comparing Raw Vector Search (Strategy A) "
        "and AI-Enhanced Retrieval with Query Expansion (Strategy B)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
engine = RetrievalEngine()
benchmark_runner = BenchmarkRunner(engine)


# ---------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check the health status of the retrieval engine."""
    return HealthResponse(
        status="healthy",
        initialized=engine.is_initialized,
        total_vectors=engine.vector_store.get_total_vectors(),
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_documents(request: IngestRequest = IngestRequest()):
    """
    Ingest documents from the data directory.
    Loads, chunks, embeds, and indexes all supported documents.
    """
    try:
        data_path = request.data_dir
        if data_path is None:
            # Default to data/ directory relative to project root
            project_root = Path(__file__).resolve().parent
            data_path = str(project_root / "data")

        stats = engine.ingest_documents(data_path)
        return IngestResponse(status="success", **stats)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/search/raw", response_model=SearchResponse, tags=["Search"])
async def raw_search(request: SearchRequest):
    """
    Strategy A — Raw Vector Search.
    Embeds the query directly and retrieves top-K results from FAISS.
    """
    if not engine.is_initialized:
        raise HTTPException(status_code=400, detail="Engine not initialized. Call /ingest first.")
    try:
        result = engine.raw_search(request.query, request.top_k)
        return SearchResponse(
            strategy=result["strategy"],
            query=result["query"],
            expanded_query=result["expanded_query"],
            results=[SearchResult(**r) for r in result["results"]],
            latency_ms=result["latency_ms"],
            top_k=result["top_k"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/search/enhanced", response_model=SearchResponse, tags=["Search"])
async def enhanced_search(request: SearchRequest):
    """
    Strategy B — AI-Enhanced Retrieval.
    Expands the query using mock GenerativeModel, then retrieves results.
    """
    if not engine.is_initialized:
        raise HTTPException(status_code=400, detail="Engine not initialized. Call /ingest first.")
    try:
        result = engine.enhanced_search(request.query, request.top_k)
        return SearchResponse(
            strategy=result["strategy"],
            query=result["query"],
            expanded_query=result["expanded_query"],
            results=[SearchResult(**r) for r in result["results"]],
            latency_ms=result["latency_ms"],
            top_k=result["top_k"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhanced search failed: {str(e)}")


@app.get("/benchmark", response_model=BenchmarkResponse, tags=["Benchmarking"])
async def run_benchmark():
    """
    Run benchmark comparing Strategy A vs Strategy B.
    Tests with 3 complex queries and generates a comparison report.
    """
    if not engine.is_initialized:
        raise HTTPException(status_code=400, detail="Engine not initialized. Call /ingest first.")
    try:
        results = benchmark_runner.run_benchmark()

        # Save the report
        project_root = Path(__file__).resolve().parent
        report_path = str(project_root / "retrieval_benchmark.md")
        benchmark_runner.save_report(results, report_path)

        comparisons = []
        for r in results:
            sa = r["strategy_a"]
            sb = r["strategy_b"]
            comparisons.append(BenchmarkComparison(
                query=r["query"],
                strategy_a=SearchResponse(
                    strategy=sa["strategy"], query=sa["query"],
                    expanded_query=sa["expanded_query"],
                    results=[SearchResult(**res) for res in sa["results"]],
                    latency_ms=sa["latency_ms"], top_k=sa["top_k"],
                ),
                strategy_b=SearchResponse(
                    strategy=sb["strategy"], query=sb["query"],
                    expanded_query=sb["expanded_query"],
                    results=[SearchResult(**res) for res in sb["results"]],
                    latency_ms=sb["latency_ms"], top_k=sb["top_k"],
                ),
            ))

        return BenchmarkResponse(
            status="success",
            total_queries=len(results),
            comparisons=comparisons,
            report_saved=report_path,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")


# ---------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Semantic RAG & Vector Search — Starting Server")
    print("=" * 60 + "\n")

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
