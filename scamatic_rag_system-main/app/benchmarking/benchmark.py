"""
Benchmarking Module
====================
Generates structured comparison reports (JSON + Markdown) for
Strategy A vs Strategy B retrieval results.
"""

import json
import time
from typing import List, Dict, Optional
from pathlib import Path

import pandas as pd
import numpy as np


class BenchmarkRunner:
    """
    Runs and reports benchmarks comparing retrieval strategies.

    Generates:
    - JSON output with full benchmark data
    - Markdown comparison tables
    - retrieval_benchmark.md report file
    """

    def __init__(self, retrieval_engine=None):
        from app.retrieval.engine import RetrievalEngine
        self.engine = retrieval_engine or RetrievalEngine()

    def run_benchmark(self, queries: Optional[List[str]] = None,
                      top_k: int = 3) -> List[Dict]:
        """
        Execute benchmark across all queries.

        Args:
            queries: List of test queries.
            top_k: Number of results per query.

        Returns:
            List of benchmark comparison dictionaries.
        """
        if queries is None:
            queries = [
                "How does the system handle peak load?",
                "What is the best way to store embeddings?",
                "How to monitor distributed systems?",
            ]

        return self.engine.benchmark(queries, top_k)

    def generate_json_report(self, results: List[Dict]) -> str:
        """
        Generate a JSON string report from benchmark results.

        Args:
            results: List of benchmark result dictionaries.

        Returns:
            Formatted JSON string.
        """
        report = {
            "benchmark_report": "Strategy A vs Strategy B Comparison",
            "total_queries": len(results),
            "comparisons": [],
        }

        for r in results:
            comparison = {
                "query": r["query"],
                "strategy_a": {
                    "name": r["strategy_a"]["strategy"],
                    "latency_ms": r["strategy_a"]["latency_ms"],
                    "top_results": [
                        {
                            "rank": res["rank"],
                            "score": round(res["score"], 4),
                            "chunk_id": res["chunk_id"],
                            "content_preview": res["chunk"][:100] + "...",
                        }
                        for res in r["strategy_a"]["results"]
                    ],
                },
                "strategy_b": {
                    "name": r["strategy_b"]["strategy"],
                    "expanded_query": r["strategy_b"]["expanded_query"],
                    "latency_ms": r["strategy_b"]["latency_ms"],
                    "top_results": [
                        {
                            "rank": res["rank"],
                            "score": round(res["score"], 4),
                            "chunk_id": res["chunk_id"],
                            "content_preview": res["chunk"][:100] + "...",
                        }
                        for res in r["strategy_b"]["results"]
                    ],
                },
            }
            report["comparisons"].append(comparison)

        return json.dumps(report, indent=2, ensure_ascii=False)

    def generate_markdown_report(self, results: List[Dict]) -> str:
        """
        Generate a Markdown report from benchmark results.

        Args:
            results: List of benchmark result dictionaries.

        Returns:
            Markdown formatted string.
        """
        lines = [
            "# Retrieval Benchmark Report",
            "",
            "## Strategy A vs Strategy B Comparison",
            "",
            "**Strategy A:** Raw Vector Search (direct embedding similarity)",
            "",
            "**Strategy B:** AI-Enhanced Retrieval (mock query expansion before search)",
            "",
            "---",
            "",
        ]

        for i, r in enumerate(results, 1):
            sa = r["strategy_a"]
            sb = r["strategy_b"]

            lines.append(f"### Query {i}: \"{r['query']}\"")
            lines.append("")

            if sb.get("expanded_query"):
                lines.append(f"**Expanded Query (Strategy B):** \"{sb['expanded_query']}\"")
                lines.append("")

            # Comparison table
            lines.append("| Metric | Strategy A | Strategy B |")
            lines.append("|--------|-----------|-----------|")
            lines.append(f"| Latency (ms) | {sa['latency_ms']} | {sb['latency_ms']} |")

            # Scores comparison
            a_scores = [res["score"] for res in sa["results"]]
            b_scores = [res["score"] for res in sb["results"]]
            avg_a = round(np.mean(a_scores), 4) if a_scores else 0
            avg_b = round(np.mean(b_scores), 4) if b_scores else 0
            lines.append(f"| Avg Similarity | {avg_a} | {avg_b} |")
            lines.append(f"| Top Score | {round(max(a_scores), 4) if a_scores else 0} | {round(max(b_scores), 4) if b_scores else 0} |")
            lines.append("")

            # Strategy A Results
            lines.append("**Strategy A — Retrieved Chunks:**")
            lines.append("")
            lines.append("| Rank | Score | Chunk ID | Content Preview |")
            lines.append("|------|-------|----------|-----------------|")
            for res in sa["results"]:
                preview = res["chunk"][:80].replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {res['rank']} | {res['score']:.4f} | {res['chunk_id']} | {preview}... |")
            lines.append("")

            # Strategy B Results
            lines.append("**Strategy B — Retrieved Chunks:**")
            lines.append("")
            lines.append("| Rank | Score | Chunk ID | Content Preview |")
            lines.append("|------|-------|----------|-----------------|")
            for res in sb["results"]:
                preview = res["chunk"][:80].replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {res['rank']} | {res['score']:.4f} | {res['chunk_id']} | {preview}... |")
            lines.append("")

            # Observation
            winner = "Strategy B" if avg_b > avg_a else "Strategy A"
            diff = abs(avg_b - avg_a)
            lines.append(f"**Observation:** {winner} achieved higher average similarity "
                          f"(+{diff:.4f}). ", )
            if avg_b > avg_a:
                lines.append("Query expansion enriched the search with additional technical "
                             "terms, improving retrieval relevance.")
            else:
                lines.append("Direct embedding search was more precise for this query, "
                             "suggesting the original query was already well-formed.")
            lines.append("")
            lines.append("---")
            lines.append("")

        # Summary section
        lines.append("## Summary & Observations")
        lines.append("")
        lines.append("1. **Query Expansion Impact:** Strategy B (AI-Enhanced) rewrites queries "
                     "with domain-specific terminology, which often improves retrieval for "
                     "ambiguous or short queries.")
        lines.append("2. **Latency Trade-off:** Strategy B has slightly higher latency due to "
                     "the query expansion step, but the improvement in relevance typically "
                     "justifies this overhead.")
        lines.append("3. **Similarity Metric:** Cosine similarity (via inner product on "
                     "normalized vectors) is used because it captures directional semantic "
                     "similarity independent of vector magnitude.")
        lines.append("")

        return "\n".join(lines)

    def save_report(self, results: List[Dict],
                    output_path: str = "retrieval_benchmark.md") -> str:
        """
        Save the benchmark report to a Markdown file.

        Args:
            results: Benchmark results.
            output_path: File path for the report.

        Returns:
            The path where the report was saved.
        """
        md_report = self.generate_markdown_report(results)
        Path(output_path).write_text(md_report, encoding="utf-8")
        return output_path
