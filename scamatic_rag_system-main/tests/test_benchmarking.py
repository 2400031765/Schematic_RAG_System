"""
Tests for Benchmarking Module
===============================
Verifies benchmark report generation in JSON and Markdown formats.
"""

import json
import pytest
from pathlib import Path
from app.retrieval.engine import RetrievalEngine
from app.benchmarking.benchmark import BenchmarkRunner


@pytest.fixture(scope="module")
def benchmark_results():
    """Run a benchmark and return results."""
    engine = RetrievalEngine()
    data_dir = str(Path(__file__).resolve().parent.parent / "data")
    engine.ingest_documents(data_dir)
    runner = BenchmarkRunner(engine)
    return runner, runner.run_benchmark()


class TestBenchmarkRunner:
    """Test suite for the BenchmarkRunner class."""

    def test_benchmark_returns_results(self, benchmark_results):
        """Test benchmark produces comparison results."""
        _, results = benchmark_results
        assert len(results) >= 3

    def test_json_report_valid(self, benchmark_results):
        """Test JSON report is valid JSON."""
        runner, results = benchmark_results
        json_str = runner.generate_json_report(results)
        parsed = json.loads(json_str)
        assert "benchmark_report" in parsed
        assert len(parsed["comparisons"]) >= 3

    def test_markdown_report_structure(self, benchmark_results):
        """Test Markdown report has expected sections."""
        runner, results = benchmark_results
        md = runner.generate_markdown_report(results)
        assert "# Retrieval Benchmark Report" in md
        assert "Strategy A" in md
        assert "Strategy B" in md
        assert "Summary" in md

    def test_save_report(self, benchmark_results, tmp_path):
        """Test saving report to disk."""
        runner, results = benchmark_results
        output = str(tmp_path / "test_benchmark.md")
        saved_path = runner.save_report(results, output)
        assert Path(saved_path).exists()
        content = Path(saved_path).read_text()
        assert "Benchmark Report" in content
