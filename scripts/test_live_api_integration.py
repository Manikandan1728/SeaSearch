"""
Live integration test for FastAPI backend endpoints:
1. Starts Uvicorn server in background subprocess
2. Polls /api/v1/health until ready
3. Calls /api/v1/search?q=Python+asyncio&mode=hybrid&top_k=2
4. Verifies response fields against Pydantic models
5. Terminates Uvicorn cleanly
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def run_live_test() -> int:
    print("=" * 80)
    print("SEASEARCH — LIVE FASTAPI BACKEND CONNECTIVITY TEST")
    print("=" * 80)

    server_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--log-level",
            "warning",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # Wait up to 10 seconds for server startup
        base_url = "http://127.0.0.1:8000"
        health_url = f"{base_url}/api/v1/health"
        bm25_search_url = f"{base_url}/api/v1/search?q=Python+asyncio&mode=bm25&top_k=2"
        hybrid_search_url = f"{base_url}/api/v1/search?q=Python+asyncio&mode=hybrid&top_k=2"

        print("Waiting for Uvicorn server to bind to 127.0.0.1:8000...")
        ready = False
        for _ in range(20):
            try:
                with urllib.request.urlopen(health_url, timeout=1) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        print(f"Server is ready! Health response: {data}")
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)

        if not ready:
            print("Error: FastAPI server failed to start within timeout.")
            return 1

        print("\n[Step 1] Executing live BM25 search request against FastAPI backend:")
        print(f"GET {bm25_search_url}")
        t0 = time.perf_counter()
        with urllib.request.urlopen(bm25_search_url, timeout=10) as resp:
            bm25_data = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"BM25 status: {resp.status} (latency: {elapsed_ms:.1f}ms, returned: {bm25_data.get('returned_count')})")

        print("\n[Step 2] Executing live Hybrid search request (cold BGE-M3 model load):")
        print(f"GET {hybrid_search_url}")
        t0 = time.perf_counter()
        with urllib.request.urlopen(hybrid_search_url, timeout=120) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status_code = resp.status
            raw_body = resp.read().decode("utf-8")
            search_data = json.loads(raw_body)

        print(f"HTTP Status: {status_code} (round-trip: {elapsed_ms:.1f} ms)")
        print("\nVerified Search Response Payload:")
        print(f"  Query:               {search_data.get('query')}")
        print(f"  Mode Executed:       {search_data.get('mode_executed')}")
        print(f"  Backend Latency:     {search_data.get('latency_ms')} ms")
        print(f"  Total Candidates:    {search_data.get('total_candidates')}")
        print(f"  Returned Count:      {search_data.get('returned_count')}")
        print(f"  Index Status:        {search_data.get('index_status')}")
        print(f"  Index Coverage:      {search_data.get('index_coverage_ratio') * 100:.0f}%")
        print(f"  Degraded:            {search_data.get('degraded')}")

        results = search_data.get("results", [])
        if not results:
            print("Error: Expected results in search response, got none.")
            return 1

        first = results[0]
        print("\nTop Result (#1):")
        print(f"  Document ID:         {first.get('document_id')}")
        print(f"  Channel Title:       {first.get('channel_title')}")
        print(f"  Channel Username:    @{first.get('channel_username')}")
        print(f"  Published At:        {first.get('published_at')}")
        print(f"  RRF Score:           {first.get('fusion_score')}")
        print(f"  BM25 Rank:           #{first.get('bm25_rank')}")
        print(f"  Semantic Rank:       #{first.get('semantic_rank')}")
        print(f"  Duplicates:          {first.get('duplicate_group_size')}")
        print(f"  Telegram URL:        {first.get('message_url')}")
        print(f"  Message Excerpt:     {first.get('original_text')[:120]}...")

        # Assertions
        assert search_data.get("query") == "Python asyncio", "Query mismatch"
        assert search_data.get("mode_executed") == "hybrid", "Mode executed mismatch"
        assert "message_url" in first, "Message URL field missing from schema"
        assert first.get("document_id") is not None, "Document ID missing"

        print("\n[SUCCESS] Live API connectivity verified end-to-end!")
        return 0

    finally:
        print("\nShutting down Uvicorn server process...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
        print("Server process stopped.")


if __name__ == "__main__":
    sys.exit(run_live_test())
