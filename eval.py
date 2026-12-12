"""
Minimal eval for the Mini RAG app.

Usage:
    python eval.py                      # against http://localhost:8000
    BASE_URL=https://your-app.onrender.com python eval.py

Ingests sample_doc.txt, then runs the questions in eval_set.json (5 answerable + 1 no-answer check).
Reports:
  - answer success rate (expected keyword appears in the answer, or no-answer detected)
  - retrieval hit rate (the gold passage is among the cited/retrieved sources)
"""
import json
import os
import sys
import time
from pathlib import Path

import httpx

BASE = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
HERE = Path(__file__).parent


def main() -> int:
    client = httpx.Client(timeout=90)
    doc = (HERE / "sample_doc.txt").read_text(encoding="utf-8")
    items = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))

    r = client.post(f"{BASE}/api/ingest", json={"text": doc, "title": "Lumen Labs Handbook", "source": "sample_doc.txt"})
    r.raise_for_status()
    print(f"Ingested {r.json()['chunks']} chunk(s). Waiting for index to settle...")
    time.sleep(6)  # Pinecone serverless is eventually consistent

    results, answered_ok, retrieval_ok, answerable = [], 0, 0, 0
    for it in items:
        resp = client.post(f"{BASE}/api/query", json={"query": it["question"]})
        if resp.status_code != 200:
            print(f"[{it['id']}] HTTP {resp.status_code}: {resp.text[:200]}")
            results.append({**it, "error": resp.text[:200]})
            continue
        d = resp.json()
        answer = d["answer"].lower()

        if it.get("expect_no_answer"):
            ok, hit = bool(d["no_answer"]), None
        else:
            answerable += 1
            ok = any(k.lower() in answer for k in it["expected_any"])
            hit = any(it["must_retrieve"].lower() in s["text"].lower() for s in d["sources"])
            retrieval_ok += int(hit)
        answered_ok += int(ok)
        results.append({
            "id": it["id"], "question": it["question"], "expected": it["expected_answer"],
            "answer": d["answer"], "answer_correct": ok, "retrieval_hit": hit,
            "latency_ms": d["timings_ms"]["total"],
        })
        print(f"[{it['id']}] answer={'PASS' if ok else 'FAIL'} retrieval={hit} {d['timings_ms']['total']} ms")
        time.sleep(1)  # be gentle with free-tier rate limits

    total = len(items)
    summary = {
        "answer_success_rate": f"{answered_ok}/{total}",
        "retrieval_hit_rate": f"{retrieval_ok}/{answerable}",
        "results": results,
    }
    (HERE / "eval_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Summary ===")
    print(f"Answer success rate : {summary['answer_success_rate']}")
    print(f"Retrieval hit rate  : {summary['retrieval_hit_rate']}")
    print("Details saved to eval_results.json")
    return 0 if answered_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
