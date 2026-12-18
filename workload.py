from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

import httpx

SOURCE = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SHA = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"


def prompts(path, count):
    if not path.exists():
        urllib.request.urlretrieve(SOURCE, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected dataset version")
    with path.open(newline="", encoding="utf-8") as f:
        tickets = sorted({row["instruction"].strip() for row in csv.DictReader(f)})
    return [
        "Name the support topic in three words. Ticket: " + t
        for t in random.Random(42).sample(tickets, count)
    ]


def summary(records, elapsed):
    durations = sorted(
        ms for status, ms, tokens in records if status in ("fast", "quality", "cached")
    )
    tokens = sum(r[2] for r in records)
    return {
        "attempts": len(records),
        "successes": len(durations),
        "outcomes": dict(Counter(r[0] for r in records)),
        "latency_ms": {
            f"p{p}": round(durations[math.ceil(p * len(durations) / 100) - 1], 2)
            for p in (50, 95, 99)
            if durations
        },
        "seconds": round(elapsed, 3),
        "requests_per_second": round(len(durations) / elapsed, 3),
        "output_tokens": tokens,
        "tokens_per_second": round(tokens / elapsed, 3),
    }


async def benchmark(args):
    work = iter(prompts(args.csv, args.requests))
    records = []
    async with httpx.AsyncClient(timeout=75) as client:

        async def worker():
            for prompt in work:
                start = time.perf_counter()
                tokens = 0
                try:
                    res = await client.post(
                        args.url + "/generate",
                        json={"prompt": prompt, "max_tokens": args.tokens},
                    )
                    status = str(res.status_code)
                    if res.is_success:
                        body = res.json()
                        status = "cached" if body["cached"] else body["route"]
                        tokens = body["tokens"]
                except httpx.HTTPError as exc:
                    status = type(exc).__name__
                records.append((status, 1000 * (time.perf_counter() - start), tokens))

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        report = summary(records, time.perf_counter() - start)
        report.update(
            concurrency=args.concurrency, max_tokens=args.tokens, seed=42, sha256=SHA
        )
        print(json.dumps(report, indent=2))
        return report["successes"] == args.requests


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("bit.csv"))
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if min(args.requests, args.tokens, args.concurrency) < 1 or args.tokens > 512:
        parser.error("Use positive counts and at most 512 output tokens")
    raise SystemExit(int(not asyncio.run(benchmark(args))))
