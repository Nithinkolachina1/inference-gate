import argparse
import asyncio
import math
import time

import httpx


async def run(args):
    slots = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=75) as client:

        async def send(i):
            async with slots:
                start = time.perf_counter()
                try:
                    response = await client.post(
                        args.url + "/generate",
                        json={
                            "prompt": f"Ticket {i}: Explain a refund in one sentence."
                        },
                    )
                    response.raise_for_status()
                    return time.perf_counter() - start, response.json()["tokens"]
                except httpx.HTTPError:
                    return None

        start = time.perf_counter()
        results = await asyncio.gather(*(send(i) for i in range(args.requests)))
        elapsed = time.perf_counter() - start
    successes = sorted(r for r in results if r)
    print("Completed", len(successes), "of", len(results))
    if not successes:
        raise SystemExit("No successful responses")
    tokens = sum(r[1] for r in successes)
    for p in (50, 95, 99):
        print(
            f"p{p}: {successes[math.ceil(len(successes) * p / 100) - 1][0] * 1000:.1f} ms"
        )
    print(
        f"{len(successes) / elapsed:.2f} requests/s, {tokens / elapsed:.2f} generated tokens/s"
    )
    if tokens and args.hourly:
        print(
            f"USD per million output tokens: {args.hourly * elapsed / 3600 * 1e6 / tokens:.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--hourly", type=float)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=8)
    asyncio.run(run(parser.parse_args()))
