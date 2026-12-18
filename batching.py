import asyncio
from collections import defaultdict


async def serve(queue, infer):
    while True:
        items = [await queue.get()]
        await asyncio.sleep(0.025)
        while len(items) < 32 and not queue.empty():
            items.append(queue.get_nowait())
        groups = defaultdict(list)
        for req, future in items:
            if not future.cancelled():
                groups[req.max_tokens].append((req.prompt, future))
        for limit, group in groups.items():
            prompts, futures = zip(*group)
            try:
                results = await asyncio.to_thread(infer, prompts, limit)
                for future, result in zip(futures, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            except Exception as exc:
                for future in futures:
                    if not future.done():
                        future.set_exception(exc)
