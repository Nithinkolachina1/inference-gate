import asyncio
import unittest
from types import SimpleNamespace

from batching import serve


class BatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_limits_and_cancellation(self):
        calls = []

        def infer(prompts, limit):
            calls.append((prompts, limit))
            if limit == 2:
                raise ValueError("backend failed")
            return [p.upper() for p in prompts]

        queue = asyncio.Queue()
        replies = []
        for prompt, limit in [("one", 4), ("two", 2), ("three", 4), ("skip", 4)]:
            future = asyncio.get_running_loop().create_future()
            queue.put_nowait((SimpleNamespace(prompt=prompt, max_tokens=limit), future))
            replies.append(future)
        replies[-1].cancel()
        worker = asyncio.create_task(serve(queue, infer))
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*replies, return_exceptions=True), 2
            )
            self.assertEqual(calls, [(("one", "three"), 4), (("two",), 2)])
            self.assertEqual(results[::2], ["ONE", "THREE"])
            self.assertIsInstance(results[1], ValueError)
            self.assertTrue(replies[-1].cancelled())
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
