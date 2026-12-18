import unittest

import httpx
from fastapi.testclient import TestClient

from gateway import app


class Routing(unittest.TestCase):
    def request(self, statuses, prompt="Hello"):
        seen = []

        async def reply(url, json):
            seen.append(json["model"])
            return httpx.Response(
                statuses.pop(0),
                request=httpx.Request("POST", url),
                json={"choices": [{"text": "ok"}], "usage": {"completion_tokens": 1}},
            )

        with TestClient(app) as client:
            app.state.client.post = reply
            result = client.post("/generate", json={"prompt": prompt})
        return result, seen

    def test_fallback(self):
        result, seen = self.request([500, 200])
        self.assertEqual(seen, ["fast", "quality"])
        self.assertEqual(result.json()["route"], "quality")

    def test_long_prompt(self):
        self.assertEqual(self.request([200], "x" * 501)[1], ["quality"])

    def test_outage(self):
        self.assertEqual(self.request([502, 503])[0].status_code, 503)

    def test_validation(self):
        self.assertEqual(self.request([], "")[0].status_code, 422)
