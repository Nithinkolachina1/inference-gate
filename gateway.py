import asyncio
import hashlib
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

calls = Counter("gateway_calls", "Attempts by route", ["route", "outcome"])
latency = Histogram("gateway_seconds", "Request time including queue")
routes = {
    name: os.getenv(name.upper() + "_URL", default)
    for name, default in [
        ("fast", "http://localhost:8001"),
        ("quality", "http://localhost:8002"),
    ]
}


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    max_tokens: int = Field(default=64, ge=1, le=512)


@asynccontextmanager
async def lifespan(app):
    app.state.slots = asyncio.Semaphore(int(os.getenv("CONCURRENCY", "16")))
    app.state.cache = None
    if os.getenv("REDIS_URL"):
        from redis.asyncio import Redis

        app.state.cache = Redis.from_url(os.environ["REDIS_URL"])
    async with httpx.AsyncClient(timeout=30) as client:
        app.state.client = client
        yield
    if app.state.cache:
        await app.state.cache.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/generate")
async def generate(req: Request):
    with latency.time():
        try:
            await asyncio.wait_for(app.state.slots.acquire(), timeout=2)
        except TimeoutError:
            raise HTTPException(429, "Queue full")
        try:
            return await route(req)
        finally:
            app.state.slots.release()


async def route(req):
    order = ["fast", "quality"]
    if len(req.prompt) > 500 or req.max_tokens > 128:
        order.reverse()
    cache = app.state.cache
    for name in order:
        payload = dict(**req.model_dump(), model=name, temperature=0)
        key = hashlib.sha256(
            (os.getenv("MODEL_VERSION", "v1") + name + req.model_dump_json()).encode()
        ).hexdigest()
        if cache:
            hit = await cache.get(key)
            if hit:
                calls.labels(name, "cache").inc()
                return {
                    "text": hit.decode(),
                    "route": name,
                    "cached": True,
                    "tokens": 0,
                }
        try:
            response = await app.state.client.post(
                routes[name] + "/v1/completions", json=payload
            )
            response.raise_for_status()
            body = response.json()
            text = body["choices"][0]["text"]
            count = int(body["usage"]["completion_tokens"])
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty completion")
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            calls.labels(name, "error").inc()
            continue
        if cache:
            await cache.setex(key, 300, text)
        calls.labels(name, "ok").inc()
        return {"text": text, "route": name, "cached": False, "tokens": count}
    raise HTTPException(503, "Both models failed")
