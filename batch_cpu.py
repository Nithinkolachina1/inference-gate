"""Group compatible CPU requests for a short time before generation."""

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException

from batching import serve
from cpu import Completion, model, tokenizer, torch

tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


@torch.inference_mode()
def infer(prompts, limit):
    conversations = [[{"role": "user", "content": p}] for p in prompts]
    batch = tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )
    outputs = model.generate(
        **batch,
        max_new_tokens=limit,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    results = []
    for ids in outputs[:, batch.input_ids.shape[1] :].tolist():
        if tokenizer.eos_token_id in ids:
            ids = ids[: ids.index(tokenizer.eos_token_id) + 1]
        results.append(
            {
                "choices": [{"text": tokenizer.decode(ids, skip_special_tokens=True)}],
                "usage": {"completion_tokens": len(ids)},
            }
        )
    return results


@asynccontextmanager
async def lifespan(app):
    app.state.queue = asyncio.Queue(maxsize=128)
    task = asyncio.create_task(serve(app.state.queue, infer))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(lifespan=lifespan)


@app.post("/v1/completions")
async def complete(req: Completion):
    future = asyncio.get_running_loop().create_future()
    try:
        app.state.queue.put_nowait((req, future))
    except asyncio.QueueFull:
        raise HTTPException(429, "CPU queue full")
    return await future
