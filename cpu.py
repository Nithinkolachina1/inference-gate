"""A small local backend for checking the gateway without a GPU."""

import os
from threading import Lock

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

path = os.getenv("BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).eval()
app = FastAPI()
lock = Lock()


class Completion(BaseModel):
    prompt: str = Field(max_length=1000)
    max_tokens: int = Field(ge=1, le=512)


@app.post("/v1/completions")
@torch.inference_mode()
def complete(req: Completion):
    with lock:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": req.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        output = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=req.max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generated = output[0, len(inputs[0]) :]
        return {
            "choices": [
                {"text": tokenizer.decode(generated, skip_special_tokens=True)}
            ],
            "usage": {"completion_tokens": len(generated)},
        }
