"""Serve one of Cloudflare's open decision models on a rented Modal GPU.

    CLEF_MODEL=clef-flash   9B parameters, 19 GB of weights, one L40S (48 GB)      [default]
    CLEF_MODEL=clef-2       57B parameters, 114 GB of weights, one H200 (141 GB)

The server answers the request the model cards document, POST /v1/systemone, and batches
requests that arrive together into one forward pass.

    uv run --with modal modal setup                                # once: sign in to Modal
    uv run --with modal modal run deploy/modal_clef.py::download   # once: copy the weights to a Modal volume
    uv run --with modal modal deploy deploy/modal_clef.py          # prints the URL for SYSTEMONE_URL

The server asks for a bearer token, kept in the Modal secret "askcity-systemone" as SYSTEMONE_TOKEN
(any long random string; put the same value in .env):
    modal secret create askcity-systemone SYSTEMONE_TOKEN=...
The GPU is billed by the second while a container is up and stops five minutes after the last request.
`modal app stop askcity-clef-flash` stops it at once.
"""
import os
from pathlib import Path

import modal

# transformers: each model card names the version it was saved with. clef-2's Qwen4 classes are only on main.
MODELS = {
    "clef-flash": {"gpu": "L40S", "transformers": "transformers==5.10.2", "load": {}, "batch_tokens": 60_000},
    "clef-2": {
        "gpu": "H200",
        "transformers": "git+https://github.com/huggingface/transformers.git",
        "load": {"offload_ngram_to_cpu": True},
        "batch_tokens": 60_000,
    },
}
MODEL = os.getenv("CLEF_MODEL") or "clef-flash"
SPEC = MODELS[MODEL]
REPO = f"Cloudflare/{MODEL}"
WEIGHTS = f"/weights/{MODEL}"
GPU = os.getenv("CLEF_GPU") or SPEC["gpu"]
MAX_BATCH_TOKENS = int(os.getenv("CLEF_BATCH_TOKENS") or SPEC["batch_tokens"])  # padded tokens in one forward pass
CONTAINERS = int(os.getenv("CLEF_CONTAINERS") or 1)  # GPUs to spread a burst of requests over
MAX_BATCH = 48
GATHER_MS = 8  # how long the batcher waits for more requests once it has one

app = modal.App(f"askcity-{MODEL}")
volume = modal.Volume.from_name("clef-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "torchvision",
        "accelerate",
        "safetensors",
        "tiktoken",
        "pillow",
        "huggingface_hub[hf_transfer]",
        "fastapi",
        SPEC["transformers"],
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "CLEF_MODEL": MODEL, "CLEF_GPU": GPU, "CLEF_CONTAINERS": str(CONTAINERS), "CLEF_BATCH_TOKENS": str(MAX_BATCH_TOKENS)})
)


@app.function(image=image, volumes={"/weights": volume}, timeout=3 * 3600, cpu=8)
def download() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, local_dir=WEIGHTS)
    volume.commit()
    size = sum(f.stat().st_size for f in Path(WEIGHTS).rglob("*") if f.is_file())
    print(f"{REPO}: {size / 1e9:.1f} GB in the volume")


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/weights": volume},
    secrets=[modal.Secret.from_name("askcity-systemone")],
    max_containers=CONTAINERS,
    scaledown_window=300,
    timeout=3600,
    memory=32768 if MODEL == "clef-flash" else 65536,
)
@modal.concurrent(max_inputs=512, target_inputs=512 if CONTAINERS == 1 else 32)
class Server:
    @modal.enter()
    def load(self) -> None:
        import sys
        import time

        import torch

        t = time.time()
        sys.path.insert(0, WEIGHTS)
        import joint_schema_model as jsm

        self.jsm, self.torch = jsm, torch
        self.model, self.processor = jsm.load_release_model(WEIGHTS, device="cuda", **SPEC["load"])
        self.device = next(self.model.head.parameters()).device
        self.queue = None
        self.served = {"requests": 0, "tokens": 0, "batches": 0, "gpu_seconds": 0.0}
        print(f"loaded in {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 1e9:.0f} GB on the GPU")

    def _forward(self, group: list) -> list:
        """One forward pass for a list of (encoded record, questions)."""
        with self.torch.inference_mode():
            batch = self.jsm.collate_records([e for e, _ in group], self.processor.tokenizer.pad_token_id, self.device)
            logits = self.model(batch)
        out = []
        for (encoded, questions), record_logits in zip(group, logits):
            out.append({
                q.question_id: self.jsm.systemone_answer(
                    questions[q.question_id], dict(zip(q.option_ids, ql.float().softmax(-1).tolist()))
                )
                for q, ql in zip(encoded.questions, record_logits)
            })
        return out

    async def _batcher(self) -> None:
        import asyncio
        import time

        while True:
            items = [await self.queue.get()]
            await asyncio.sleep(GATHER_MS / 1000)
            while not self.queue.empty() and len(items) < 512:
                items.append(self.queue.get_nowait())
            items.sort(key=lambda it: len(it[0].input_ids))  # similar lengths together, so little padding
            groups, group = [], []
            for it in items:
                longest = len(it[0].input_ids)  # sorted, so the newest is the longest
                if group and (len(group) >= MAX_BATCH or longest * (len(group) + 1) > MAX_BATCH_TOKENS):
                    groups.append(group)
                    group = []
                group.append(it)
            groups.append(group)
            for group in groups:
                t = time.perf_counter()
                try:
                    answers = await asyncio.to_thread(self._forward, [(e, q) for e, q, _ in group])
                    for (_, _, fut), a in zip(group, answers):
                        fut.set_result(a)
                except Exception as e:  # out of memory, a bad record: fail this batch, keep serving
                    self.torch.cuda.empty_cache()
                    for _, _, fut in group:
                        if not fut.done():
                            fut.set_exception(e)
                self.served["batches"] += 1
                self.served["gpu_seconds"] += time.perf_counter() - t

    @modal.asgi_app()
    def web(self):
        import asyncio
        import hmac

        from fastapi import FastAPI, HTTPException, Request

        api = FastAPI()
        token = os.environ["SYSTEMONE_TOKEN"]
        if len(token) < 24:
            raise RuntimeError("SYSTEMONE_TOKEN must be at least 24 characters")

        def check(request: Request) -> None:
            if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
                raise HTTPException(401, "bad token")

        @api.get("/health")
        async def health(request: Request) -> dict:
            check(request)
            return {"model": REPO, "gpu": GPU, **self.served}

        @api.post("/v1/systemone")
        async def systemone(request: Request) -> dict:
            check(request)
            body = await request.json()
            questions = body.get("questions")
            if "state" not in body or not isinstance(questions, dict) or not questions:
                raise HTTPException(400, "state and at least one question are required")
            for qid, q in questions.items():
                if not isinstance(q, dict) or q.get("type") not in ("noul", "choice", "score"):
                    raise HTTPException(400, f"{qid}: type must be noul, choice, or score")
                if q["type"] != "noul" and not q.get("criteria"):
                    raise HTTPException(400, f"{qid}: criteria must not be empty")
            try:
                encoded = self.jsm.encode_record(self.processor.tokenizer, body, processor=self.processor)
            except ValueError as e:
                raise HTTPException(413, str(e))
            if self.queue is None:
                self.queue = asyncio.Queue()
                asyncio.create_task(self._batcher())
            fut = asyncio.get_running_loop().create_future()
            await self.queue.put((encoded, questions, fut))
            try:
                answers = await fut
            except Exception as e:
                raise HTTPException(500, f"{type(e).__name__}: {str(e)[:200]}")
            self.served["requests"] += 1
            self.served["tokens"] += len(encoded.input_ids)
            return {
                "model": body.get("model") or REPO,
                "answers": answers,
                "usage": {"input_tokens": len(encoded.input_ids), "output_tokens": 0},
            }

        return api
