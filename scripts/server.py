"""Loopback-only OpenAI chat endpoint with one resident model."""
import argparse
import json
import logging
from queue import Queue
from threading import Lock, Thread
from time import time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from nanochat import memory
from nanochat.releases import active_model


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "gptin"
    messages: list[Message] = Field(min_length=1, max_length=256)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    stream: bool = False
    store: bool = False
    stream_options: dict | None = None
    n: Literal[1] = 1


def error(code, message):
    return JSONResponse({"error": {"message": message,
                                   "type": "server_error" if code >= 500 else "invalid_request_error",
                                   "code": code}}, status_code=code)


def load(quantized):
    import torch
    from nanochat.checkpoint_manager import load_olmoe_checkpoint
    options = dict(device_map="auto", torch_dtype="auto")
    if quantized:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    source = active_model()
    print("Loading", source, flush=True)
    model, tok = load_olmoe_checkpoint(source, **options)
    model.eval()

    def prepare(req):
        messages = [m.model_dump() for m in req.messages]
        inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")
        prompt = inputs["input_ids"].shape[1]
        limit = req.max_completion_tokens or req.max_tokens
        if prompt + limit > model.config.max_position_embeddings:
            raise ValueError("Reduce prompt length or max_tokens to fit the model context.")
        params = dict(max_new_tokens=limit, do_sample=req.temperature > 0,
                      pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        if req.temperature:
            params.update(temperature=req.temperature, top_p=req.top_p)

        @torch.inference_mode()
        def generate(emit):
            if emit:
                from transformers import TextStreamer

                class Output(TextStreamer):
                    def on_finalized_text(self, text, stream_end=False):
                        if text:
                            emit(text)

                params["streamer"] = Output(tok, skip_prompt=True, skip_special_tokens=True)
            batch = inputs.to(model.get_input_embeddings().weight.device)
            tokens = model.generate(**batch, **params)[0, prompt:]
            count = len(tokens)
            eos = model.generation_config.eos_token_id
            stopped = count and tokens[-1].item() in (eos if isinstance(eos, list) else [eos])
            reason = "length" if count == limit and not stopped else "stop"
            return tok.decode(tokens, skip_special_tokens=True), reason, dict(
                prompt_tokens=prompt, completion_tokens=count, total_tokens=prompt + count)
        return generate
    return prepare


def create_app(prepare, personal=False):
    app = FastAPI(title="GPTin")
    busy = Lock()
    created = int(time())

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc):
        return error(400, "Invalid chat request. Check the supported fields at /docs.")

    @app.get("/health")
    def health():
        return {"status": "ready", "busy": busy.locked(), "model": "gptin"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [
            {"id": "gptin", "object": "model", "created": created, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def complete(req: Chat):
        if req.model != "gptin":
            return error(404, "Use the local model alias gptin.")
        if not busy.acquire(blocking=False):
            return error(429, "Model busy. Retry when the current response finishes.")
        meta = {"id": "chatcmpl-" + uuid4().hex, "created": int(time()), "model": req.model}
        delegated = False
        try:
            question = req.messages[-1]
            capture = req.store and question.role == "user"
            if personal and capture:
                raw = [m.model_dump() for m in req.messages]
                notes = memory.contextualize(raw)
                if notes is not raw:
                    enriched = req.model_copy(update={"messages": [Message(**m) for m in notes]})
                    try:
                        generate = prepare(enriched)
                    except ValueError:
                        generate = prepare(req)
                else:
                    generate = prepare(req)
            else:
                generate = prepare(req)

            def respond(emit):
                result = generate(emit)
                if capture and result[1] == "stop":
                    memory.capture(question.content, result[0], "api")
                return result
            if not req.stream:
                text, reason, usage = respond(None)
                return {**meta, "object": "chat.completion", "usage": usage,
                        "choices": [{"index": 0, "finish_reason": reason,
                                     "message": {"role": "assistant", "content": text}}]}
            queue = Queue()

            def worker():
                try:
                    _, reason, usage = respond(lambda text: queue.put(("text", text)))
                    queue.put(("finished", (reason, usage)))
                except Exception:
                    logging.exception("Streaming generation failed")
                    queue.put(("error", None))
                finally:
                    busy.release()

            def events():
                def chunk(delta, finish=None):
                    data = {**meta, "object": "chat.completion.chunk", "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish}]}
                    return "data: " + json.dumps(data) + "\n\n"

                yield chunk({"role": "assistant"})
                while True:
                    kind, value = queue.get()
                    if kind == "text":
                        yield chunk({"content": value})
                    elif kind == "finished":
                        reason, usage = value
                        yield chunk({}, reason)
                        if (req.stream_options or {}).get("include_usage"):
                            data = {**meta, "object": "chat.completion.chunk", "choices": [], "usage": usage}
                            yield "data: " + json.dumps(data) + "\n\n"
                        break
                    else:
                        yield 'data: {"error":{"message":"Generation failed"}}\n\n'
                        break
                yield "data: [DONE]\n\n"

            Thread(target=worker, daemon=True).start()
            delegated = True
            return StreamingResponse(events(), media_type="text/event-stream")
        except ValueError as exc:
            return error(400, str(exc))
        except Exception:
            logging.exception("Generation failed")
            return error(500, "Generation failed")
        finally:
            if not delegated:
                busy.release()
    return app


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--4bit", dest="quantized", action="store_true")
    parser.add_argument("--personal", action="store_true", help="Allow stored requests to use local notes")
    args = parser.parse_args()
    uvicorn.run(create_app(load(args.quantized), args.personal), host="127.0.0.1", port=args.port)
