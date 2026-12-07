"""Week 5 assessment backend: streaming, usage, retries helpers, and secured chat API."""
import asyncio
import json
import logging
import os
import secrets
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()
logger = logging.getLogger("week5")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
APP_API_KEY = os.getenv("APP_API_KEY", "local-dev-key-change-me")
TOKEN_LIMIT = int(os.getenv("TOKEN_LIMIT", "6000"))
USAGE_FILE = Path(os.getenv("USAGE_FILE", "usage_log.jsonl"))
ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

def count_tokens(messages: list[dict[str, Any]], model: str = "gpt-4o-mini") -> int:
    """Count message content tokens with tiktoken; fallback is conservative word count."""
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("o200k_base")
        return sum(len(enc.encode(str(m.get("content", "")))) for m in messages)
    except ImportError:
        return sum(max(1, len(str(m.get("content", "")).split())) for m in messages)

def log_usage(provider: str, model: str, input_tokens: int, output_tokens: int,
              input_usd_per_million: float = 0.15, output_usd_per_million: float = 0.60) -> dict:
    """Append a usage/cost record. Verify rates for your exact model before reporting cost."""
    cost = (input_tokens * input_usd_per_million + output_tokens * output_usd_per_million) / 1_000_000
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "date": date.today().isoformat(),
        "provider": provider, "model": model,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens, "cost_usd": round(cost, 8)
    }
    with USAGE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row

def get_today_usage() -> dict:
    total, cost = 0, 0.0
    today = date.today().isoformat()
    if USAGE_FILE.exists():
        for line in USAGE_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("date") == today:
                total += int(row.get("total_tokens", 0))
                cost += float(row.get("cost_usd", 0))
    return {"date": today, "total_tokens": total, "cost_usd": round(cost, 8)}

def get_openai_client():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured in the local .env file.")
    from openai import AsyncOpenAI
    return AsyncOpenAI(api_key=OPENAI_API_KEY)

async def stream_openai(prompt: str):
    """Yield OpenAI text chunks; requires a configured key and network access."""
    client = get_openai_client()
    stream = await client.chat.completions.create(
        model=OPENAI_MODEL, messages=[{"role": "user", "content": prompt}], stream=True
    )
    async for chunk in stream:
        if chunk.choices:
            text = chunk.choices[0].delta.content
            if text:
                yield text

class PromptIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)

class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=20000)

class Settings(BaseModel):
    api_key: str

class LLM:
    async def answer(self, history: list[dict[str, str]]) -> str:
        client = get_openai_client()
        response = await client.chat.completions.create(
            model=OPENAI_MODEL, messages=history
        )
        return response.choices[0].message.content or ""

STORE: dict[str, dict[str, list[dict[str, str]]]] = {}

def settings_dependency() -> Settings:
    return Settings(api_key=APP_API_KEY)

def llm_dependency() -> LLM:
    return LLM()

def store_dependency():
    return STORE

def require_api_key(
    x_api_key: str | None = Header(default=None),
    cfg: Settings = Depends(settings_dependency),
):
    if x_api_key is None:
        raise HTTPException(status_code=401, detail={"error": "API key missing"})
    if not secrets.compare_digest(x_api_key, cfg.api_key):
        raise HTTPException(status_code=403, detail={"error": "API key invalid"})
    return True

app = FastAPI(title="Week 5 Secured LLM Chat")
app.add_middleware(
    CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_credentials=False,
    allow_methods=["GET", "POST"], allow_headers=["Content-Type", "x-api-key"]
)

@app.exception_handler(HTTPException)
async def http_error_handler(request, exc: HTTPException):
    body = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=body)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/usage")
async def usage():
    return get_today_usage()

@app.post("/chat/stream")
async def chat_stream(body: PromptIn):
    msgs = [{"role": "user", "content": body.prompt}]
    if count_tokens(msgs, OPENAI_MODEL) > TOKEN_LIMIT:
        raise HTTPException(status_code=413, detail={"error": "Token limit exceeded"})
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail={"error": "OpenAI key not configured"})
    async def events():
        accumulated = []
        async for part in stream_openai(body.prompt):
            accumulated.append(part)
            yield "data: " + json.dumps({"text": part}) + "\n\n"
        yield "event: done\ndata: {}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")

@app.post("/sessions")
async def create_session(
    _=Depends(require_api_key), store=Depends(store_dependency)
):
    session_id = str(uuid.uuid4())
    store[session_id] = {"messages": []}
    return {"session_id": session_id}

@app.post("/sessions/{session_id}/chat")
async def chat(
    session_id: str, body: ChatIn, _=Depends(require_api_key),
    store=Depends(store_dependency), model: LLM=Depends(llm_dependency)
):
    if len(body.message) > 2000:
        raise HTTPException(status_code=413, detail={"error": "Message too long"})
    if session_id not in store:
        raise HTTPException(status_code=404, detail={"error": "Session not found"})
    history = store[session_id]["messages"]
    history.append({"role": "user", "content": body.message})
    try:
        answer = await model.answer(history)
    except Exception as exc:
        history.pop()
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail={"error": "LLM failure"}) from exc
    history.append({"role": "assistant", "content": answer})
    return {"session_id": session_id, "answer": answer}

@app.get("/sessions/{session_id}/messages")
async def messages(
    session_id: str, _=Depends(require_api_key), store=Depends(store_dependency)
):
    if session_id not in store:
        raise HTTPException(status_code=404, detail={"error": "Session not found"})
    return {"session_id": session_id, "messages": store[session_id]["messages"]}

# Simple retry helper for demonstrations; retry only 429 and 5xx.
def is_retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599

async def run_with_retries(operation, max_attempts: int = 5):
    from tenacity import retry, retry_if_exception, wait_exponential, stop_after_attempt, before_sleep_log
    def predicate(exc):
        status = getattr(exc, "status_code", getattr(exc, "status", None))
        return isinstance(status, int) and is_retryable_status(status)
    decorated = retry(
        retry=retry_if_exception(predicate),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(max_attempts),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )(operation)
    return await decorated()
