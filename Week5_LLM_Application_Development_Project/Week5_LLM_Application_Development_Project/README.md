# Week 5 — LLM Application Development

Project files aligned to the supplied Week 5 assessment: SDK calls, streaming, token/cost tracking, retry and async demonstrations, tool execution and conversation memory, and a secured FastAPI backend with tests.

## Files
- `Week5_LLM_Application_Development.ipynb` — assessment notebook
- `app.py` — FastAPI application, streaming endpoint, usage endpoint, secured session chat
- `tests/test_app.py` — automated backend tests using a mocked LLM
- `requirements.txt` — Python dependencies
- `.env.example` — safe placeholder template
- `.gitignore` — excludes local secrets, caches, and test outputs

## Setup (Windows PowerShell)
1. Open this folder in VS Code.
2. Create and activate a virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and enter your own keys locally. Never upload `.env`.
5. Run tests:
   ```powershell
   pytest -q
   ```
6. Start the API:
   ```powershell
   uvicorn app:app --reload
   ```

## API routes
- `GET /health` — public health check
- `POST /chat/stream` — OpenAI Server-Sent Events stream (requires `OPENAI_API_KEY`)
- `GET /usage` — today's usage totals from local `usage_log.jsonl`
- `POST /sessions` — create authenticated session
- `POST /sessions/{session_id}/chat` — authenticated chat
- `GET /sessions/{session_id}/messages` — authenticated history

For authenticated routes, send `x-api-key` matching `APP_API_KEY` in your local `.env`.
The default is a development-only placeholder; set a private value before using beyond local tests.

## Verify streaming with curl
```powershell
curl.exe -N -X POST http://127.0.0.1:8000/chat/stream -H "Content-Type: application/json" -d "{\"prompt\":\"Explain an API in one sentence.\"}"
```

## Notes
- Provider calls require your own keys, network access, and may incur charges.
- Confirm model names and pricing in the provider's current documentation before running or reporting costs.
- The assessment's example timings are illustrative, not expected guaranteed results.
- Do not submit real customer data or secrets.
