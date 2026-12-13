# FAQ RAG + Local API

This is a minimal FAQ retrieval and answer application with a browser chat UI.

## Contents
- `rag_core.py` — RAG core
- `api_server.py` — FastAPI app exposing `/health` and `/ask`
- `static/index.html` — browser chat UI
- `faqs/` — tiny sample corpus
- `requirements.txt`

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="your-key-here"


# Optional overrides
export FAQ_DIR=./faqs
export EMBED_MODEL=text-embedding-ada-002
export LLM_MODEL=gpt-4o-mini

# Run locally (bind to loopback for safety)
uvicorn api_server:app --host 127.0.0.1 --port 8000

# Test
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json'   -d '{"question":"How do I reset my password?","top_k":4}'
```

Open `http://127.0.0.1:8000/` in a browser to use the chat UI. Source filenames
in each answer link to the corresponding FAQ file.