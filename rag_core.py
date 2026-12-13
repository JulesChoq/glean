import os
import json
from typing import Dict, List, Tuple
from pathlib import Path

import numpy as np
from openai import OpenAI

# --- Config ---
FAQ_DIR = os.getenv("FAQ_DIR", str(Path(__file__).parent / "faqs"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-ada-002")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "4"))

# Initialize the OpenAI client (fail fast if key missing)
_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
if not _API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")
client = OpenAI(api_key=_API_KEY)

# Globals (preloaded at import)
_CHUNKS: List[str] = []
_SOURCES: List[str] = []
_CHUNK_EMBEDS: np.ndarray | None = None  # shape: (N, d)

# ---------------- Core utilities ----------------
def _chunk_text(text: str, size: int = CHUNK_SIZE) -> List[str]:
    """Split text at sentence endings without exceeding the chunk size. Aim for around 200 characters per chunk"""
    if size <= 0:
        raise ValueError("chunk size must be greater than zero")

    chunks = []
    start = 0

    while start < len(text):
        # Limit each chunk to the requested size.
        end = min(start + size, len(text))

        if end < len(text):
            # Prefer the last complete sentence within the size limit.
            sentence_end = text.rfind(".", start, end)
            while sentence_end != -1:
                next_character = text[sentence_end + 1:sentence_end + 2]
                if not next_character or next_character.isspace():
                    end = sentence_end + 1
                    break
                sentence_end = text.rfind(".", start, sentence_end)

        # Remove surrounding whitespace before storing the chunk.
        chunks.append(text[start:end].strip())
        start = end

    return chunks


def _load_and_chunk_faqs(faq_dir: str) -> Tuple[List[str], List[str]]:
    """Load Markdown FAQs and return their chunks and source filenames."""
    chunks: List[str] = []
    sources: List[str] = []

    faq_path = Path(faq_dir)
    markdown_files = sorted(faq_path.glob("*.md"))

    if not markdown_files:
        raise ValueError(f"No Markdown FAQ files found in {faq_dir}")

    for markdown_file in markdown_files:
        # Read each FAQ as UTF-8 text and split it into searchable chunks.
        text = markdown_file.read_text(encoding="utf-8")
        file_chunks = _chunk_text(text)

        # Keep one source filename for every chunk so citations can trace back.
        chunks.extend(file_chunks)
        sources.extend([markdown_file.name] * len(file_chunks))

    return chunks, sources

def _embed_texts(texts: List[str]) -> np.ndarray:
    """Create embeddings for texts and return a (N, d) float32 array."""
    if not texts:
        raise ValueError("texts must not be empty")

    # Send all texts in one API request to produce one vector per text.
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )

    # Convert the API vectors to a NumPy matrix with a consistent float type.
    embeddings = [item.embedding for item in response.data]
    return np.asarray(embeddings, dtype=np.float32)

def _embed_query(q: str) -> np.ndarray:
    """Create an embedding for one query and return a (d,) float32 vector."""
    query = (q or "").strip()
    if not query:
        raise ValueError("query must not be empty")

    # Reuse the text embedding path, then select the single result vector.
    embedding = _embed_texts([query])[0]
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("query embedding has an invalid norm")
    return embedding / norm

def _generate_answer(context: str, question: str) -> Dict[str, object]:
    """Answer a question and report the source filenames it used."""
    context = (context or "").strip()
    question = (question or "").strip()
    if not context:
        raise ValueError("context must not be empty")
    if not question:
        raise ValueError("question must not be empty")

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Handle the user's message using the supplied FAQ context. "
                    "If it is a greeting, small talk, or unrelated to the FAQs, "
                    "reply exactly with \"I can help with the FAQs. What would you "
                    "like to know?\" and use an empty sources list. "
                    "For short phrases or commands that clearly ask for FAQ help, "
                    "answer them using only the supplied FAQ context. "
                    "Do not mention any filenames or add citations to the answer text. "
                    "Return JSON with exactly two keys: \"answer\" and \"sources\". "
                    "\"sources\" must contain only filenames from the context that "
                    "support the answer, with no extra or padded filenames. "
                    "If the context does not contain the answer, reply exactly: "
                    "{\"answer\":\"I don't know based on the provided FAQs.\","
                    "\"sources\":[]}"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("chat model returned an empty answer")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError("chat model returned invalid JSON") from exc
    if set(result) != {"answer", "sources"}:
        raise RuntimeError("chat model returned an invalid answer structure")
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise RuntimeError("chat model returned an empty answer")
    if not isinstance(result["sources"], list) or not all(
        isinstance(source, str) for source in result["sources"]
    ):
        raise RuntimeError("chat model returned invalid sources")

    return {
        "answer": result["answer"].strip(),
        "sources": list(dict.fromkeys(result["sources"])),
    }

# ---------------- Public API ----------------
def ask_faq_core(question: str, top_k: int = TOP_K_DEFAULT) -> Dict[str, object]:
    q = (question or "").strip()
    if not q:
        raise ValueError("question is required")
    if top_k <= 0:
        top_k = TOP_K_DEFAULT

    if _CHUNK_EMBEDS is None or len(_CHUNKS) == 0:
        raise RuntimeError("FAQ corpus has not been loaded")

    q_emb = _embed_query(q)

    sims = _CHUNK_EMBEDS @ q_emb  # cosine if rows are normalized
    top_idx = np.argsort(sims)[-top_k:][::-1]
    top_files = [_SOURCES[i] for i in top_idx]
    context_parts = [f"From {_SOURCES[i]}:\n{_CHUNKS[i]}" for i in top_idx]
    context = "\n\n".join(context_parts)

    generated = _generate_answer(context, q)
    answer = generated["answer"]
    normalized_answer = answer.casefold()
    if normalized_answer == "i can help with the FAQs. what would you like to know?".casefold():
        return {"answer": answer, "sources": []}
    if normalized_answer.startswith("i don't know"):
        return {"answer": answer, "sources": []}

    retrieved_sources = list(dict.fromkeys(top_files))
    sources_out = [
        source
        for source in generated["sources"]
        if source in retrieved_sources
    ]
    if not sources_out:
        raise RuntimeError("answer did not identify a retrieved source")

    return {"answer": answer, "sources": sources_out}

# ---------------- Module preload ----------------
def _preload() -> None:
    """Load, embed, normalize, and store the FAQ corpus."""
    global _CHUNKS, _SOURCES, _CHUNK_EMBEDS

    chunks, sources = _load_and_chunk_faqs(FAQ_DIR)
    embeddings = _embed_texts(chunks)

    if embeddings.shape[0] != len(chunks):
        raise RuntimeError("embedding count does not match chunk count")

    # L2 normalization makes each row unit length, so a dot product equals
    # cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise RuntimeError("FAQ embeddings contain an invalid norm")

    _CHUNKS = chunks
    _SOURCES = sources
    _CHUNK_EMBEDS = embeddings / norms

# Load the FAQ corpus once when the module starts.
_preload()

# ---------------- Optional CLI runner ----------------
def main_cli():
    q = input("Enter your question: ")
    print(json.dumps(ask_faq_core(q), indent=2))

if __name__ == "__main__":
    main_cli()
