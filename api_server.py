
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator
from rag_core import FAQ_DIR, ask_faq_core

app = FastAPI(title="FAQ RAG API", version="1.0.0")
FAQ_PATH = Path(FAQ_DIR).resolve()
UI_PATH = Path(__file__).parent / "static" / "index.html"


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    del request
    return JSONResponse(status_code=400, content={"detail": "Invalid request"})


class AskBody(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(4, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        return question


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(UI_PATH)


@app.get("/files/{filename}")
def get_faq_file(filename: str):
    if Path(filename).name != filename or Path(filename).suffix.lower() != ".md":
        raise HTTPException(status_code=404, detail="FAQ file not found")

    file_path = (FAQ_PATH / filename).resolve()
    if file_path.parent != FAQ_PATH or not file_path.is_file():
        raise HTTPException(status_code=404, detail="FAQ file not found")

    return FileResponse(file_path, media_type="text/markdown")


@app.post("/ask")
def ask(body: AskBody):
    try:
        result = ask_faq_core(body.question.strip(), top_k=body.top_k)
        return {"answer": result["answer"], "sources": result["sources"]}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except OpenAIError as e:
        raise HTTPException(status_code=500, detail="OpenAI request failed") from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail="RAG processing failed") from e
    except (OSError, UnicodeError) as e:
        raise HTTPException(status_code=500, detail="FAQ processing failed") from e
