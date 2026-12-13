from pathlib import Path
from rag_core import _chunk_text


for faq_file in sorted(Path("faqs").glob("*.md")):
    text = faq_file.read_text(encoding="utf-8")
    chunks = _chunk_text(text)

    print(f"{faq_file.name}: {len(chunks)} chunks")
    for index, chunk in enumerate(chunks, start=1):
        print(f"Chunk {index} ({len(chunk)} characters):")
        print(chunk)
