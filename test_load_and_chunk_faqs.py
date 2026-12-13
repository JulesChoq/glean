from rag_core import _load_and_chunk_faqs


chunks, sources = _load_and_chunk_faqs("faqs")

assert len(chunks) == len(sources)
assert all(len(chunk) <= 200 for chunk in chunks)
assert set(sources) == {
    "faq_auth.md",
    "faq_employee.md",
    "faq_sso.md",
}

print(f"Loaded {len(chunks)} chunks from {len(set(sources))} FAQ files.")
print("chunks:")
for index, chunk in enumerate(chunks, start=1):
    print(f"{index}: {chunk!r}")

print("\nsources:")
for index, source in enumerate(sources, start=1):
    print(f"{index}: {source}")
