import rag_core


context = (
    "From faq_employee.md:\n"
    "TechFlow offers unlimited PTO with a minimum requirement of 15 days "
    "per year."
)
question = "What is the PTO policy?"

result = rag_core._generate_answer(context, question)

assert set(result) == {"answer", "sources"}
assert result["answer"]
assert result["sources"] == ["faq_employee.md"]
print("Answer:", result["answer"])
print("Sources:", result["sources"])

redirect = rag_core._generate_answer(context, "Hello!")

assert redirect == {
    "answer": "I can help with the FAQs. What would you like to know?",
    "sources": [],
}
print("Redirect:", redirect)
