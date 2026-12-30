
from rag_pipeline import initialize_rag, ask_question

# Initialize RAG
rag_chain = initialize_rag()

# Ask a question
question = "What are the types of cards available?"

response = ask_question(rag_chain, question)

print("\nAnswer:", response["answer"])
print("\nStatus:", response["status"])
print("\nSources:", response["sources"])
