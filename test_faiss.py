from embeddings.embeddings import load_embedding_model
from vectorstore.faiss_store import load_vectorstore

FAISS_PATH = "faiss_index"

embedding_model = load_embedding_model()

vectorstore = load_vectorstore(
    embeddings=embedding_model,
    path=FAISS_PATH
)

print("FAISS index loaded successfully!")

results = vectorstore.similarity_search(
    "What are the annual fees for Axis Bank credit cards?",
    k=3
)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print("Content:", doc.page_content[:500])
    print("Metadata:", doc.metadata)