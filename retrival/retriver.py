
def get_relevant_documents(vectorstore, query, k=4):

    # Search FAISS for relevant documents
    retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

    return results
