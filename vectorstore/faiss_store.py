
from langchain_community.vectorstores import FAISS


def create_vectorstore(documents, embeddings):

    # Convert documents into embeddings
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vectorstore


def save_vectorstore(vectorstore, path="vectorstore/faiss_index"):

    # Save FAISS index locally
    vectorstore.save_local(path)

    print("FAISS index saved successfully!")


def load_vectorstore(embeddings, path="vectorstore/faiss_index"):

    # Load previously saved FAISS index
    vectorstore = FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore
