from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

result = embeddings.embed_query(
    "What are the annual fees for Axis Bank credit cards?"
)

print("Embedding dimension:", len(result))
print("Embedding model working successfully!")