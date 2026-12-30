
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# 2. Initialize Semantic Chunker
semantic_chunker = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=90
)

def semantic_chunking(normal_text):

    # Accept either a single string or a list of strings
    if isinstance(normal_text, str):
        normal_text = [normal_text]

    # Preserve page numbers while accepting PDF Documents and plain strings.
    texts = []
    metadatas = []
    for page_num, item in enumerate(normal_text):
        text = item if isinstance(item, str) else item.page_content
        if not text or not text.strip():
            continue
        texts.append(text.strip())
        metadatas.append({
            "page": page_num + 1,
            "content_type": "text",
            "source": "Axis Bank MITC"
        })
    # Generate semantic chunks
    documents = semantic_chunker.create_documents(
        texts=texts,
        metadatas=metadatas
    )

    return documents

