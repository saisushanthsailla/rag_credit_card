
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

    # Remove empty strings
    normal_text = [
        text.strip()
        for text in normal_text
        if text and text.strip()
    ]

    # Prepare metadata for each input string
    metadatas = [
        {
            "page": page_num + 1,
            "content_type": "text",
            "source": "Axis Bank MITC"
        }
        for page_num in range(len(normal_text))
    ]

    # Generate semantic chunks
    documents = semantic_chunker.create_documents(
        texts=normal_text,
        metadatas=metadatas
    )

    return documents

