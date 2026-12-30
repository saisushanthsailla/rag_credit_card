import os

from chunking.semantic_chunking import semantic_chunking
from chunking.table_chunking import table_chunking
from chunking.combined_chunks import combine_chunks
from utils.metadata import enrich_metadata, format_docs
from embeddings.embeddings import load_embedding_model

from vectorstore.faiss_store import (
    create_vectorstore,
    save_vectorstore,
    load_vectorstore
)

from retrival.retriver import get_relevant_documents
from generation.llm_generation import load_llm

from langchain_community.document_loaders import PyPDFLoader
import pdfplumber

from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_classic.output_parsers import (
    StructuredOutputParser,
    ResponseSchema
)


# --------------------------------
# Configuration
# --------------------------------

FAISS_PATH = "faiss_index"
PDF_PATH = "data/mitc-credit-cards.pdf"


# --------------------------------
# Text extraction
# --------------------------------

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()


# --------------------------------
# Table extraction
# --------------------------------

extracted_tables = []

with pdfplumber.open(PDF_PATH) as pdf:

    for page_num, page in enumerate(pdf.pages):

        tables = page.extract_tables()

        for table in tables:

            extracted_tables.append({
                "page": page_num + 1,
                "table": table
            })


# --------------------------------
# Embedding model
# --------------------------------

embedding_model = load_embedding_model()


# --------------------------------
# Vector store
# --------------------------------

faiss_file = os.path.join(FAISS_PATH, "index.faiss")
pkl_file = os.path.join(FAISS_PATH, "index.pkl")


if os.path.exists(faiss_file) and os.path.exists(pkl_file):

    print("Existing FAISS vector store found.")
    print("Loading existing vector store...")

    vectorstore = load_vectorstore(
        embeddings=embedding_model,
        path=FAISS_PATH
    )

    print("FAISS vector store loaded successfully!")


else:

    print("FAISS vector store not found.")

    if not pages:
        raise ValueError("PDF documents are empty.")

    # Text splitter
    normal_text = semantic_chunking(pages)
    table_text = table_chunking(extracted_tables)

    combined_text = combine_chunks(normal_text, table_text)

    all_documents = enrich_metadata(combined_text)

    if not all_documents:
        raise ValueError("No documents available to create FAISS.")

    print("Creating a new FAISS vector store...")

    vectorstore = create_vectorstore(
        documents=all_documents,
        embeddings=embedding_model
    )

    save_vectorstore(
        vectorstore=vectorstore,
        path=FAISS_PATH
    )

    print("FAISS vector store created and saved successfully!")


# --------------------------------
# Create retriever
# --------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# --------------------------------
# Load LLM
# --------------------------------

llm = load_llm()


# --------------------------------
# Structured output schema
# --------------------------------

schema = [

    ResponseSchema(
        name="answer",
        description="A clear and accurate answer based only on the retrieved Axis Bank MITC context."
    ),

    ResponseSchema(
        name="status",
        description="Answer status: answered, partially_answered, or not_found."
    ),

    ResponseSchema(
        name="sources",
        description="Relevant source document names and PDF page numbers supporting the answer."
    )

]

parser = StructuredOutputParser.from_response_schemas(schema)


# --------------------------------
# Prompt template
# --------------------------------

template = PromptTemplate(
    template="""
    You are an Axis Bank MITC documentation assistant.

    Answer using only the provided context.

    Instructions:
    1. Do not make up information.
    2. If information is unavailable, clearly mention it.
    3. Preserve exact fees, amounts, percentages and conditions.
    4. Mention relevant PDF page numbers.
    5. Set status to answered, partially_answered, or not_found.
    6. Include the relevant source document and page references.

    Context:
    {context}

    Question:
    {question}

    {format_instruction}
    """,

    input_variables=["context", "question"],

    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)


# --------------------------------
# LCEL chain
# --------------------------------

parallel_chain = RunnableParallel({

    "context": retriever | RunnableLambda(format_docs),

    "question": RunnablePassthrough()

})


rag_chain = parallel_chain | template | llm | parser


# --------------------------------
# Test RAG
# --------------------------------

question = "what are the types of cards available?"

response = rag_chain.invoke(question)

print("\nStructured RAG Output:")
print(response)

print("\nAnswer:")
print(response["answer"])

print("\nStatus:")
print(response["status"])

print("\nSources:")
print(response["sources"])