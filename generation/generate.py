
from retrieval.retriever import get_relevant_documents
from langchain.output_parsers import StructuredOutputParser, ResponseSchema


def generate_answer(query, vectorstore, llm):

    schema = [
    ResponseSchema(name = "fact_1",description = "fact1 about the topic"),
    ResponseSchema(name = "fact_2",description = "fact2 about the topic"),
    ResponseSchema(name = "fact_3",description = "fact3 about the topic")
]

parser = StructuredOutputParser.from_response_schemas(schema)

    # Step 1: Retrieve relevant documents
    retrieved_docs = get_relevant_documents(
        vectorstore,
        query,
        k=4
    )

    # Step 2: Prepare context
    context = "\n\n".join(
        [
            f"Page: {doc.metadata.get('page')}\n"
            f"Content: {doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    # Step 3: Create prompt
    prompt = f"""
    You are an Axis Bank MITC documentation assistant.

    Answer using only the provided context.
    Do not make up information.
    If information is unavailable, say so.
    Mention the relevant page numbers.

    Context:
    {context}

    Question:
    {query}
    """

    # Step 4: Generate response using Groq

    parallel_chain = 

    return response.content
