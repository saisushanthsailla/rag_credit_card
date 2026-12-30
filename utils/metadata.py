
def enrich_metadata(documents):

    for doc in documents:

        # Add default metadata if missing
        doc.metadata.setdefault(
            "source", "mitc-credit-cards.pdf"
        )

        doc.metadata.setdefault(
            "page", None
        )

        doc.metadata.setdefault(
            "content_type", "text"
        )

        # Add project information
        doc.metadata["document_name"] = "Axis Bank MITC"

    return documents


def format_docs(docs):
    formatted = []
    for doc in docs:
        page = doc.metadata.get("page")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Page N/A"
        source = doc.metadata.get("source", "Axis Bank MITC")
        formatted.append(f"\n{doc.page_content}")
    return "\n\n".join(formatted)

