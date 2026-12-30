from langchain_core.documents import Document


def table_chunking(extracted_tables):

    table_documents = []

    for table_info in extracted_tables:

        # Extract table information
        table = table_info["table"]
        page_number = table_info["page"]

        if not table or len(table) < 2:
            continue

        # Extract column headers
        headers = table[0]

        # Clean headers
        headers = [
            str(header).strip() if header else f"Column_{i}"
            for i, header in enumerate(headers)
        ]

        # Process table rows
        for row in table[1:]:

            if not row:
                continue

            row = [
                str(value).strip() if value else ""
                for value in row
            ]

            # Skip completely empty rows
            if not any(row):
                continue

            # Create meaningful text
            row_text = []

            for header, value in zip(headers, row):

                if value:
                    row_text.append(f"{header}: {value}")

            content = (
                "Document: Axis Bank MITC\n"
                "Content Type: Table\n"
                + "\n".join(row_text)
            )

            # Create LangChain Document
            document = Document(
                page_content=content,
                metadata={
                    "source": "mitc-credit-cards.pdf",
                    "page": page_number,
                    "content_type": "table"
                }
            )

            table_documents.append(document)

    return table_documents
