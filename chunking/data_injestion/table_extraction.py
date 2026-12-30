
import pdfplumber

extracted_tables = []

with pdfplumber.open("data\mitc-credit-cards.pdf") as pdf:

    for page_num, page in enumerate(pdf.pages):

        tables = page.extract_tables()

        for table in tables:

            extracted_tables.append({
                "page": page_num + 1,
                "table": table
            })

print("Total extracted tables:", len(extracted_tables))
