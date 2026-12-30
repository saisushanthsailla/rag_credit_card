from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("mitc-credit-cards.pdf")
pages = loader.load()

print("Total pages:", len(pages))
print(pages[0].page_content)