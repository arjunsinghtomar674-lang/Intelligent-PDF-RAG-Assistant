from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/RAG_Practice_Document_AI.pdf")

docs = data.load()

print(len(docs))