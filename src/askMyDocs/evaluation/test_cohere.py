
from langchain_core.documents import Document

from src.askMyDocs.reranker.reranker import create_reranker

reranker = create_reranker()

documents = [
    Document(
        page_content="A web crawler collects web pages for search engines."
    ),
    Document(
        page_content="A database stores application information."
    )
]

result = reranker.compress_documents(
    documents,
    "What is a web crawler?"
)

print("Cohere test successful!")
print("Results:", len(result))

for doc in result:
    print(doc.page_content)
