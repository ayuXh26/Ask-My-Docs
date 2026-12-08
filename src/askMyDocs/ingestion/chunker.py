
import hashlib

from src.askMyDocs.ingestion.loader import load_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter


def generate_chunk_id(chunk):
    """
    Generate a deterministic ID using the source,
    page number, and chunk content.
    """

    unique_text = (
        str(chunk.metadata.get("source", ""))
        + str(chunk.metadata.get("page", ""))
        + chunk.page_content
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


def chunk_documents():

    files = load_documents()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=350,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(files)

    for chunk in chunks:
        chunk.metadata["chunk_id"] = generate_chunk_id(chunk)

    return chunks
