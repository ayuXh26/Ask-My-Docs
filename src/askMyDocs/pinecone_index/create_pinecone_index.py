from src.askMyDocs.ingestion.pinecone_vector_store import create_vector_store

if __name__ == "__main__":

    index_name = "ask-my-docs-350-50-v2"

    print(f"Creating index: {index_name}")

    create_vector_store(index_name=index_name)

    print(f"{index_name} - index creation completed!")
