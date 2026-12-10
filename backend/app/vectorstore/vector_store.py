import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from langchain_chroma import Chroma

from app.ingestion.embedding import get_embedding_model
from app.ingestion.doc_loader import load_local_documents
from app.ingestion.chunking import split_documents
from app.ingestion.metadata_enrichment import enrich_metadata



# 1. Define the backend directory
# BACKEND_DIR = Path(__file__).resolve().parents[2]

# 2. Define where ChromaDB will store its data
# CHROMA_DIR = BACKEND_DIR / "data" / "chroma_db"
CHROMA_DIR = PROJECT_ROOT / "backend"/ "data" / "chroma_db"

# 3. Collection name
COLLECTION_NAME = "advanced_rag"


def get_vector_store():

    # Get the embedding model
    embedding_model = get_embedding_model()

    # Connect to persistent ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store


def store_documents(chunks):

    # Get ChromaDB connection
    vector_store = get_vector_store()

    # Use our enriched chunk IDs as Chroma record IDs
    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    # Store text, metadata and generated embeddings
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    return vector_store


# 6. Main function
def main():

    print("\n========== DOCUMENT INGESTION ==========")

    # Load documents
    documents = load_local_documents()
    print("Loaded documents:", len(documents))

    # Split documents into chunks
    chunks = split_documents(documents)
    print("Total chunks:", len(chunks))

    # Enrich metadata
    enriched_chunks = enrich_metadata(chunks)
    print("Metadata enrichment completed!")

    # Store in ChromaDB
    vector_store = store_documents(enriched_chunks)

    print("\n========== CHROMADB STORAGE ==========")

    vector_store = get_vector_store()

    collection = vector_store._collection

    print("Collection name:", COLLECTION_NAME)
    print("Total stored records:", collection.count())

    # Retrieve stored data, including embeddings
    stored_data = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    print("\n========== STORED EMBEDDING DATA ==========")

    for index in range(len(stored_data["ids"])):

        print("\nRecord:", index + 1)

        print("Chroma ID:")
        print(stored_data["ids"][index])

        print("\nOriginal text:")
        print(stored_data["documents"][index][:200])

        print("\nMetadata:")
        print(stored_data["metadatas"][index])

        # Get stored embedding vector
        embedding_vector = stored_data["embeddings"][index]

        print("\nFirst 10 embedding values:")
        print(embedding_vector[:10])

        print("\nEmbedding dimensions:")
        print(len(embedding_vector))

    print("\n========== STORAGE COMPLETED ==========")


if __name__ == "__main__":
    main()
