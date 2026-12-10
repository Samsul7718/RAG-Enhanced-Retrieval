import sys
from collections import defaultdict
from pathlib import Path
# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document
from app.ingestion.doc_loader import load_local_documents
from app.ingestion.chunking import split_documents


def enrich_metadata(chunks: list[Document]) -> list[Document]:

    # Maintain separate chunk numbering for each original document
    chunk_counters = defaultdict(int)

    for chunk in chunks:

        metadata = chunk.metadata

        # 1. Identify original document
        source_name = metadata.get("source_name", "unknown")
        source_type = metadata.get("source_type", "unknown")

        # 2. Generate a document ID
        document_id = f"{source_type}:{source_name}"

        # 3. Generate per-document chunk index
        chunk_index = chunk_counters[document_id]
        chunk_counters[document_id] += 1

        # 4. Add standardized metadata
        metadata.update({
            "document_id": document_id,
            "chunk_id": f"{document_id}#chunk-{chunk_index}",
            "chunk_index": chunk_index,
            "file_type": Path(source_name).suffix.replace(".", "").lower()
        })

        # 5. Add fallback values if metadata is missing
        if not metadata.get("department"):
            metadata["department"] = "Unknown"

        if not metadata.get("title"):
            metadata["title"] = Path(source_name).stem.replace("_", " ").title()

    return chunks


def main():

    # Step 1: Load documents
    documents = load_local_documents()

    # Step 2: Create chunks
    chunks = split_documents(documents)

    # Step 3: Enrich metadata
    enriched_chunks = enrich_metadata(chunks)

    print(f"\nTotal enriched chunks: {len(enriched_chunks)}")

    # Step 4: Inspect metadata
    for chunk in enriched_chunks:

        print("\n" + "=" * 60)

        print("Chunk ID:", chunk.metadata["chunk_id"])
        print("Document ID:", chunk.metadata["document_id"])
        print("Department:", chunk.metadata["department"])
        print("Title:", chunk.metadata["title"])
        print("Chunk Index:", chunk.metadata["chunk_index"])
        print("File Type:", chunk.metadata["file_type"])

        print("\nContent:")
        print(chunk.page_content[:200])


if __name__ == "__main__":
    main()
