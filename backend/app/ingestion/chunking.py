import sys
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.ingestion.doc_loader import load_local_documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    return chunks

def main():
    documents = load_local_documents()
    chunks = split_documents(documents)
    
    print("Total original documents:", len(documents))
    print("Total chunks created:", len(chunks))
    
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n--- CHUNK {index} ---")
        print("Content:", chunk.page_content)
        print("Metadata:", chunk.metadata)
    

if __name__ == "__main__":
    main()
    