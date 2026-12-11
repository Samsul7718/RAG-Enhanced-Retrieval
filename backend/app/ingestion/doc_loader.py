
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    Docx2txtLoader,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"


# ==========================================
# DOCUMENT LOADER
# ==========================================

def load_local_documents():

    documents = []

    # Supported document extensions
    supported_extensions = {
        ".txt",
        ".pdf",
        ".csv",
        ".docx"
    }

    # Check document directory
    if not DOCUMENT_DIR.exists():
        print("Document directory does not exist!")
        return documents

    # Dynamically find all documents
    file_paths = [
        path for path in DOCUMENT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    ]

    print(f"\nFound {len(file_paths)} document(s).")

    # Process each document
    for file_path in file_paths:

        extension = file_path.suffix.lower()

        print(f"\nLoading: {file_path.name}")

        try:

            # Select appropriate loader
            if extension == ".txt":

                loader = TextLoader(
                    str(file_path),
                    encoding="utf-8"
                )

            elif extension == ".pdf":

                loader = PyPDFLoader(str(file_path))

            elif extension == ".csv":

                loader = CSVLoader(
                    str(file_path),
                    encoding="utf-8"
                )

            elif extension == ".docx":

                loader = Docx2txtLoader(str(file_path))

            else:
                continue

            # Load document
            loaded_docs = loader.load()

            # Add metadata
            for doc in loaded_docs:

                doc.metadata.update({
                    "source_type": "local_document",
                    "source_name": file_path.name,
                    "department": "General",
                    "title": file_path.stem.replace("_", " ").title(),
                    "file_type": extension.replace(".", "")
                })

            documents.extend(loaded_docs)

            print(
                f"Successfully loaded {len(loaded_docs)} document parts."
            )

        except Exception as error:

            print(f"Failed to load {file_path.name}: {error}")

    return documents


# ==========================================
# TEST LOADER
# ==========================================

def main():

    docs = load_local_documents()

    print("\n========== LOADING SUMMARY ==========")

    print(f"Total document parts loaded: {len(docs)}")

    for index, doc in enumerate(docs, start=1):

        print(f"\nDocument {index}")

        print("Content:", doc.page_content[:200])

        print("Metadata:", doc.metadata)


if __name__ == "__main__":
    main()
