

from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"


def load_local_documents():

    documents = []

    # Source 1: Refund text file
    refund_path = DOCUMENT_DIR / "refund.txt"
    refund_docs = TextLoader(str(refund_path),encoding="utf-8").load()

    for doc in refund_docs:
        doc.metadata.update({
            "source_type": "local_document",
            "source_name": "refund.txt",
            "department": "Finance",
            "title": "Refund Policy",
        })

    documents.extend(refund_docs)

    # Source 2: Employee leave PDF
    leave_path = DOCUMENT_DIR / "leave_policy.pdf"
    leave_docs = PyPDFLoader(str(leave_path)).load()

    for doc in leave_docs:
        doc.metadata.update({
            "source_type": "local_document",
            "source_name": "leave_policy.pdf",
            "department": "Human Resources",
            "title": "Employee Leave Policy",
        })

    documents.extend(leave_docs)

    # Source 3: Technical CSV
    technical_path = DOCUMENT_DIR / "technical.csv"
    technical_docs = CSVLoader(str(technical_path),encoding="utf-8").load()

    for doc in technical_docs:
        doc.metadata.update({
            "source_type": "local_document",
            "source_name": "technical.csv",
            "department": "Information Technology",
            "title": "Technical Troubleshooting Guide",
        })

    documents.extend(technical_docs)

    return documents

def main():
    docs = load_local_documents()

    print(f"\nTotal document parts loaded: {len(docs)}")

    for index, doc in enumerate(docs, start=1):
        print(f"\nDocument {index}")
        print("Content:", doc.page_content[:200])
        print("Metadata:", doc.metadata)

if __name__ == "__main__":
    main()