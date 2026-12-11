import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from app.vectorstore.vector_store import get_vector_store


def normal_search(query: str, k: int = 3):

    # 1. Connect to existing ChromaDB
    vector_store = get_vector_store()

    # 2. Perform similarity search
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )

    return results


def main():

    print("\n========== NORMAL VECTOR SEARCH ==========")

    query = input("\nEnter your question: ")

    results = normal_search(query, k=3)

    print("\n========== RETRIEVED RESULTS ==========")

    for rank, (document, score) in enumerate(results, start=1):

        print(f"\nResult {rank}")

        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)

        print("\nDistance score:")
        print(score)


if __name__ == "__main__":
    main()