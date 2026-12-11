import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from app.vectorstore.vector_store import get_vector_store


def metadata_filtered_search(
    query: str,
    k: int = 3,
    department: str = None
):

    # 1. Connect to ChromaDB
    vector_store = get_vector_store()

    # 2. Create metadata filter
    search_filter = None

    if department:
        search_filter = {
            "department": department
        }

    # 3. Search ChromaDB
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
        filter=search_filter
    )

    return results


def main():

    print("\n========== METADATA FILTERING ==========")

    query = input("\nEnter your question: ")

    department = input(
        "\nEnter department (Finance / Human Resources / Information Technology)"
        "\nLeave empty to search all departments: "
    ).strip()

    # Convert empty input to None
    if not department:
        department = None

    results = metadata_filtered_search(
        query=query,
        k=3,
        department=department
    )

    print("\n========== SEARCH RESULTS ==========")

    for rank, (document, score) in enumerate(results, start=1):

        print(f"\nResult {rank}")

        print("Content:")
        print(document.page_content)

        print("\nDepartment:")
        print(document.metadata.get("department"))

        print("\nChunk ID:")
        print(document.metadata.get("chunk_id"))

        print("\nDistance score:")
        print(score)


if __name__ == "__main__":
    main()


# 1 How many days can employees take leave?(without department)

# 2 Question: How many days can employees take leave?
#   Department: Human Resources

# 3 Question: How many days can employees take leave?
#   Department: Finance