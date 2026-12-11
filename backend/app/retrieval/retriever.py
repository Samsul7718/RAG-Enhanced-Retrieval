
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.vectorstore.vector_store import get_vector_store
from app.retrieval.reranker import rerank_candidates


# ==========================================
# 1. NORMAL SEMANTIC SEARCH
# ==========================================

def normal_search(query: str, k: int = 3, department: str = None):

    # Step 1: Connect to ChromaDB
    vector_store = get_vector_store()

    # Step 2: Metadata filter (optional)
    search_filter = {"department": department} if department else None

    # Step 3: Perform semantic search
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
        filter=search_filter
    )

    return results


# ==========================================
# 2. SEMANTIC SEARCH + RERANKING
# ==========================================

def semantic_rerank_search(
    query: str,
    k: int = 10,
    top_n: int = 3,
    department: str = None
):

    # Step 1: Connect to ChromaDB
    vector_store = get_vector_store()

    # Step 2: Metadata filter (optional)
    search_filter = {"department": department} if department else None

    # Step 3: Retrieve initial candidates
    retrieved_results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
        filter=search_filter
    )

    # Step 4: Rerank retrieved candidates
    reranked_results = rerank_candidates(
        query=query,
        retrieved_results=retrieved_results,
        top_n=top_n
    )

    return reranked_results


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n========== SEMANTIC SEARCH ==========")

    query = input("\nEnter your question: ")

    # OPTION 1: NORMAL SEMANTIC SEARCH
    results = normal_search(
        query=query,
        k=3
    )

    # OPTION 2: SEMANTIC SEARCH + RERANKING
    # Comment OPTION 1 and uncomment OPTION 2.

    # results = semantic_rerank_search(
    #     query=query,
    #     k=10,
    #     top_n=3
    # )

    print("\n========== RETRIEVED RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\nResult {rank}")

        # Normal semantic search returns 2 values
        if len(result) == 2:

            document, distance = result

            print("\nContent:")
            print(document.page_content)

            print("\nMetadata:")
            print(document.metadata)

            print("\nChroma Distance:")
            print(distance)

        # Semantic + reranking returns 3 values
        else:

            document, distance, rerank_score = result

            print("\nContent:")
            print(document.page_content)

            print("\nMetadata:")
            print(document.metadata)

            print("\nChroma Distance:")
            print(distance)

            print("\nCross-Encoder Score:")
            print(rerank_score)


if __name__ == "__main__":
    main()
