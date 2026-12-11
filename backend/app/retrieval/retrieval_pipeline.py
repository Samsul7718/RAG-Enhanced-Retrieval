import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retriever import (
    normal_search,
    semantic_rerank_search
)

from app.retrieval.hyde import (
    hyde_search,
    hyde_rerank_search
)


def retrieve_documents(
    query: str,
    search_mode: str = "semantic",
    k: int = 10,
    top_n: int = 3,
    department: str = None
):

    # ======================================
    # 1. NORMAL SEMANTIC SEARCH
    # ======================================

    if search_mode == "semantic":

        results = normal_search(
            query=query,
            k=top_n,
            department=department
        )

        hypothetical_document = None

    # ======================================
    # 2. SEMANTIC + RERANKING
    # ======================================

    elif search_mode == "semantic_rerank":

        results = semantic_rerank_search(
            query=query,
            k=k,
            top_n=top_n,
            department=department
        )

        hypothetical_document = None

    # ======================================
    # 3. HYDE SEARCH
    # ======================================

    elif search_mode == "hyde":

        hypothetical_document, results = hyde_search(
            query=query,
            k=top_n,
            department=department
        )

    # ======================================
    # 4. HYDE + RERANKING
    # ======================================

    elif search_mode == "hyde_rerank":

        hypothetical_document, results = hyde_rerank_search(
            query=query,
            k=k,
            top_n=top_n,
            department=department
        )

    else:

        raise ValueError(
            "Invalid search_mode. Choose: "
            "semantic, semantic_rerank, hyde, hyde_rerank"
        )

    # ======================================
    # 5. RETURN UNIFIED RESULT
    # ======================================

    return {
        "query": query,
        "search_mode": search_mode,
        "hypothetical_document": hypothetical_document,
        "results": results
    }


# ==========================================
# MAIN FUNCTION - TESTING
# ==========================================

def main():

    print("\n========== RETRIEVAL PIPELINE ==========")

    query = input("\nEnter your question: ")

    print("\nSelect Retrieval Mode:")
    print("1. Semantic Search")
    print("2. Semantic + Reranking")
    print("3. HyDE Search")
    print("4. HyDE + Reranking")

    choice = input("\nEnter choice (1-4): ")

    modes = {
        "1": "semantic",
        "2": "semantic_rerank",
        "3": "hyde",
        "4": "hyde_rerank"
    }

    if choice not in modes:
        print("Invalid choice!")
        return

    # Call the central pipeline
    output = retrieve_documents(
        query=query,
        search_mode=modes[choice],
        k=10,
        top_n=3
    )

    print("\n========== PIPELINE OUTPUT ==========")

    print("\nSearch Mode:", output["search_mode"])

    if output["hypothetical_document"]:
        print("\nHypothetical Document:")
        print(output["hypothetical_document"])

    for rank, result in enumerate(output["results"], start=1):

        print(f"\n========== RESULT {rank} ==========")

        document = result[0]
        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)

        print("\nChroma Distance:")
        print(result[1])

        if len(result) == 3:
            print("\nCross-Encoder Score:")
            print(result[2])


if __name__ == "__main__":
    main()
