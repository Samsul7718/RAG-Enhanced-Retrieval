
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import CrossEncoder


# 1. Load Cross-Encoder model
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(RERANKER_MODEL)


# 2. Rerank already-retrieved documents
def rerank_candidates(
    query: str,
    retrieved_results: list,
    top_n: int = 3
):

    # Check if retrieval returned any documents
    if not retrieved_results:
        return []

    # Step 1: Prepare query-document pairs
    pairs = [
        (query, document.page_content)
        for document, distance in retrieved_results
    ]

    # Step 2: Calculate Cross-Encoder scores
    rerank_scores = reranker.predict(pairs)

    # Step 3: Combine documents and scores
    reranked_results = []

    for (document, distance), rerank_score in zip(
        retrieved_results,
        rerank_scores
    ):

        reranked_results.append(
            (
                document,
                float(distance),
                float(rerank_score)
            )
        )

    # Step 4: Sort by Cross-Encoder score (highest first)
    reranked_results.sort(
        key=lambda item: item[2],
        reverse=True
    )

    # Step 5: Return top N documents
    return reranked_results[:top_n]


# 3. Main function for independent testing
def main():

    from app.vectorstore.vector_store import get_vector_store

    print("\n========== CROSS-ENCODER RERANKING ==========")

    query = input("\nEnter your question: ")

    # Retrieve candidates using normal semantic search
    vector_store = get_vector_store()

    retrieved_results = vector_store.similarity_search_with_score(
        query=query,
        k=10
    )

    # Rerank retrieved candidates
    results = rerank_candidates(
        query=query,
        retrieved_results=retrieved_results,
        top_n=3
    )

    print("\n========== RERANKED RESULTS ==========")

    for rank, (document, distance, rerank_score) in enumerate(
        results,
        start=1
    ):

        print(f"\nResult {rank}")

        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)

        print("\nChroma distance:")
        print(distance)

        print("\nCross-Encoder score:")
        print(rerank_score)

    print("\n========== RERANKING COMPLETED ==========")


if __name__ == "__main__":
    main()
