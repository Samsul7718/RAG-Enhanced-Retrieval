import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.vectorstore.vector_store import get_vector_store
from app.retrieval.reranker import rerank_candidates

load_dotenv()


def generate_hypothetical_document(query: str) -> str:

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = f"""
    Write a short hypothetical document passage
    that directly answers this question.

    Question: {query}

    Write only the passage.
    """

    response = llm.invoke(prompt)

    return response.content


# ==========================================
# 1. HYDE ONLY
# ==========================================

def hyde_search(query: str, k: int = 3, department: str = None):

    hypothetical_document = generate_hypothetical_document(query)

    vector_store = get_vector_store()

    search_filter = {"department": department} if department else None

    results = vector_store.similarity_search_with_score(
        query=hypothetical_document,
        k=k,
        filter=search_filter
    )

    return hypothetical_document, results


# ==========================================
# 2. HYDE + RERANKING
# ==========================================

def hyde_rerank_search(
    query: str,
    k: int = 10,
    top_n: int = 3,
    department: str = None
):

    hypothetical_document = generate_hypothetical_document(query)

    vector_store = get_vector_store()

    search_filter = {"department": department} if department else None

    # Step 1: Retrieve candidates using HyDE
    retrieved_results = vector_store.similarity_search_with_score(
        query=hypothetical_document,
        k=k,
        filter=search_filter
    )

    # Step 2: Rerank candidates using the original query
    reranked_results = rerank_candidates(
        query=query,
        retrieved_results=retrieved_results,
        top_n=top_n
    )

    return hypothetical_document, reranked_results




def main():

    query = input("\nEnter your question: ")

    # OPTION 1: HYDE ONLY
    hypothetical_document, results = hyde_search(
        query=query,
        k=3
    )

    # OPTION 2: HYDE + RERANKING
    # Comment OPTION 1 and uncomment OPTION 2 when needed.

    # hypothetical_document, results = hyde_rerank_search(
    #     query=query,
    #     k=10,
    #     top_n=3
    # )

    print("\nHypothetical Document:")
    print(hypothetical_document)

    print("\n========== SEARCH RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        # HyDE-only returns (document, distance)
        if len(result) == 2:
            document, distance = result
            print(f"\nResult {rank}")
            print(document.page_content)
            print("Chroma Distance:", distance)

        # HyDE + reranking returns (document, distance, rerank_score)
        else:
            document, distance, rerank_score = result
            print(f"\nResult {rank}")
            print(document.page_content)
            print("Chroma Distance:", distance)
            print("Cross-Encoder Score:", rerank_score)


if __name__ == "__main__":
    main()


# How long can a customer wait before requesting their money back?