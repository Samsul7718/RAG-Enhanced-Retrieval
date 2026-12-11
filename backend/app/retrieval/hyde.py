import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.vectorstore.vector_store import get_vector_store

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


def hyde_search(query: str, k: int = 3):

    # Step 1: Generate hypothetical document
    hypothetical_document = generate_hypothetical_document(query)

    # Step 2: Connect to ChromaDB
    vector_store = get_vector_store()

    # Step 3: Search using hypothetical document
    results = vector_store.similarity_search_with_score(
        query=hypothetical_document,
        k=k
    )

    return results


def main():

    print("\n========== HYDE SEARCH ==========")

    query = input("\nEnter your question: ")

    hypothetical_document = generate_hypothetical_document(query)

    print("\nHypothetical Document:")
    print(hypothetical_document)

    # Search ChromaDB using hypothetical document
    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query=hypothetical_document,
        k=3
    )

    print("\n========== HYDE RETRIEVAL RESULTS ==========")

    for rank, (document, score) in enumerate(results, start=1):

        print(f"\nResult {rank}")

        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)

        print("\nDistance Score:")
        print(score)


if __name__ == "__main__":
    main()

# How long can a customer wait before requesting their money back?