
import streamlit as st
import sys
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BACKEND_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BACKEND_DIR))

DOCUMENT_DIR = BACKEND_DIR / "data" / "documents"
DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. IMPORT EXISTING PROJECT FUNCTIONS
# ==========================================

from app.retrieval.retrieval_pipeline import retrieve_documents

# Assumption: chroma_store.py has a main()
# function that runs your complete ingestion workflow.
from app.vectorstore.vector_store import main as run_ingestion


# ==========================================
# 3. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="🧠",
    layout="wide"
)


# ==========================================
# 4. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #4f46e5;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

div[data-testid="stExpander"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🧠 Advanced RAG Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload documents and ask intelligent questions using advanced retrieval.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. SIDEBAR - DOCUMENT UPLOAD
# ==========================================

with st.sidebar:

    st.header("📁 Knowledge Base")

    st.write("Upload your documents.")

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "txt", "csv", "docx"],
        accept_multiple_files=True
    )

    # ======================================
    # UPLOAD AND INGESTION BUTTON
    # ======================================

    if st.button(
        "🚀 Upload & Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please select at least one document.")

        else:

            saved_files = []

            try:

                # STEP 1: SAVE UPLOADED DOCUMENTS

                for uploaded_file in uploaded_files:

                    file_path = (
                        DOCUMENT_DIR /
                        Path(uploaded_file.name).name
                    )

                    with open(file_path, "wb") as file:
                        file.write(uploaded_file.getvalue())

                    saved_files.append(uploaded_file.name)

                st.success(
                    f"{len(saved_files)} document(s) uploaded successfully!"
                )

                # STEP 2: RUN INGESTION PIPELINE

                with st.spinner(
                    "Loading documents, chunking, enriching metadata, "
                    "generating embeddings and storing in ChromaDB..."
                ):

                    run_ingestion()

                st.success(
                    "Documents successfully processed and stored in ChromaDB!"
                )

                st.session_state["documents_processed"] = True

            except Exception as error:

                st.error(f"Document ingestion failed: {error}")

                st.exception(error)

    # ======================================
    # SHOW SAVED DOCUMENTS
    # ======================================

    st.divider()

    st.subheader("📚 Saved Documents")

    saved_documents = [
        path for path in DOCUMENT_DIR.iterdir()
        if path.is_file()
    ]

    if saved_documents:

        for document in saved_documents:

            st.write(f"📄 {document.name}")

    else:

        st.caption("No documents uploaded yet.")


# ==========================================
# 7. RETRIEVAL STRATEGY
# ==========================================

st.subheader("⚙️ Retrieval Configuration")

retrieval_options = {
    "1. Semantic Search": "semantic",
    "2. Semantic + Reranking": "semantic_rerank",
    "3. HyDE Search": "hyde",
    "4. HyDE + Reranking": "hyde_rerank"
}

selected_option = st.radio(
    "Select Retrieval Strategy",
    options=list(retrieval_options.keys()),
    horizontal=True
)

search_mode = retrieval_options[selected_option]

st.info(f"Selected retrieval mode: {search_mode}")


# ==========================================
# 8. QUESTION INPUT
# ==========================================

st.divider()

st.subheader("💬 Ask Your Documents")

with st.form("question_form"):

    query = st.text_area(
        "Enter your question",
        placeholder=(
            "Example: How long can a customer wait "
            "before requesting their money back?"
        ),
        height=100
    )

    col1, col2 = st.columns(2)

    with col1:

        k = st.number_input(
            "Initial retrieval candidates",
            min_value=1,
            max_value=50,
            value=10
        )

    with col2:

        top_n = st.number_input(
            "Final results",
            min_value=1,
            max_value=20,
            value=3
        )

    submit = st.form_submit_button(
        "🔍 Search Documents",
        use_container_width=True
    )


# ==========================================
# 9. RETRIEVAL EXECUTION
# ==========================================

if submit:

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner(
                f"Running {search_mode} retrieval..."
            ):

                output = retrieve_documents(
                    query=query,
                    search_mode=search_mode,
                    k=int(k),
                    top_n=int(top_n)
                )

            # ==================================
            # DISPLAY RETRIEVAL INFORMATION
            # ==================================

            st.success("Retrieval completed successfully!")

            st.markdown("### 🔎 Retrieval Information")

            st.write("**User Question:**", output["query"])

            st.write("**Retrieval Strategy:**", output["search_mode"])

            # ==================================
            # DISPLAY HYPOTHETICAL DOCUMENT
            # ==================================

            hypothetical_document = output.get(
                "hypothetical_document"
            )

            if hypothetical_document:

                with st.expander(
                    "🧠 View Hypothetical Document"
                ):

                    st.write(hypothetical_document)

            # ==================================
            # DISPLAY RETRIEVED CHUNKS
            # ==================================

            results = output["results"]

            st.divider()

            st.subheader("📄 Retrieved Document Chunks")

            if not results:

                st.warning("No relevant documents found.")

            else:

                st.caption(
                    f"Showing {len(results)} retrieved result(s)"
                )

                for rank, result in enumerate(
                    results,
                    start=1
                ):

                    document = result[0]
                    distance = result[1]

                    source = document.metadata.get(
                        "source",
                        document.metadata.get(
                            "document_id",
                            "Unknown document"
                        )
                    )

                    with st.expander(
                        f"Result {rank} | {source}",
                        expanded=(rank == 1)
                    ):

                        st.markdown("#### Content")

                        st.write(document.page_content)

                        st.markdown("#### Metadata")

                        st.json(document.metadata)

                        col1, col2 = st.columns(2)

                        with col1:

                            st.metric(
                                "Chroma Distance",
                                f"{float(distance):.4f}"
                            )

                        if len(result) == 3:

                            rerank_score = result[2]

                            with col2:

                                st.metric(
                                    "Cross-Encoder Score",
                                    f"{float(rerank_score):.4f}"
                                )

        except Exception as error:

            st.error(
                f"Something went wrong: {error}"
            )

            st.exception(error)


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Advanced RAG Assistant | Semantic Search | HyDE | "
    "Metadata Filtering | Cross-Encoder Reranking"
)
