import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import uuid

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------------------------
# CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.result-card {
    padding: 1rem;
    border-radius: 12px;
    border: 1px solid #444;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🔍 Semantic Search Engine")
st.caption("Search documents using meaning instead of keywords.")

# --------------------------------------------------
# Load Model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

model = load_model()

# --------------------------------------------------
# ChromaDB
# --------------------------------------------------

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="documents"
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    top_k = st.slider(
        "Number of Results",
        min_value=1,
        max_value=10,
        value=5
    )

    st.markdown("---")

    st.info(
        "Semantic Search compares meanings using embeddings."
    )

# --------------------------------------------------
# Database Stats
# --------------------------------------------------

st.markdown("## 📊 Database Statistics")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Documents Stored",
        collection.count()
    )

with col2:
    st.metric(
        "Embedding Model",
        "MiniLM-L6-v2"
    )

# --------------------------------------------------
# Add Documents
# --------------------------------------------------

st.markdown("---")
st.markdown("## 📥 Add Documents")

documents = st.text_area(
    "Enter Documents (one per line)",
    height=250,
    placeholder="""
Python is a programming language.
FastAPI is used to build APIs.
Machine learning learns patterns from data.
ChromaDB stores embeddings.
"""
)

if st.button("💾 Store Documents"):

    docs = [
        doc.strip()
        for doc in documents.split("\n")
        if doc.strip()
    ]

    if len(docs) == 0:
        st.warning("Please enter at least one document.")

    else:

        with st.spinner("Generating embeddings..."):

            embeddings = model.encode(
                docs
            ).tolist()

            collection.add(
                ids=[
                    str(uuid.uuid4())
                    for _ in docs
                ],
                documents=docs,
                embeddings=embeddings
            )

        st.success(
            f"{len(docs)} documents stored successfully!"
        )

        st.rerun()

# --------------------------------------------------
# Search
# --------------------------------------------------

st.markdown("---")
st.markdown("## 🔎 Search Documents")

query = st.text_input(
    "Enter Search Query",
    placeholder="How can I build an API?"
)

if st.button(
    "🚀 Search",
    use_container_width=True
):

    if collection.count() == 0:

        st.error(
            "No documents found. Add documents first."
        )

    elif not query.strip():

        st.warning(
            "Please enter a search query."
        )

    else:

        with st.spinner(
            "Searching relevant documents..."
        ):

            query_embedding = model.encode(
                query
            ).tolist()

            results = collection.query(
                query_embeddings=[
                    query_embedding
                ],
                n_results=min(
                    top_k,
                    collection.count()
                )
            )

        docs = results["documents"][0]
        distances = results["distances"][0]

        st.markdown("## 📄 Results")

        for rank, (doc, distance) in enumerate(
            zip(docs, distances),
            start=1
        ):

            similarity = max(
                0,
                (1 - distance) * 100
            )

            with st.expander(
                f"#{rank} | Similarity Score: {similarity:.2f}%"
            ):
                st.write(doc)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
