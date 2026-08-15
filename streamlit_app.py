import streamlit as st
import tempfile
import os

from app import (
    extract_text_hybrid,
    chunk_text,
    generate_embeddings,
    build_faiss_index,
    retrieve_top_chunks,
    generate_answer,
)
from sentence_transformers import SentenceTransformer

st.title("📄 PDF RAG Q&A")
st.write("Upload a PDF and ask questions about its content. The app will extract text, create embeddings, and retrieve relevant chunks to answer your queries.")

# Model ek hi baar load ho, baar baar nahi (Streamlit ka caching feature)
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    # Uploaded file ko temporarily disk pe save karo (hamare functions path expect karte hain)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    with st.spinner("Loading..."):
        pages = extract_text_hybrid(pdf_path)

    full_text = " ".join([p["text"] for p in pages])
    chunks = chunk_text(full_text, chunk_size=150, overlap=30)

    with st.spinner("Embeddings are being generated..."):
        embeddings = generate_embeddings(chunks, model)
        index = build_faiss_index(embeddings)

    st.success(f"PDF processed! {len(chunks)} chunks created.")

    query = st.text_input("Ask your question about the PDF:")

    if query:
        with st.spinner("Searching for your answer..."):
            k = min(10, max(3, len(chunks) // 4))
            results = retrieve_top_chunks(query, model, index, chunks, k=k)
            answer = generate_answer(query, results)

        st.subheader("Answer:")
        st.write(answer)

        with st.expander("View Retrieved Chunks (debug/reference)"):
            for r in results:
                st.write(f"**Rank {r['rank']}** (distance: {r['distance']:.4f})")
                st.write(r['text'][:300])

    os.unlink(pdf_path)  # temporary file cleanup