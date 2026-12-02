
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model only once
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# Split text into chunks
def split_text(text, chunk_size=500, overlap=50):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# Application title
st.title("AI PDF Study Assistant")

st.write("Upload your PDF and search its content using AI.")

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your study material",
    type=["pdf"]
)

if uploaded_file:

    try:

        # Read PDF
        pdf_reader = PdfReader(uploaded_file)

        extracted_text = ""

        for page in pdf_reader.pages:

            extracted_text += (page.extract_text() or "") + "\n"

        if not extracted_text.strip():
            st.warning("No readable text found in this PDF.")
            st.stop()

        st.success("PDF uploaded successfully!")

        # Split text
        chunks = split_text(extracted_text)

        st.write("Total chunks:", len(chunks))

        # Load embedding model
        with st.spinner("Loading embedding model..."):
            model = load_model()

        # Generate embeddings
        with st.spinner("Generating embeddings..."):

            embeddings = model.encode(
                chunks,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            embeddings = np.asarray(
                embeddings,
                dtype="float32"
            )

        st.success("Text embeddings generated!")

        # Create FAISS index
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)

        st.success("Vectors stored in FAISS!")

        st.write("Total vectors:", index.ntotal)

        # Search section
        st.subheader("Search your PDF")

        question = st.text_input(
            "Ask something about your PDF"
        )

        if question:

            # Convert question into embedding
            query_embedding = model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            query_embedding = np.asarray(
                query_embedding,
                dtype="float32"
            )

            # Find similar chunks
            scores, indices = index.search(
                query_embedding,
                min(3, len(chunks))
            )

            st.subheader("Relevant PDF Content")

            for rank, (score, idx) in enumerate(
                zip(scores[0], indices[0])
            ):

                if idx == -1:
                    continue

                st.write(
                    f"Result {rank + 1} | Similarity: {score:.3f}"
                )

                st.info(chunks[idx])

    except Exception as error:

        st.error(f"Error: {error}")
