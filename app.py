
import time
import hashlib
from io import BytesIO

import streamlit as st
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI PDF Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

MAX_FILE_SIZE_MB = 20
MAX_PAGES = 200
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
SIMILARITY_THRESHOLD = 0.30
GEMINI_MODEL = "gemini-3.5-flash-lite"


# =====================================================
# 2. CUSTOM DESIGN AND COLOURS
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #0B1120 0%,
        #111827 55%,
        #172554 100%
    );
    color: #F8FAFC;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

/* Main headings */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Paragraphs */
p, label {
    color: #CBD5E1;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #4F46E5,
        #6366F1
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #4338CA;
    color: white;
    border: 1px solid #818CF8;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #1E293B;
    border: 1px dashed #64748B;
    border-radius: 12px;
    padding: 10px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: rgba(30, 41, 59, 0.85);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border: 1px solid #6366F1;
    border-radius: 12px;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #172033;
    border: 1px solid #334155;
    border-radius: 12px;
}

/* Slider */
[data-testid="stSlider"] {
    padding-top: 10px;
}

/* Info and success boxes */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD EMBEDDING MODEL
# =====================================================

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


# =====================================================
# 4. GENERATE AND CACHE EMBEDDINGS
# =====================================================

@st.cache_data
def generate_embeddings(chunk_texts):

    model = load_model()

    embeddings = model.encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(
        embeddings,
        dtype="float32"
    )


# =====================================================
# 5. LOAD GEMINI CLIENT
# =====================================================

@st.cache_resource
def load_gemini_client():

    return genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )


# =====================================================
# 6. EXTRACT PDF TEXT
# =====================================================

@st.cache_data
def extract_pdf_text(pdf_bytes):

    pdf_reader = PdfReader(
        BytesIO(pdf_bytes),
        strict=False
    )

    if pdf_reader.is_encrypted:
        raise ValueError(
            "This PDF is password-protected."
        )

    total_pages = len(pdf_reader.pages)

    if total_pages > MAX_PAGES:
        raise ValueError(
            f"PDF contains {total_pages} pages. "
            f"Maximum allowed is {MAX_PAGES} pages."
        )

    pages_text = []

    for page_number, page in enumerate(
        pdf_reader.pages,
        start=1
    ):

        page_text = page.extract_text(
            extraction_mode="layout"
        ) or ""

        pages_text.append({
            "page": page_number,
            "text": page_text
        })

    return pages_text


# =====================================================
# 7. PARAGRAPH-BASED TEXT CHUNKING
# =====================================================

def split_text(
    pages_text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    chunks = []

    for page in pages_text:

        text = page["text"]
        page_number = page["page"]

        paragraphs = [
            paragraph.strip()
            for paragraph in text.splitlines()
            if paragraph.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:

            # Handle very long paragraphs separately
            if len(paragraph) > chunk_size:

                if current_chunk.strip():

                    chunks.append({
                        "page": page_number,
                        "text": current_chunk.strip()
                    })

                current_chunk = ""

                start = 0

                while start < len(paragraph):

                    end = start + chunk_size

                    chunk_text = paragraph[start:end]

                    if chunk_text.strip():

                        chunks.append({
                            "page": page_number,
                            "text": chunk_text.strip()
                        })

                    if end >= len(paragraph):
                        break

                    start = end - overlap

                continue

            candidate = (
                current_chunk + "\n" + paragraph
            ).strip()

            if len(candidate) <= chunk_size:

                current_chunk = candidate

            else:

                if current_chunk.strip():

                    chunks.append({
                        "page": page_number,
                        "text": current_chunk.strip()
                    })

                previous_text = current_chunk[-overlap:]

                if (
                    previous_text
                    and len(previous_text) + len(paragraph) + 1
                    <= chunk_size
                ):

                    current_chunk = (
                        previous_text + "\n" + paragraph
                    )

                else:

                    current_chunk = paragraph

        # Save remaining text
        if current_chunk.strip():

            chunks.append({
                "page": page_number,
                "text": current_chunk.strip()
            })

    return chunks


# =====================================================
# 8. CREATE FAISS INDEX
# =====================================================

@st.cache_resource
def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# =====================================================
# 9. INITIALIZE CHAT HISTORY
# =====================================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = []

if "current_pdf_hash" not in st.session_state:

    st.session_state.current_pdf_hash = None


# =====================================================
# 10. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📚 PDF Study Assistant")

    st.caption(
        "Your personal AI-powered learning companion."
    )

    st.divider()

    st.subheader("Upload Study Material")

    uploaded_file = st.file_uploader(
        "Choose your PDF document",
        type=["pdf"],
        max_upload_size=MAX_FILE_SIZE_MB
    )

    TOP_K = st.slider(
        "Number of relevant chunks",
        min_value=1,
        max_value=5,
        value=3,
        help="Choose how many PDF sections to retrieve."
    )

    st.divider()

    st.subheader("Document Limits")

    st.caption("Maximum file size: 20 MB")
    st.caption("Maximum pages: 200")

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.chat_history = []

        st.rerun()

    st.caption(
        "Powered by Streamlit, FAISS and Gemini AI."
    )


# =====================================================
# 11. MAIN APPLICATION HEADER
# =====================================================

st.title("📚 AI PDF Study Assistant")

st.markdown(
    """
    <p style="
        color:#94A3B8;
        font-size:17px;
        margin-top:-10px;
    ">
        Upload your study material, ask questions
        and learn smarter with AI.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 12. PDF PROCESSING
# =====================================================

if uploaded_file:

    try:

        # Check file size
        file_size_mb = (
            uploaded_file.size / (1024 * 1024)
        )

        if file_size_mb > MAX_FILE_SIZE_MB:

            st.error(
                "PDF is too large. Maximum allowed size is 20 MB."
            )

            st.stop()

        # Detect whether the uploaded PDF changed
        pdf_bytes = uploaded_file.getvalue()

        pdf_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        if (
            st.session_state.current_pdf_hash
            != pdf_hash
        ):

            st.session_state.chat_history = []

            st.session_state.current_pdf_hash = pdf_hash

        # Extract PDF text
        with st.spinner("📄 Extracting PDF text..."):

            pages_text = extract_pdf_text(pdf_bytes)

        # Detect scanned PDFs
        if not any(
            page["text"].strip()
            for page in pages_text
        ):

            st.warning(
                "This PDF appears to be scanned or image-based. "
                "OCR support is required to read it."
            )

            st.info(
                "Please upload a text-based PDF for now."
            )

            st.stop()

        # Split text into chunks
        chunks = split_text(pages_text)

        if not chunks:

            st.error(
                "No usable text chunks could be created."
            )

            st.stop()

        # Document information
        st.success(
            f"Successfully processed: {uploaded_file.name}"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Pages",
                len(pages_text)
            )

        with col2:

            st.metric(
                "Text Chunks",
                len(chunks)
            )

        with col3:

            st.metric(
                "File Size",
                f"{file_size_mb:.2f} MB"
            )

        st.divider()

        # Generate embeddings
        chunk_texts = [
            chunk["text"]
            for chunk in chunks
        ]

        with st.spinner(
            "🧠 Generating text embeddings..."
        ):

            embeddings = generate_embeddings(
                chunk_texts
            )

        # Create FAISS index
        with st.spinner(
            "🔍 Building semantic search index..."
        ):

            index = create_faiss_index(
                embeddings
            )

        st.caption(
            f"Semantic search ready: {index.ntotal} vectors indexed."
        )

        st.divider()


        # =================================================
        # 13. CHAT INTERFACE
        # =================================================

        st.header("💬 Ask Your PDF")

        st.caption(
            "Ask questions about your uploaded document."
        )

        # Display welcome message
        if not st.session_state.chat_history:

            st.info(
                "👋 Welcome! Ask a question about your PDF "
                "to get started."
            )

        # Display previous messages
        for message in st.session_state.chat_history:

            with st.chat_message(
                message["role"]
            ):

                st.markdown(
                    message["content"]
                )

        # Chat input
        question = st.chat_input(
            "Ask something about your PDF..."
        )

        if question:

            # Display user question
            with st.chat_message("user"):

                st.markdown(question)

            # Convert question into embedding
            model = load_model()

            query_embedding = model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            query_embedding = np.asarray(
                query_embedding,
                dtype="float32"
            )

            # Retrieve relevant chunks
            scores, indices = index.search(
                query_embedding,
                min(TOP_K, len(chunks))
            )

            # Apply similarity threshold
            relevant_chunks = []

            for score, idx in zip(
                scores[0],
                indices[0]
            ):

                if (
                    idx != -1
                    and score >= SIMILARITY_THRESHOLD
                ):

                    relevant_chunks.append({
                        "page": chunks[idx]["page"],
                        "text": chunks[idx]["text"],
                        "score": float(score)
                    })

            # Handle unrelated questions
            if not relevant_chunks:

                fallback_answer = (
                    "I couldn't find relevant information "
                    "in this PDF. Please try a question "
                    "related to your document."
                )

                with st.chat_message("assistant"):

                    st.warning(fallback_answer)

                st.session_state.chat_history.extend([
                    {
                        "role": "user",
                        "content": question
                    },
                    {
                        "role": "assistant",
                        "content": fallback_answer
                    }
                ])

            else:

                # Build PDF context
                context = "\n\n".join(
                    f"[PDF Page {chunk['page']}]\n"
                    f"{chunk['text']}"
                    for chunk in relevant_chunks
                )

                # Previous conversation
                chat_context = ""

                for message in st.session_state.chat_history[-10:]:

                    chat_context += (
                        f"{message['role']}: "
                        f"{message['content']}\n"
                    )

                # Gemini prompt
                prompt = f"""
You are an AI PDF Study Assistant.

Your task is to answer the user's question
using ONLY the supplied PDF context.

Instructions:

1. Give clear, accurate and simple answers.
2. Use the previous conversation to understand follow-up questions.
3. Do not invent facts or information.
4. If the answer is not present in the PDF context,
   clearly state that it could not be found.
5. Mention the relevant PDF page numbers.
6. Use bullet points when they improve readability.
7. Explain technical concepts in beginner-friendly language.

PDF CONTEXT:

{context}

PREVIOUS CONVERSATION:

{chat_context}

CURRENT USER QUESTION:

{question}

Provide a helpful and understandable answer.
"""

                # Generate Gemini answer
                try:

                    client = load_gemini_client()

                    answer = None

                    for attempt in range(3):

                        try:

                            with st.spinner(
                                "✨ Gemini is preparing your answer..."
                            ):

                                response = (
                                    client.models.generate_content(
                                        model=GEMINI_MODEL,
                                        contents=prompt
                                    )
                                )

                            answer = response.text

                            if not answer:

                                raise ValueError(
                                    "Gemini returned an empty response."
                                )

                            break

                        except Exception as error:

                            if (
                                "503" in str(error)
                                and attempt < 2
                            ):

                                time.sleep(
                                    2 ** attempt
                                )

                            else:

                                raise error

                    # Display answer
                    with st.chat_message("assistant"):

                        st.markdown(answer)

                    # Save conversation
                    st.session_state.chat_history.extend([
                        {
                            "role": "user",
                            "content": question
                        },
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    ])

                    # Keep recent conversation manageable
                    st.session_state.chat_history = (
                        st.session_state.chat_history[-20:]
                    )

                except Exception as error:

                    st.error(
                        f"Unable to generate an answer: {error}"
                    )

                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question
                    })


                # =============================================
                # 14. SOURCE REFERENCES
                # =============================================

                st.subheader(
                    "📖 Relevant PDF Sources"
                )

                for rank, chunk in enumerate(
                    relevant_chunks,
                    start=1
                ):

                    with st.expander(
                        f"Result {rank} | "
                        f"Page {chunk['page']} | "
                        f"Similarity: {chunk['score']:.3f}"
                    ):

                        st.write(
                            chunk["text"]
                        )

    except Exception as error:

        st.error(
            f"Something went wrong: {error}"
        )


else:

    st.info(
        "👋 Upload a PDF from the sidebar to start studying."
    )

    st.markdown("""
    ### What can you do with this application?

    - Ask questions about your PDF.
    - Get AI-generated explanations.
    - Find relevant information using semantic search.
    - View the original PDF page references.
    - Continue your conversation with follow-up questions.
    """)
