# AI PDF Study Assistant

An AI-powered PDF question-answering application built with Streamlit, Python, FAISS, Sentence Transformers, and Google Gemini.

## Features

- Upload PDF documents up to 20 MB.
- Extract text from PDF pages.
- Search document content using semantic similarity.
- Ask questions and receive AI-generated answers.
- View relevant source text with page references.
- Chat history within the session.
- Dark-themed user interface.

## Technologies Used

- Python
- Streamlit
- Google Gemini API
- Sentence Transformers
- FAISS
- NumPy
- PyPDF

## Installation

1. Clone the repository:

   `git clone https://github.com/Akash7072/AI-PDF-STUDY-ASSISTANT.git`

2. Open the project folder:

   `cd AI-PDF-STUDY-ASSISTANT`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Create `.streamlit/secrets.toml` and add your Gemini API key:

   `GEMINI_API_KEY = "YOUR_API_KEY"`

5. Run the application:

   `streamlit run app.py`

## How It Works

The application extracts text from uploaded PDFs, divides it into smaller chunks, converts the chunks into embeddings, and uses FAISS to retrieve relevant content. Google Gemini generates answers using the retrieved PDF context.

## Author

Akash B

GitHub: https://github.com/Akash7072