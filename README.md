# PDF RAG Q&A Pipeline

A Retrieval-Augmented Generation (RAG) system that lets you upload any PDF 
(including scanned/handwritten documents) and ask questions about its content 
in natural language.

## Features
- Hybrid PDF text extraction (native text extraction + OCR fallback for scanned/image pages)
- Semantic chunking with configurable overlap
- Vector embeddings using sentence-transformers
- FAISS-based similarity search with adaptive retrieval (scales with document size)
- Natural language answer generation using Google Gemini API
- Interactive Streamlit web interface for PDF upload and Q&A

## Live demo
https://pdf-rag-pipeline-manasvi.streamlit.app/

## Preview
![App Screenshot](screenshots/app-demo-pg1.png)
![App Screenshot](screenshots/app-demo-pg2.png)

## Tech Stack
Python · pdfplumber · Tesseract OCR · sentence-transformers · FAISS · Gemini API · Streamlit

## How it Works
1. Extract text from the PDF (falls back to OCR for scanned/image-based pages)
2. Split text into overlapping chunks
3. Generate vector embeddings for each chunk
4. Store embeddings in a FAISS index for fast similarity search
5. Retrieve the most relevant chunks for a user's question (count adapts to document size)
6. Generate a natural language answer using an LLM, grounded only in the retrieved context

## Setup
1. Clone this repo
2. Install dependencies:
pip install -r requirements.txt
3. Install Tesseract OCR ([Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)) and Poppler ([Windows binaries](https://github.com/oschwartz10612/poppler-windows/releases))
4. Create a `.env` file in the project root:
TESSERACT_PATH=path_to_tesseract.exe
POPPLER_PATH=path_to_poppler_bin_folder
GEMINI_API_KEY=your_gemini_api_key
5. Run the app:
streamlit run streamlit_app.py


## Known Limitations
- Optimized for small-to-medium documents (tested up to ~20 pages); very large documents 
  (1000+ pages) would need hierarchical retrieval or a more scalable vector index 
  (e.g., FAISS IVF/HNSW) for reliable results
- OCR accuracy on handwritten text is limited by Tesseract's capabilities

## Author
Built by Manasvi Mishra
