import os
import sys
import json
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
load_dotenv()
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
gemini_model = genai.GenerativeModel("gemini-flash-latest")

# ---------- CONFIG ----------
TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
POPPLER_PATH = os.getenv("POPPLER_PATH", r"C:\Users\manasvi\Downloads\Release-26.02.0-0\poppler-26.02.0\Library\bin")

if TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ---------- STEP 1: PDF TEXT EXTRACTION ----------
def extract_text_hybrid(pdf_path, min_length=50):
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and len(text.strip()) >= min_length:
                all_text.append({"page": page_num, "text": text, "method": "text"})
            else:
                images = convert_from_path(
                    pdf_path, first_page=page_num, last_page=page_num,
                    poppler_path=POPPLER_PATH if POPPLER_PATH else None
                )
                ocr_text = pytesseract.image_to_string(images[0])
                all_text.append({"page": page_num, "text": ocr_text, "method": "ocr"})
    return all_text


def save_extracted_text(pages, output_path="extracted_text.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, indent=2)
    print(f"Saved to {output_path}")


# ---------- STEP 2: CHUNKING ----------
def chunk_text(text, chunk_size=150, overlap=30):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        start = end - overlap
    return chunks


# ---------- STEP 3: EMBEDDINGS ----------
def generate_embeddings(chunks, model):
    return model.encode(chunks)


# ---------- STEP 4: VECTOR STORE + RETRIEVAL ----------
def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def retrieve_top_chunks(query, model, index, chunks, k=2):
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "rank": i + 1,
            "distance": float(distances[0][i]),
            "text": chunks[idx]
        })
    return results

def generate_answer(query, retrieved_chunks):
    context = "\n\n".join([chunk["text"] for chunk in retrieved_chunks])

    prompt = f"""Read the following document excerpts and answer the question.
Answer ONLY based on the given context. If the answer is not in the context, say "This information was not found in the document."
Always respond in English.

 

Context:
{context}

Sawaal: {query}

Jawab:"""

    response = gemini_model.generate_content(prompt)
    return response.text


# ---------- MAIN PIPELINE ----------
def main():
    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "scanned.pdf"
    query = sys.argv[2] if len(sys.argv) > 2 else "What abuse did the husband commit?"

    # Step 1
    print("Extracting text from PDF...")
    pages = extract_text_hybrid(pdf_file)
    for p in pages:
        print(f"--- Page {p['page']} ({p['method']}) ---")
        print(p['text'][:200])
    save_extracted_text(pages)

    # Step 2
    full_text = " ".join([p["text"] for p in pages])
    chunks = chunk_text(full_text, chunk_size=150, overlap=30)
    print(f"\nTotal chunks created: {len(chunks)}")

    # Step 3
    print("\nLoading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = generate_embeddings(chunks, model)
    print(f"Embedding shape: {embeddings.shape}")

    # Step 4
    index = build_faiss_index(embeddings)
    print(f"Total vectors in index: {index.ntotal}")

    print(f"\nQuery: {query}")
    results = retrieve_top_chunks(query, model, index, chunks, k=2)
    print("\n--- Top matching chunks ---")
    for r in results:
        print(f"\nRank {r['rank']} (distance: {r['distance']:.4f})")
        print(r['text'][:300])
        results = retrieve_top_chunks(query, model, index, chunks, k=2)
        results = retrieve_top_chunks(query, model, index, chunks, k=2)
    print("\n--- Top matching chunks ---")
    for r in results:
        print(f"\nRank {r['rank']} (distance: {r['distance']:.4f})")
        print(r['text'][:300])

    print("\n--- Generating answer using retrieved context ---")
    answer = generate_answer(query, results)
    print(f"\nFinal Answer: {answer}")

if __name__ == "__main__":
    main()
