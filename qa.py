import os
import textwrap
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import PyPDF2

# Load env and configure Gemini
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# PDF reader
def load_pdf_text(pdf_path):
    reader = PyPDF2.PdfReader(open(pdf_path, "rb"))
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

# Chunking
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# Indexing
def build_chroma_index(chunks):
    client = chromadb.Client()
    collection = client.get_or_create_collection("ncert_physics")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks).tolist()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids, embeddings=embeddings)
    return collection, model

# QA
def answer_question(query, collection, embed_model, role=None):
    query_embedding = embed_model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents"]
    )

    documents = results["documents"][0]
    ids = results["ids"][0]

    print("\nRetrieved Chunks (used as context):\n")
    for i, (doc_id, doc) in enumerate(zip(ids, documents)):
        print("="*100)
        print(f"{doc_id}:\n{textwrap.fill(doc, width=100)}\n")


    # Build prompt
    context = "\n\n".join(documents)
    prompt = f"""{role}

Use the following context to answer the question.

Context:
{context}

Question: {query}

Answer:"""

    gemini_model = genai.GenerativeModel("gemini-1.5-flash")
    response = gemini_model.generate_content(prompt)
    return response.text.strip()

# Main logic
if __name__ == "__main__":
    pdf_path = input("Enter path to NCERT physics chapter PDF: ").strip()
    if not os.path.exists(pdf_path):
        print("PDF not found.")
        exit()

    raw_text = load_pdf_text(pdf_path)
    chunks = chunk_text(raw_text)
    print(f"Total chunks: {len(chunks)}")

    collection, embed_model = build_chroma_index(chunks)

    role = (
        "You are a knowledgeable and friendly Physics tutor for Class 11 and 12 students. "
        "Answer questions based only on the content of the uploaded NCERT Physics chapter. "
        "Explain concepts in a clear, concise, and student-friendly manner using simple examples when helpful."
        "If the context does not provide enough information, respond politely without referencing any source, document, or material."
    )

    while True:
        query = input("\nAsk a question: ")
        if query.lower() == "exit":
            break
        answer = answer_question(query, collection, embed_model, role)
        print("\nAnswer:\n")
        print(textwrap.fill(answer, width=100))
