# Physics Assistant – Class 11 & 12 

This is a Streamlit-based interactive Physics Assistant that:

Lets you upload a Class 11 or 12 NCERT Physics chapter (PDF)

Processes the content into semantic chunks using sentence-transformers

Stores the chunks in ChromaDB for retrieval

Uses Google Gemini (gemini-1.5-flash) to answer your questions based only on the uploaded content

Politely declines to answer when the question is unrelated.

## Features

    PDF Upload – Upload any Physics chapter in PDF format

    Chunking & Embedding – Splits the text into overlapping chunks and creates semantic embeddings

    ChromaDB Search – Retrieves the most relevant chunks for a query

    Dynamic & Polite Refusal – If no relevant context is found, the model gives a polite.

    Streamlit UI – Simple and interactive interface for students and teachers

## Installation:
1. Clone the repository

2. Create a virtual environment and activate it.
    python3 -m venv venv
    source venv/bin/activate

3. Install dependencies
    pip install -r requirements.txt

4. Create a .env file
    GEMINI_API_KEY=your_api_key_here (Get your API key from Google AI Studio.)

## Requirements File (requirements.txt)

    streamlit
    python-dotenv
    chromadb
    sentence-transformers
    google-generativeai
    PyPDF2

## Running the Application

    streamlit run app.py

## Usage

    Upload a Class 11 or 12 NCERT Physics chapter PDF.

    The application processes and stores it in ChromaDB.

    Enter your question in the text box.

    If your question is relevant to the chapter, you will receive a clear, student-friendly answer.

    If your question is unrelated, the model will politely declines.

## Technology Stack

    Python – Core programming language

    Streamlit – Web application framework

    Google Gemini API – Language model for answering questions

    ChromaDB – Vector database for storing and retrieving embeddings

    SentenceTransformers – Embedding model (all-MiniLM-L6-v2)

    PyPDF2 – PDF text extraction

