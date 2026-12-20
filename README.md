# Intelligent PDF RAG Assistant

An intelligent PDF-based Question Answering System built using **Retrieval-Augmented Generation (RAG)**. It allows users to ask questions about PDF documents and receive context-aware answers using LangChain, Hugging Face embeddings, ChromaDB, and Groq.

## 🚀 Features

- **PDF Loading:** Extracts text from PDF documents using PyPDFLoader.
- **Text Splitting:** Splits documents using RecursiveCharacterTextSplitter.
- **Text Embeddings:** Converts text into vectors using the `thenlper/gte-small` embedding model.
- **Vector Database:** Stores embeddings in ChromaDB.
- **MMR Retrieval:** Retrieves relevant and diverse document chunks.
- **LLM Integration:** Uses Groq API with a compatible language model to generate answers.
- **Context-Aware Responses:** Generates answers based only on retrieved document context.

## 🛠️ Technologies Used

- Python
- LangChain
- Hugging Face
- GTE-Small Embeddings
- ChromaDB
- Groq API
- PyPDFLoader
- python-dotenv

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Intelligent-PDF-RAG-Assistant.git
cd Intelligent-PDF-RAG-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual `.env` file or API key to GitHub.

### 5. Add Your PDF

Place your PDF inside the `document loaders` folder and update its path in `ingest.py` if necessary.

### 6. Run Document Ingestion

```bash
python ingest.py
```

This extracts PDF text, creates chunks, generates embeddings, and stores them in ChromaDB.

### 7. Run the RAG Application

```bash
python rag_app.py
```

Ask questions about your PDF document. Type `0` to exit.

## 🔄 How It Works

1. Load the PDF document.
2. Split the extracted text into overlapping chunks.
3. Generate embeddings using Hugging Face.
4. Store vectors in ChromaDB.
5. Convert the user's question into an embedding.
6. Retrieve relevant chunks using MMR.
7. Pass the retrieved context and question to the Groq-powered LLM.
8. Generate a context-aware answer.

## 🏗️ RAG Architecture

```text
PDF Document
     |
     v
Document Loader
     |
     v
Text Splitter
     |
     v
Hugging Face Embeddings
     |
     v
ChromaDB Vector Store
     |
     v
User Question
     |
     v
MMR Retriever
     |
     v
Retrieved Context + Question
     |
     v
Groq LLM
     |
     v
Generated Answer
```

## 🔐 Security

- Store API keys in environment variables.
- Never upload `.env` to GitHub.
- Exclude virtual environments and generated vector database files using `.gitignore`.

## 🎯 Future Improvements

- Support multiple PDF documents.
- Build a Streamlit-based user interface.
- Add chat history.
- Include source document references.
- Improve retrieval techniques.

## 👨‍💻 Author

Developed as a hands-on project to explore Retrieval-Augmented Generation, Large Language Models, semantic search, and vector databases.