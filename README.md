# 📚 Intelligent PDF RAG Assistant

An intelligent PDF-based Question Answering System built using **Retrieval-Augmented Generation (RAG)**. This application allows users to ask questions from PDF documents and receive context-aware answers using LangChain, Hugging Face embeddings, ChromaDB, and Groq LLM.

## 🚀 Features

- **PDF Document Loading:** Extracts text from PDF documents using PyPDFLoader.
- **Text Chunking:** Splits documents into smaller overlapping chunks using RecursiveCharacterTextSplitter.
- **Hugging Face Embeddings:** Uses the `thenlper/gte-small` model to generate text embeddings.
- **Vector Database:** Stores document embeddings in ChromaDB.
- **MMR Retrieval:** Uses Maximum Marginal Relevance to retrieve relevant and diverse document chunks.
- **Groq LLM Integration:** Generates natural-language answers using Groq.
- **Streamlit Interface:** Provides an interactive chatbot interface.
- **Context-Aware Answers:** Generates responses based on retrieved PDF content.

## 📸 Application Screenshots

### 1. PDF Document

The PDF document acts as the knowledge source for the RAG application.

![PDF Content](Screenshots/pdf-content.png)

### 2. Intelligent PDF RAG Assistant

An interactive Streamlit interface where users can ask questions and receive answers based on the uploaded document content.

![RAG Assistant](Screenshots/rag-assistant.png)

### Example Query

**Question:** Explain the Tanh activation function.

The application retrieves relevant information from the PDF and generates a context-aware answer using Groq.

## 🛠️ Technologies Used

- Python
- LangChain
- Streamlit
- Groq API
- Hugging Face
- GTE-Small Embeddings
- ChromaDB
- PyPDFLoader
- RecursiveCharacterTextSplitter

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
          ChromaDB
             |
             v
       User Question
             |
             v
        MMR Retriever
             |
             v
   Retrieved Relevant Context
             |
             v
          Groq LLM
             |
             v
       Generated Answer
```

## 📂 Project Structure

```text
Intelligent-PDF-RAG-Assistant/
│
├── Chunking/
├── Retrievers/
├── VectorDB/
├── document loaders/
├── Screenshots/
│   ├── pdf-content.png
│   └── rag-assistant.png
│
├── main.py
├── create_database.py
├── UI_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Intelligent-PDF-RAG-Assistant.git

cd Intelligent-PDF-RAG-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

### 5. Add Your PDF Document

Place your PDF document inside the `document loaders` folder.

Update the PDF path in the database creation script if necessary.

### 6. Create the Vector Database

Run:

```bash
python create_database.py
```

This process loads the PDF, splits the text, generates embeddings, and stores them in ChromaDB.

### 7. Run the Application

Launch the Streamlit interface:

```bash
streamlit run UI_app.py
```

Start asking questions about your PDF document!

## 🔍 How It Works

1. The PDF document is loaded and its text is extracted.
2. The extracted text is divided into smaller overlapping chunks.
3. Hugging Face embeddings convert text chunks into numerical vectors.
4. ChromaDB stores the generated embeddings.
5. The user's question is converted into an embedding.
6. MMR retrieves relevant and diverse document chunks.
7. The retrieved context is passed to the Groq LLM.
8. Groq generates a context-aware answer.

## 🔐 Security

- API keys are stored in environment variables.
- `.env` files are excluded from GitHub.
- Virtual environments and generated database files are excluded using `.gitignore`.

## 🎯 Future Improvements

- Support for multiple PDF documents.
- PDF uploading directly through the Streamlit interface.
- Chat history and conversational memory.
- Source document references and page citations.
- Improved retrieval techniques.

## 👨‍💻 Author

Developed as a hands-on project to explore Retrieval-Augmented Generation, Large Language Models, semantic search, and vector databases.