
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Intelligent PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #0e1117;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #e6edf3;
    margin-bottom: 5px;
}

.subtitle {
    color: #9ca3af;
    font-size: 15px;
    margin-bottom: 25px;
}

.info-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}

.info-title {
    color: #9ca3af;
    font-size: 13px;
}

.info-value {
    color: #e6edf3;
    font-size: 18px;
    font-weight: 600;
}

.source-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 10px;
    color: #c9d1d9;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_rag_system():

    embedding_model = HuggingFaceEmbeddings(
        model_name="thenlper/gte-small",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 8}
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2
    )

    return vectorstore, llm


# ---------------- CHECK API KEY ----------------

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY not found. Please add it to your .env file.")
    st.stop()

if not os.path.exists("chroma_db"):
    st.error("Chroma database not found. Please run ingest.py first.")
    st.stop()

try:
    vectorstore, llm = load_rag_system()
except Exception as e:
    st.error(f"Could not initialize the RAG system: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 📚 PDF RAG Assistant")
    st.caption("Your personal document intelligence system")

    st.divider()

    st.markdown("### ⚙️ Settings")

    k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    st.markdown("### 🧠 AI Configuration")

    st.markdown("""
    <div class="info-card">
        <div class="info-title">Language Model</div>
        <div class="info-value">Groq LLM</div>
    </div>

    <div class="info-card">
        <div class="info-title">Embedding Model</div>
        <div class="info-value">GTE Small</div>
    </div>

    <div class="info-card">
        <div class="info-title">Vector Database</div>
        <div class="info-value">ChromaDB</div>
    </div>

    <div class="info-card">
        <div class="info-title">Retrieval Method</div>
        <div class="info-value">MMR Search</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Built with LangChain, Groq and Streamlit")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">Intelligent PDF RAG Assistant 📖</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions about your PDF and get intelligent, context-aware answers.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- CHAT HISTORY ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📄 View Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['name']} — Page {source['page']}**"
                    )
                    st.caption(source["content"])


# ---------------- CHAT INPUT ----------------

query = st.chat_input("Ask anything about your PDF...")

if query:

    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching your document and generating an answer..."):

            try:
                # MMR Retriever
                retriever = vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": k,
                        "fetch_k": 10,
                        "lambda_mult": 0.5
                    }
                )

                # Retrieve relevant documents
                docs = retriever.invoke(query)

                if not docs:
                    answer = "I could not find the answer in the document."
                    sources = []

                else:
                    # Prepare context
                    context = "\n\n".join(
                        doc.page_content for doc in docs
                    )

                    # Prompt template
                    prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """You are an intelligent PDF assistant.
                            Answer ONLY using the provided context.
                            If the answer is not available in the context,
                            say: I could not find the answer in the document.
                            Give clear and easy-to-understand answers."""
                        ),
                        (
                            "human",
                            """Context:
                            {context}

                            Question:
                            {question}"""
                        )
                    ])

                    final_prompt = prompt.invoke({
                        "context": context,
                        "question": query
                    })

                    # Generate response
                    response = llm.invoke(final_prompt)
                    answer = response.content

                    # Extract source information
                    sources = []

                    for doc in docs:
                        metadata = doc.metadata

                        source_name = os.path.basename(
                            metadata.get("source", "PDF Document")
                        )

                        page = metadata.get("page", 0) + 1

                        sources.append({
                            "name": source_name,
                            "page": page,
                            "content": doc.page_content[:500]
                        })

                # Display answer
                st.markdown(answer)

                # Display sources
                if sources:
                    with st.expander("📄 View Sources"):
                        for source in sources:
                            st.markdown(
                                f"**{source['name']} — Page {source['page']}**"
                            )
                            st.caption(source["content"])

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
