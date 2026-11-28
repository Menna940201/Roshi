# 🩺 Roshi – AI Medical Assistant

Roshi is an AI-powered medical assistant that uses **Retrieval-Augmented Generation (RAG)** to provide users with concise, context-based answers to medical questions using information retrieved from medical documents.

The project combines Large Language Models (LLMs), semantic search, and conversational AI to make medical information easier to access and understand.

## ✨ Features

- **Medical Question Answering:** Ask medical questions and receive relevant answers based on the available medical knowledge base.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from medical documents before generating an answer.
- **Semantic Search:** Uses vector embeddings to find contextually relevant information.
- **Conversational Interaction:** Supports follow-up questions using conversation history.
- **Source-Based Responses:** Provides references to the retrieved medical sources.
- **Language Adaptation:** Generates responses in the user's language.
- **Relevance Checking:** Evaluates retrieved context to improve answer relevance.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Chainlit | Conversational user interface |
| LangChain | RAG pipeline and document processing |
| FAISS | Vector database for similarity search |
| Hugging Face | Text embedding models |
| Sentence Transformers | Semantic text embeddings |
| Groq API | LLM inference |
| PyPDF | PDF document loading |

## 🧠 How It Works

Roshi follows a Retrieval-Augmented Generation (RAG) workflow:

1. **Document Loading:** Medical PDF documents are loaded and processed.
2. **Text Splitting:** Documents are divided into smaller chunks.
3. **Embedding Generation:** Text chunks are converted into numerical vector representations using an embedding model.
4. **Vector Storage:** Embeddings are stored in a FAISS vector database.
5. **Question Retrieval:** When a user asks a question, the system retrieves the most relevant document chunks.
6. **Answer Generation:** The retrieved context is passed to the language model to generate a concise, context-based response.
7. **Source Referencing:** Relevant sources are included with the generated answer.

## 📁 Project Structure

```text
Roshi/
│
├── .chainlit/              # Chainlit configuration and translations
│
├── model.py                # Main chatbot application
├── ingest.py               # Document processing and vector database creation
├── test_groq.py            # Groq API testing
├── test_retrieval.py       # Retrieval testing
│
├── requirements.txt        # Project dependencies
├── chainlit.md              # Chat interface welcome content
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Menna940201/Roshi.git
cd Roshi
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**
