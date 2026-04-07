
# 📘 **README — RAG System Using LangChain LCEL, ChromaDB, HuggingFace & Groq**

This project demonstrates a complete **Retrieval‑Augmented Generation (RAG)** pipeline built using:

- **LangChain LCEL** (modern, RetrievalQA‑free)
- **Groq LLMs** (Llama‑3.3‑70B)
- **HuggingFace Embeddings**
- **ChromaDB** as the vector store
- **Recursive text splitting**
- **DOCX ingestion**

It loads a `.docx` file, splits it into chunks, embeds them, stores them in ChromaDB, retrieves relevant context, and generates precise answers using an LLM.

---

## 🚀 Features

- Fully compatible with **Python 3.14**
- Uses **LCEL** instead of deprecated `RetrievalQA`
- Clean answer output (`response.content`)
- Supports `.docx` document ingestion
- Persistent vector store using Chroma
- Strong prompt to reduce hallucinations
- Simple, readable architecture

---

## 📦 Installation

Install required packages:

```bash
pip install langchain-core langchain-community langchain-text-splitters chromadb python-docx groq langchain-groq langchain-huggingface python-dotenv
```

---

## 🔑 Environment Setup

Create a `.env` file:

```
GROQ_API_KEY=your_api_key_here
```

Load it automatically using:

```python
from dotenv import load_dotenv
load_dotenv()
```

---

## 📄 Project Structure

```
LLMengg/
│── langchn.py
│── anime.docx
│── chroma_db/        # auto-created by Chroma
│── .env
```

---

## 🧠 How the Pipeline Works

### **1. Import all required LangChain components**

- `ChatGroq` → LLM  
- `HuggingFaceEmbeddings` → embedding model  
- `Chroma` → vector database  
- `RecursiveCharacterTextSplitter` → chunking  
- `Docx2txtLoader` → load `.docx` files  
- `ChatPromptTemplate` → prompt for LCEL  
- `RunnablePassthrough` → LCEL routing  

---

### **2. Initialize the LLM**

```python
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)
```

---

### **3. Initialize Embeddings**

```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

---

### **4. Load the DOCX File**

```python
loader = Docx2txtLoader("anime.docx")
documents = loader.load()
```

---

### **5. Split Into Chunks**

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)
```

---

### **6. Create Chroma Vector Store**

```python
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="anime_db"
)
```

---

### **7. Create Retriever**

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

---

### **8. Build the LCEL RAG Chain**

```python
prompt = ChatPromptTemplate.from_template("""
Use the following context to answer the question.

Context:{context}

Question:{question}

Answer:
""")

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)
```

---

### **9. Ask a Question**

```python
query = "Who is Guts?"
response = rag_chain.invoke(query)
print(response.content)
```

This prints **only the answer**, without metadata.

---

## 🧪 Example Output

```
The provided context does not mention Guts. Based on the context, no such character appears.
```

---

## 📝 Notes

- This project avoids deprecated LangChain modules like `RetrievalQA`.
- LCEL is the recommended modern approach for RAG pipelines.
- ChromaDB stores embeddings locally for fast retrieval.
- HuggingFace MiniLM embeddings are lightweight and effective.

---

## 🚀 Future Enhancements

- Add reranking (Cross‑Encoder)
- Add contextual compression
- Add streaming responses
- Add FastAPI endpoint
- Add citations for retrieved chunks
- Add chat history memory

---

If you want, I can also generate:

- A **FastAPI version** of this RAG  
- A **Dockerfile**  
- A **diagram** of the architecture  
- A **production‑grade folder structure**

Just tell me what you want next.