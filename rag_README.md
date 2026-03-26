RAG FLOW OF WORKING

STEP 1 — INDEXING (Done once)
Your PDF/Document
      ↓
Split into small chunks
      ↓
Convert chunks to Embeddings (numbers)
      ↓
Store in Vector Database

STEP 2 — QUERYING (Every time user asks)
User Question
      ↓
Convert question to Embedding
      ↓
Search Vector DB for similar chunks
      ↓
Get most relevant chunks
      ↓
Send chunks + question to AI
      ↓
AI answers based on YOUR data!

=================================================================================================

# 🔥 RAG (Retrieval Augmented Generation) — README

## 🎯 What is RAG?
AI doesn't know your private data. RAG fixes this by finding relevant parts of YOUR documents and sending them to AI to answer questions.

```
Your Document → Split → Embeddings → Vector DB → Search → AI Answer
```

---

## 📦 Setup
```bash
pip install langchain-text-splitters langchain-community chromadb sentence-transformers groq
```

---

## 🔄 RAG Flow

```
STEP 1 — INDEXING (Done once)
Document → Split into chunks → Convert to embeddings → Store in ChromaDB

STEP 2 — QUERYING (Every time user asks)
Question → Convert to embedding → Search ChromaDB → Get relevant chunks → Send to AI → Answer!
```

---

## 🏗️ Full Working Code

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 👆 Splits long documents into small chunks

from langchain_community.embeddings import HuggingFaceEmbeddings
# 👆 Converts text into numbers (embeddings) — free, no API key needed

import chromadb
# 👆 Vector Database — stores and searches embeddings

from groq import Groq
# 👆 Free AI model to generate the final answer

# ---- STEP 1: YOUR DOCUMENT ----
document = """
Your document text goes here.
Can be multiple paragraphs.
In real projects load from PDF or text file.
"""
# 👆 In real projects replace this with actual PDF/file content

# ---- STEP 2: SPLIT INTO CHUNKS ----
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    # 👆 Max characters per chunk (use 500-1000 in real projects)
    chunk_overlap=20
    # 👆 Shared characters between chunks so meaning isn't lost at edges
)

chunks = text_splitter.split_text(document)
# 👆 Returns a list of small text pieces

# ---- STEP 3: CREATE EMBEDDINGS MODEL ----
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# 👆 Free HuggingFace model
# Converts text → 384 numbers that represent meaning
# Similar meaning = similar numbers = that's how semantic search works!

# ---- STEP 4: STORE IN CHROMADB ----
client = chromadb.Client()
# 👆 Connect to ChromaDB (like a database connection)

collection = client.create_collection("my_documents")
# 👆 Create a collection (like a TABLE in MySQL)

for i, chunk in enumerate(chunks):
    # 👆 Loop through every chunk one by one
    # i = index number, chunk = actual text

    embedding = embedding_model.embed_query(chunk)
    # 👆 Convert chunk text to numbers

    collection.add(
        ids=[str(i)],
        # 👆 Unique ID for each chunk
        embeddings=[embedding],
        # 👆 The numbers representing meaning
        documents=[chunk]
        # 👆 The actual text
    )

print("All chunks stored in ChromaDB!")

# ---- STEP 5: SEARCH FOR RELEVANT CHUNKS ----
question = "Your question here?"
# 👆 This is what the user is asking

question_embedding = embedding_model.embed_query(question)
# 👆 Convert question to numbers so we can compare with stored chunks

results = collection.query(
    query_embeddings=[question_embedding],
    # 👆 Search ChromaDB using question's numbers
    n_results=2
    # 👆 Get 2 most relevant chunks
)

# ---- STEP 6: SEND TO AI AND GET ANSWER ----
groq_client = Groq(api_key="your-api-key-here")
# 👆 Connect to Groq API

context = " ".join(results["documents"][0])
# 👆 Combine the 2 relevant chunks into one string
# This is the background knowledge we send to AI

response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    # 👆 AI model we're using
    messages=[
        {"role": "system", "content": "Answer the question based only on the context provided."},
        # 👆 Tell AI to ONLY use our document — not its own knowledge

        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        # 👆 Send relevant chunks + question to AI
        # \n\n = two new lines separating context from question
    ]
)

print("\nAI Answer:")
print(response.choices[0].message.content)
# 👆 Print the final answer
```

---

## 🧩 Key Concepts

| Concept | Simple Explanation |
|---------|-------------------|
| **Chunks** | Small pieces of your document |
| **Embeddings** | Numbers that represent meaning of text |
| **Vector DB** | Database that stores and searches embeddings |
| **Semantic Search** | Search by meaning not exact keywords |
| **Context** | Relevant chunks sent to AI as background knowledge |

---

## ⚠️ Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `No module named langchain.text_splitter` | Use `langchain_text_splitters` instead |
| `Pydantic V1 warning` | Just a warning, ignore it — code still runs |
| `Collection already exists` | Use `get_or_create_collection()` instead of `create_collection()` |

---

## 💡 Key Takeaway
```
RAG = Give AI access to YOUR data without retraining it
```

---

*Part of AI for Developers Roadmap — Phase 3: LLM Engineering*