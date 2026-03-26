#Here we gonna start about RAG : Retrieval Augmented Generation

#first we type this in Terminal :  pip install langchain chromadb sentence-transformers langchain-community

# langchain 👆 Main AI framework — helps us load, split documents and build RAG pipelines
 
# 👆chromadb Vector Database — stores our document chunks as embeddings
# Think of it like MySQL but for AI data

# 👆sentence-transformers  Converts text into embeddings (numbers that represent meaning)
# This is what makes semantic search possible

# 👆langchain-community  Extra tools for langchain — includes document loaders, PDF readers etc

from dotenv import load_dotenv
import os


from langchain_text_splitters import RecursiveCharacterTextSplitter
# ✅ New import path in latest langchain version# 👆 This tool splits long documents into small chunks
# Why? Because AI can only read limited text at once (token limit)
# RecursiveCharacterTextSplitter = smartly splits on paragraphs, then sentences, then words

from langchain_community.embeddings import HuggingFaceEmbeddings
# 👆 This converts our text chunks into embeddings (numbers)
# HuggingFace = free and open source AI models
# No API key needed for this!

import chromadb
# 👆 Our Vector Database
# This is where we store all our embeddings
# Later we search it to find relevant chunks

# Our sample document (we'll use a simple string for now instead of a PDF)
document = """
FastAPI is a modern web framework for building APIs with Python.
It is very fast and easy to use.
FastAPI automatically generates documentation for your API.
FastAPI supports async programming out of the box.
FastAPI uses Pydantic for data validation.
RAG stands for Retrieval Augmented Generation.
RAG helps AI answer questions based on your own documents.
RAG uses embeddings and vector databases to find relevant information.
"""
# 👆 This is our "document" — in real projects this would be a PDF or text file
# We are keeping it simple for now with a plain string

# Split the document into small chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    # 👆 Each chunk will be maximum 100 characters long
    # In real projects you'd use 500-1000

    chunk_overlap=20
    # 👆 Each chunk shares 20 characters with the next chunk
    # Why? So we don't lose meaning at the edges of chunks
)

chunks = text_splitter.split_text(document)
# 👆 Actually splits our document into chunks
# chunks = a list of small text pieces

# print(chunks)
# 👆 Let's see what our chunks look like

# Remove the print(chunks) line and add this instead

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
    # 👆 This is a free open source embedding model from HuggingFace
    # It converts text into numbers (embeddings)
    # all-MiniLM-L6-v2 = small, fast and free — perfect for learning
)

# Convert our first chunk to embedding just to test
#test_embedding = embedding_model.embed_query(chunks[0])
# 👆 embed_query() = converts a text string into a list of numbers
# chunks[0] = we are testing with the first chunk

#print(f"Text: {chunks[0]}")
# 👆 Print the original text

#print(f"Embedding length: {len(test_embedding)}")
# 👆 Print how many numbers the embedding has
# You'll see 384 numbers — that's how AI represents meaning!

# Create ChromaDB client and collection
client = chromadb.Client()
# 👆 Connect to ChromaDB — like a database connection

collection = client.create_collection("my_documents")
# 👆 Create a table called "my_documents" inside ChromaDB

# Store all chunks in ChromaDB
for i, chunk in enumerate(chunks):
    # 👆 Loop through every chunk one by one

    embedding = embedding_model.embed_query(chunk)
    # 👆 Convert each chunk to numbers (embeddings)

    collection.add(
        ids=[str(i)],
        # 👆 Unique ID for each chunk
        embeddings=[embedding],
        # 👆 The numbers representing meaning
        documents=[chunk]
        # 👆 The actual text
    )

print("All chunks stored in ChromaDB!")
# 👆 Confirmation that everything is saved
#===============================================================================================================
# Lets do a simple Test
# User's question
question = "What is FastAPI and how it is better than other frameworks?"
# 👆 This is what the user is asking

question_embedding = embedding_model.embed_query(question)
# 👆 Convert the question to numbers (embedding)
# Why? So we can compare it with our stored chunks

results = collection.query(
    query_embeddings=[question_embedding],
    # 👆 Search ChromaDB using the question's numbers
    
    n_results=2
    # 👆 Get the 2 most relevant chunks
    # These are the chunks most similar in MEANING to our question
)

print("Relevant chunks found:")
print(results["documents"])
# 👆 Print what ChromaDB found as most relevant

#================================================================================================================

#LETS GET A PROPER ANSWER WHILE CONNECTING WITH AN LLM API
from groq import Groq
# 👆 Import Groq so we can call the AI

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# 👆 Connect to Groq API

# Combine the relevant chunks into one context string
context = " ".join(results["documents"][0])
# 👆 Join the 2 relevant chunks into one piece of text
# This is what we'll send to AI as background knowledge

response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    # 👆 The AI model we're using

    messages=[
        {"role": "system", "content": "Answer the question based only on the context provided."},
        # 👆 Tell AI to ONLY use our document data — not its own knowledge

        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        # 👆 Send both the relevant chunks AND the question to AI
        # f-string lets us insert variables into the string
        # \n\n = two new lines (separator between context and question)
    ]
)

print("\nAI Answer:")
print(response.choices[0].message.content)
# 👆 Print the final AI answer