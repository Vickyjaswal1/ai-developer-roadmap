#here we gonna understand Lnagchain framework

from langchain_groq import ChatGroq
# 👆 LangChain's Groq integration — connects LangChain to Groq AI

from langchain_huggingface import HuggingFaceEmbeddings
# 👆 LangChain's HuggingFace integration — for creating embeddings

from langchain_community.vectorstores import Chroma
# 👆 LangChain's ChromaDB integration — for storing and searching embeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
# 👆 Splits documents into chunks — same as before

from langchain_community.document_loaders import Docx2txtLoader
# 👆 Loads Word files


from dotenv import load_dotenv
# 👆 Loads our .env file so we can use API keys safely

import os
# 👆 Lets us read environment variables like our API key

load_dotenv()
# 👆 Actually loads the .env file into memory

#nnow we initialize the llm =============================================================================================================

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
        # 👆 Read API key from .env file — never hardcoded!
    model_name = "llama-3.3-70b-versatile"
)
# Initialize the embedding model
embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
# Converts text to numbers (embeddings)
#======================================================================================================================================
# Load Word file
loader = Docx2txtLoader("anime.docx") #here the doc is anime.doc in my system but for git i am making it empty
# 👆 Tell loader which file to load

documents = loader.load()
# 👆 Reads Word file and converts to LangChain Document format

print(f"Loaded {len(documents)} document(s)")

#==================================================================================================================================
#Make docs in to chunks and embedngs

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500, chunk_overlap = 100
)
#chunk_overlap=100=Each chunk will overlap the previous one by 100 characters so context isn’t lost.  

chunks = text_splitter.split_documents(documents)
#Takes your loaded .docx and splits it into multiple chunks.
print(len(chunks))
#=============================================================================================================================================
#Make a vector DB where we cn store the embeddings

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="anime_db"
)

#create a retreiver
#A retriever is needed because it searches your vector DB and returns the most relevant chunks to the LLM.Without it, the LLM cannot access your stored document.

retriever = vectorstore.as_retriever( #vectorstore.as_retriever()  Turns your Chroma DB into a search tool.
    search_type = "similarity",       #  search_type="similarity"  It will find chunks that are most similar to your question.
    search_kwargs = {"k" : 3}         #search_kwargs={"k": 3}  It will return the top 3 most relevant chunks.

)

#=========================================================================================================================================================================================
#Building QA (RAG) Chain

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Prompt template
prompt = ChatPromptTemplate.from_template("""
Use the following context to answer the question.

Context:{context}

Question:{question}

Answer:
""")

# Build RAG chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# Ask a question
query = "Who is Guts?"
response = rag_chain.invoke(query)
print(response.content)

