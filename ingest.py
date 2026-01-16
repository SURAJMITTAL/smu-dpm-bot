import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Set USER_AGENT to identify requests
os.environ['USER_AGENT'] = 'SMU-DPM-Chatbot/1.0'

# Configuration
URL = "https://www.samuelmerritt.edu/doctor-podiatric-medicine"
DB_FAISS_PATH = "vectorstore/db_faiss"

def create_vector_db():
    print(f"Loading content from {URL}...")
    loader = WebBaseLoader(URL)
    documents = loader.load()

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)

    print(f"Creating embeddings with HuggingFace (locally)...")
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})

    print("Building vector store...")
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"Vector store saved to {DB_FAISS_PATH}")

if __name__ == "__main__":
    create_vector_db()
