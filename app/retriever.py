import os
import pandas as pd
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

def load_and_split_csv(csv_path = "data/edu_qa.text"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at path: {csv_path}")
    print(f"Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("The CSV file is empty. Please check the input data.")
    texts = df['document_chunk'].fillna('') + "\n" + df['retrieved_context'].fillna('')
    docs = [Document(page_content=text) for text in texts]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)

def build_faiss_index_from_csv():
    docs = load_and_split_csv()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    faiss_db = FAISS.from_documents(docs, embeddings)
    faiss_db.save_local('faiss_index')
    print("FAISS index created and saved")
    return faiss_db

if __name__ == "__main__":
    build_faiss_index_from_csv()
