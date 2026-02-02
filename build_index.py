import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def build_index():
    df = pd.read_csv("load.csv")

    docs = []
    for _, row in df.iterrows():
        content = " | ".join([f"{col}: {row[col]}" for col in df.columns])
        docs.append(Document(page_content=content))

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(docs, embeddings)

    vectorstore.save_local("csv_vectors")
    print("✅ Vector index built successfully")


if __name__ == "__main__":
    build_index()
