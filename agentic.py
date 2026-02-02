# import pandas as pd
# from langchain_ollama import OllamaLLM
# from langchain_core.prompts import PromptTemplate

# def ask_agent(question: str) -> str:
#     # Load CSV
#     df = pd.read_csv("load.csv")

#     # Convert CSV to text
#     csv_text = df.to_string(index=False)

#     # Local Ollama model (CORRECT)
#     llm = OllamaLLM(model="llama3")

#     prompt = PromptTemplate(
#         input_variables=["question"],
#         template="""
# You are an AI assistant.

# Rules:
# - Answer ONLY using the CSV data provided.
# - Match rows and columns carefully.
# - If the answer is not present, say exactly: "Data not found".

# CSV Data:
# {csv_data}

# Question:
# {question}

# Answer:
# """
#     )

#     full_prompt = prompt.format(
#         csv_data=csv_text,
#         question=question
#     )

#     return llm.invoke(full_prompt)
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

def ask_agent(question: str) -> str:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.load_local(
        "csv_vectors",
        embeddings,
        allow_dangerous_deserialization=True
    )

    # 🔍 semantic search
    docs = vectorstore.similarity_search(question, k=3)

    if not docs:
        return "Data not found"

    context = "\n".join([doc.page_content for doc in docs])

    llm = OllamaLLM(model="llama3")

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are an AI assistant.

Rules:
- Answer ONLY using the context provided.
- If the answer is not present, say exactly: "Data not found".

Context:
{context}

Question:
{question}

Answer:
"""
    )

    return llm.invoke(
        prompt.format(context=context, question=question)
    )
