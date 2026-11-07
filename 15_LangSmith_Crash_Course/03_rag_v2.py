# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import os
from dotenv import load_dotenv

from langsmith import traceable  # <-- key import

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

# --- LangSmith env (make sure these are set) ---
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=...
# LANGCHAIN_PROJECT=pdf_rag_demo

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # change to your file


# ---------- traced setup steps ----------
@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    all_docs = loader.load()  # list[Document]
    # Load Title pages (1-3 for Authors) + Chapter 3 (pages 68-84 for Linear Regression)
    docs = all_docs[:3] + all_docs[68:84]  # ~19 pages (stays well under 100 RPM limit)
    return docs


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1500, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")
    return splits


@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model="text-embedding-3-small")

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # FAISS.from_documents internally calls the embedding model:
    vs = FAISS.from_documents(splits, emb)
    return vs


# You can also trace a “setup” umbrella span if you want:
@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vs = build_vectorstore(splits)
    return vs


# ---------- pipeline ----------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# Build the index under traced setup
vectorstore = setup_pipeline(PDF_PATH)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parallel = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

chain = parallel | prompt | llm | StrOutputParser()

# ---------- run a query (also traced) ----------
print("PDF RAG ready. Ask a question (or type 'exit' / Ctrl+C to exit).")
while True:
    try:
        q = input("\nQ: ")
        if not q or q.strip().lower() in ["exit", "quit", "q"]:
            break
        config = {"run_name": "pdf_rag_query"}
        ans = chain.invoke(q.strip(), config=config)
        print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break
