# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import os
from dotenv import load_dotenv

from langsmith import traceable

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

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # <- change to your file


# ----------------- helpers (not traced individually) -----------------
@traceable(name="load_pdf", tags=["pdf", "loader"], metadata={"loader": "PyPDFLoader"})
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    all_docs = loader.load()  # list[Document]
    # Title pages (1-3 for Authors) + Chapter 4 (pages 142-158 for Logistic Regression)
    docs = (
        all_docs[:3] + all_docs[142:158]
    )  # ~19 pages (stays well under 100 RPM limit)
    return docs


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1500, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")
    return splits


@traceable(
    name="build_vectorstore",
    tags=["embedding", "vectorstore"],
    metadata={"embedding-model": "models/gemini-embedding-001", "vectorstore": "FAISS"},
)
def build_vectorstore(splits):
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model="text-embedding-3-small")

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.from_documents(splits, emb)


# ----------------- parent setup function (traced) -----------------
@traceable(name="setup_pipeline", tags=["setup"])
def setup_pipeline(pdf_path: str, chunk_size=1500, chunk_overlap=150):
    # ✅ These three steps are “clubbed” under this parent function
    docs = load_pdf(pdf_path)
    splits = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vs = build_vectorstore(splits)
    return vs


# ----------------- model, prompt, and run -----------------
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


# ----------------- one top-level (root) run -----------------
@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(pdf_path: str, question: str):
    # Parent setup run (child of root)
    vectorstore = setup_pipeline(pdf_path, chunk_size=1500, chunk_overlap=150)

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )

    chain = parallel | prompt | llm | StrOutputParser()

    # This LangChain run stays under the same root (since we're inside this traced function)
    lc_config = {"run_name": "pdf_rag_query"}
    return chain.invoke(question, config=lc_config)


# ----------------- CLI -----------------
if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
    try:
        q = input("\nQ: ").strip()
        if q:
            ans = setup_pipeline_and_query(PDF_PATH, q)
            print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
