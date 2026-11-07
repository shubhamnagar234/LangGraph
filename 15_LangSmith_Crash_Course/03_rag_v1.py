# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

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
from dotenv import load_dotenv
import os

load_dotenv()  # expects GOOGLE_API_KEY / OPENAI_API_KEY in .env

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # <-- change to your PDF filename

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
all_docs = loader.load()  # one Document per page

# Load Title pages (1-5 for Authors) + GLM chapter (pages 150-162 for GLM)
docs = (
    all_docs[:5] + all_docs[150:162]
)  # ~17 pages, ~30 chunks (stays well under the 100 RPM limit)

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
splits = splitter.split_documents(docs)
print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")


# 3) Embed + index
# If using OpenAIEmbeddings
# Initialize OpenAIEmbeddings
# emb = OpenAIEmbeddings(model="text-embedding-3-small")

# If using ChatGoogleGenerativeAI
# Initialize GoogleGenerativeAIEmbeddings
emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vs = FAISS.from_documents(splits, emb)
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

# 5) Chain
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


parallel = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

chain = parallel | prompt | llm | StrOutputParser()

# 6) Ask questions
print("PDF RAG ready. Ask a question (or type 'exit' / Ctrl+C to exit).")
while True:
    try:
        q = input("\nQ: ")
        if not q or q.strip().lower() in ["exit", "quit", "q"]:
            break
        ans = chain.invoke(q.strip())
        print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break
