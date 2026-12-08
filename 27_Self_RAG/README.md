# Self-RAG Tutorial: How to Make Your AI Fact-Check Itself | Advanced RAG

## Overview

Self-RAG is an advanced framework that empowers AI models to dynamically retrieve relevant documents, evaluate their quality and relevance, and use this information to produce better answers—all within a single, flexible graph architecture.

In this tutorial, we dive deep into **Self-RAG (Self-Reflective Retrieval-Augmented Generation)**, a powerful technique designed to fix the biggest flaws in traditional RAG systems: unnecessary retrievals, irrelevant documents, and hallucinations.

## Introduction to Advanced RAG Techniques

This guide serves as an introduction to Advanced RAG (Retrieval-Augmented Generation) techniques, specifically focusing on Self-RAG (Self-Reflective RAG). This tutorial explains why traditional RAG systems often fall short and demonstrates how to implement a self-correcting AI architecture to overcome these limitations.

**Core Problems with Traditional RAG:**

- Indiscriminate/Unnecessary Retrieval
- Blind Trust in Documents
- Lack of Answer Verification

![Figure 1: Traditional RAG vs Self-RAG](images/traditional_rag_vs_self_rag.jpg)
_High-level comparison between linear Traditional RAG and self-reflective Self-RAG._

## Prerequisites

Before diving into Self-RAG (Self-Reflective Retrieval-Augmented Generation), it is essential to have a solid understanding of the RAG architecture:

- **Required Knowledge**: You should be familiar with the theory behind RAG and, if possible, have experience building basic RAG applications.
- **Recommendation**: If you are new to RAG, we recommend reviewing foundational LangChain and RAG concepts first before continuing with this tutorial.
- **Technical Note**: The implementation shown in this tutorial uses OpenAI/Gemini chat LLMs rather than a fine-tuned model as described in the original Self-RAG paper; however, the conceptual principles remain the same.

## 3 Major Problems with Traditional RAG

We examine three fundamental flaws in traditional RAG systems that necessitate more advanced architectures like Self-RAG:

- **Indiscriminate/Unnecessary Retrieval**: Traditional RAG systems often perform retrieval for every single query, even when the LLM already possesses the necessary knowledge from its training. This creates extra latency and can lead to lower-quality answers by introducing irrelevant context.
- **Blind Trust in Documents**: These systems frequently rely on the retrieved chunks as absolute ground truth, even when they are irrelevant or factually incorrect. Because documents are retrieved based on semantic similarity, an irrelevant but keyword-matching document can still be injected into the prompt, causing the model to generate inaccurate responses.
- **Lack of Answer Verification**: There is no internal mechanism in standard RAG to verify whether the final generated output is actually supported by the retrieved evidence or if the model has drifted into hallucination.

![Figure 2: Three Major Problems with Traditional RAG](images/three_major_problems_with_traditional_rag.png)
_Summary of the three core Traditional RAG flaws: indiscriminate retrieval, blind trust, and lack of verification._

## Problem 1: Indiscriminate/Unnecessary Retrieval

The problem of indiscriminate or unnecessary retrieval occurs when a Retrieval-Augmented Generation (RAG) system performs a document search for every user query, even when the Large Language Model (LLM) already possesses the necessary information through its parametric knowledge.

### Key Issues Resulting From This

- **Reduced Confidence**: Injecting unnecessary, potentially conflicting, or redundant context can make the LLM less certain of its answer, leading to hesitant language like `"typically"` or `"depending on the context"`.
- **Inefficient Computation**: Performing retrieval and subsequent generation for simple questions wastes computational resources and increases latency unnecessarily.

![Figure 3: Indiscriminate Retrieval Key Issues](images/indiscriminate_retrieval_key_issues.png)
_Why unnecessary retrieval lowers answer confidence and wastes compute._

## Problem 2: Blind Trust in Documents

The problem of Blind Trust in Documents refers to the tendency of traditional Retrieval-Augmented Generation (RAG) systems to force a Large Language Model (LLM) to generate an answer based on retrieved documents, even if they are irrelevant or factually incorrect for the user's query.

### Key Aspects of This Issue

- **Semantic Over-reliance**: RAG systems typically retrieve chunks based on semantic similarity, meaning the retrieved document might share a topic with the user's question but fail to address the specific intent or core issue.
- **Forced Grounding**: When the system provides these irrelevant documents to the LLM as the "ground truth" or context, the model may feel compelled to synthesize an answer from them, resulting in factually incorrect or illogical responses.
- **Example**: If a user asks, _"What causes diabetes?"_ and the system retrieves a document describing only the physiological effects of diabetes rather than its causes, the model might falsely state that the symptoms or effects are the actual causes of the condition.

![Figure 4: Blind Trust in Documents Infographic](images/blind_trust_in_documents_infographic.png)
_How forcing answers from semantically similar but off-topic chunks causes incorrect responses._

## Problem 3: Lack of Answer Verification

The problem of Lack of Answer Verification is a major limitation in traditional Retrieval-Augmented Generation (RAG) architectures. Once a system generates an answer based on retrieved documents, it typically presents that output to the user as final without any subsequent fact-checking or internal validation.

### Key Issues With This Lack of Verification

- **Hallucinations**: Without a mechanism to check if the response is actually grounded in the provided context, the model may confidently output information that is factually incorrect or completely fabricated.
- **Lack of Accountability**: Because the system does not self-reflect on the accuracy or relevance of its generated answer, it fails to distinguish between a truly helpful response and a wrong one.
- **Self-RAG Fix**: Self-RAG addresses this by introducing specialized nodes that verify whether an answer is supported by the retrieved evidence and whether it is truly useful for the user's original query.

![Figure 5: Self-RAG Verifying Grounded Answers](images/self_rag_verifying_grounded_answers.png)
_Why post-generation verification is essential to catch fabricated claims before returning answers._

## What is Self-RAG? (Self-Reflective RAG)

Self-RAG (Self-Reflective Retrieval-Augmented Generation) is an advanced architecture designed to enhance traditional RAG systems by incorporating self-reflection at every stage of the process.

Unlike traditional systems that often operate linearly, Self-RAG constantly evaluates its own actions to improve the quality and reliability of its outputs. It accomplishes this by answering four critical questions throughout its workflow:

- **Is retrieval necessary?**: The system evaluates if the LLM can answer the query using its own parametric knowledge or if it needs to fetch external documents.
- **Are retrieved documents relevant?**: It verifies if the retrieved documents are actually pertinent to answering the user's specific question, filtering out noise.
- **Is the response grounded?**: It checks if the generated answer is fully supported by the retrieved context, effectively detecting potential hallucinations.
- **Is the response useful?**: It determines whether the final answer directly addresses and justifies the user's initial query.

![Figure 6: Self-RAG Reflective Retrieval Workflow](images/self_rag_reflective_retrieval_workflow.png)
_Self-reflective loop verifying retrieval need, document relevance, grounding, and usefulness._

## The 4 Key Questions Self-RAG Answers

Self-RAG (Self-Reflective Retrieval-Augmented Generation) improves upon traditional RAG systems by actively evaluating its own processes. It achieves this by answering four specific questions throughout its workflow:

- **Is retrieval necessary?**: The system evaluates if the user query can be answered using the LLM's existing training (parametric) knowledge or if it requires fetching external documents.
- **Are retrieved documents relevant?**: It verifies if the retrieved documents are actually pertinent to answering the specific question, allowing it to filter out irrelevant information (noise).
- **Is the response grounded?**: This step checks if the generated answer is fully supported by the retrieved context, which helps in detecting and preventing hallucinations.
- **Is the response useful?**: Finally, it determines whether the generated response truly addresses and satisfies the user's initial query.

![Figure 7: Four Reflection Tokens](images/four_reflection_tokens.jpg)
_The four reflection decisions (`Retrieve`, `ISREL`, `ISSUP`, `ISUSE`) from the Self-RAG framework._

## Architectural Overview & Logic

The Self-RAG architecture improves on traditional systems by introducing a self-reflective loop using specific nodes to manage retrieval, relevance, and response quality. Its logic operates through a series of sequential decisions:

- **Decision Node**: Upon receiving a user query, the system decides whether it can be answered via the LLM's internal parametric knowledge or if it requires external document retrieval.
- **Retrieval & Filtering**: If retrieval is necessary, documents are fetched and then scrutinized by a relevance filter node, which discards irrelevant documents to reduce noise.
- **Generation & Grounding**: A response is generated based only on the relevant documents. A Support Node then checks for hallucinations by evaluating if the answer is fully, partially, or not supported by the retrieved context.
- **Revision Loop**: If an answer is found to be unsupported or partially supported, a Revised Answer Node refines the output to ensure it remains grounded in the provided evidence.
- **Usefulness Verification**: Finally, the system assesses if the response is actually helpful for the user's query, iterating with a query-rewrite node if necessary.

![Figure 8: Self-RAG Architecture](images/self_rag_architecture.jpg)
_Original Self-RAG paper architecture showing reflection tokens guiding retrieval and generation._

![Figure 9: Architectural Overview and Logic Diagram](images/architectural_overview_and_logic_diagram.png)
_End-to-end LangGraph Self-RAG architecture combining gating, filtering, support verification, and query rewriting._

![Figure 10: Inference Algorithm](images/inference_algorithm.jpg)
_Self-RAG inference algorithm from the research paper._

## Step 1: Implementing the Retrieval Decision Node

In Step 1, the workflow introduces the first self-reflective gate—the **Retrieval Decision Node**—to eliminate unnecessary retrievals by deciding whether a question can be answered directly or requires company documents:

- **Knowledge Base Setup**: Uses three documents for a hypothetical company (_Nexa AI Solutions_): Company Profile, Company Policies (HR & leave rules), and Products & Pricing. Documents are split into 600-character chunks (150 overlap), indexed in a vector store, and wrapped in a retriever.
- **State Design**: Tracks `question`, `need_retrieval` (boolean routing decision), `docs` (retrieved chunks), and `answer`.
- **Retrieval Decision (`decide_retrieval`)**: Uses a Pydantic `ShouldRetrieve` schema (`True` when specific company facts or external sources are required; `False` for general concepts/definitions; defaults to `True` when unsure) with structured LLM output to set `need_retrieval`.
- **Conditional Routing (`generate_direct` vs. `retrieve`)**:
  - **General Query (`"What is Machine Learning?"`)**: Sets `need_retrieval = False`, skips the vector store (`docs = []`), and answers directly from the LLM's parametric knowledge via `generate_direct`.
  - **Company-Specific Query (`"Who is the CEO of Nexa AI?"`)**: Sets `need_retrieval = True` and routes to `retrieve` to fetch relevant company chunks (e.g., identifying Aarav Mehta as CEO).

![Figure 11: Retrieval Decision Node Workflow Infographic](images/retrieval_decision_node_workflow_infographic.png)
_Step 1 workflow routing between direct parametric generation and vector store retrieval._

### Code Walkthrough: Retrieval Decision Gate (`self_rag_step1.ipynb`)

The notebook [`self_rag_step1.ipynb`](self_rag_step1.ipynb) implements the `decide_retrieval` gate routing between `generate_direct` and `retrieve`.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool

    docs: List[Document]

    answer: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `need_retrieval`, `docs`, and `answer`.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

# IMPORTANT: no `.content` for structured output
should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: "State"):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {
        "answer": out.content
    }
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define conditional edge routing after retrieval decision

```python
# Define conditional edge routing after retrieval decision
def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "generate_direct"
```

- Routes execution to `retrieve` when `need_retrieval` is `True`, or directly to `generate_direct` otherwise.

#### Step 11: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {
        "generate_direct": "generate_direct",
        "retrieve": "retrieve",
    },
)

g.add_edge("generate_direct", END)
g.add_edge("retrieve", END)  # temporary END for retrieval path

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 12: Compiled Step 1 Self-RAG graph (`decide_retrieval -> generate_direct / retrieve`) rendered inside `self_rag_step1.ipynb`.](images/self_rag_step1_graph.png)
_Compiled Step 1 Self-RAG graph (`decide_retrieval -> generate_direct / retrieve`) rendered inside `self_rag_step1.ipynb`._

#### Step 12: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
    {
        "question": "What is Machine Learning",
        "need_retrieval": False,
        "docs": [],
        "answer": "",
    }
)

print(result["answer"])
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 13: Inspect result['need_retrieval']

```python
# Inspect result['need_retrieval']
result['need_retrieval']
```

- Inspect result['need_retrieval'].

#### Step 14: Inspect result['docs']

```python
# Inspect result['docs']
result['docs']
```

- Inspect result['docs'].

## Step 2: Filtering Relevant Documents

In the Self-RAG architecture, the Filtering Relevant Documents step is a critical mechanism designed to reduce noise by ensuring that only information pertinent to the user's query is used for generation.

### How the Relevance Filter Works

- **Document Assessment**: After initial retrieval from the vector store, the system evaluates each document independently to determine if it truly helps answer the user's query.
- **State Management**: A new key, `relevant_docs`, is added to the system state. Only documents labeled as `"relevant"` by the model are stored in this key; all others are ignored.
- **Implementation Node**: This is implemented as a specific node in the LangGraph workflow. The system utilizes an LLM prompted to act as a judge, returning a structured JSON output (Boolean `is_relevant`) based on both the user query and the individual document chunk.
- **Iterative Loop**: By looping through all retrieved documents and testing each one, the system effectively filters out semantic noise that might have been retrieved due to simple keyword or vector similarity.

By ensuring that the subsequent generation step only receives high-quality, relevant context, the system significantly improves the precision and reliability of its final responses.

![Figure 13: Self-RAG Document Filtering Workflow](images/self_rag_document_filtering_workflow.png)
_Step 2 relevance-filter loop keeping only chunks that help answer the user query._

### Code Walkthrough: Document Relevance Filtering (`self_rag_step2.ipynb`)

The notebook [`self_rag_step2.ipynb`](self_rag_step2.ipynb) adds the `is_relevant` node to filter retrieved chunks down to `relevant_docs`.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool

    docs: List[Document]
    relevant_docs: List[Document]     # New

    answer: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `need_retrieval`, `docs`, and `answer`.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

# IMPORTANT: no `.content` for structured output
should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: "State"):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {
        "answer": out.content
    }
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question, else False."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for answering the question."
        ),
        (
            "human",
            "Question:\n{question}\n\nDocument:\n{document}"
        ),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):

    relevant_docs: List[Document] = []

    for doc in state["docs"]:
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content
            )
        )

        if decision.is_relevant:
            relevant_docs.append(doc)

    return {"relevant_docs": relevant_docs}
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define conditional edge routing after retrieval decision

```python
# Define conditional edge routing after retrieval decision
def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "generate_direct"
```

- Routes execution to `retrieve` when `need_retrieval` is `True`, or directly to `generate_direct` otherwise.

#### Step 12: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)
g.add_node("is_relevant", is_relevant) # New

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {
        "generate_direct": "generate_direct",
        "retrieve": "retrieve",
    },
)

g.add_edge("generate_direct", END)
g.add_edge("retrieve", "is_relevant") # New
g.add_edge("is_relevant", END) # New

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 14: Compiled Step 2 Self-RAG graph (`retrieve -> is_relevant`) rendered inside `self_rag_step2.ipynb`.](images/self_rag_step2_graph.png)
_Compiled Step 2 Self-RAG graph (`retrieve -> is_relevant`) rendered inside `self_rag_step2.ipynb`._

#### Step 13: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
    {
        "question": "Who is the CEO of NexaAI",
        "need_retrieval": False,
        "docs": [],
        "answer": "",
    }
)

print(result["answer"])
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 14: Inspect result['need_retrieval']

```python
# Inspect result['need_retrieval']
result['need_retrieval']
```

- Inspect result['need_retrieval'].

#### Step 15: Print all retrieved document chunks

```python
# Print all retrieved document chunks
for doc in result['docs']:
    print(doc.page_content)
    print("*"*100)
```

- Iterates through `result['docs']` and prints each raw retrieved chunk.

#### Step 16: Print filtered relevant document chunks

```python
# Print filtered relevant document chunks
for doc in result['relevant_docs']:
    print(doc.page_content)
    print("*"*100)
```

- Iterates through `result['relevant_docs']` and prints each filtered relevant chunk.

## Step 3: Generating Answers from Context

In the Self-RAG architecture, the Generating Answers from Context step focuses on crafting precise, evidence-based responses:

- **Context Construction**: The relevant documents previously filtered are combined into a structured `context` string, which serves as the grounding information for the LLM.
- **Prompting Strategy**: The LLM is instructed through a system prompt to act as a business RAG assistant, explicitly tasked with answering the user's question using only the provided context.
- **Node Logic**: This step is implemented as a specific node in LangGraph (`generate_from_context`). It takes the user's question and the aggregated context to generate an answer.
- **Downstream Branching**: If the filtered list of relevant documents contains information, the system proceeds to generate the answer. If no relevant information is found, the system routes to a secondary node (labeled `no_relevant_docs`, or optionally a web-search fallback) to handle the flow cleanly.

![Figure 15: Context-Aware Answer Generation Flowchart](images/context_aware_answer_generation_flowchart.png)
_Step 3 branching between grounded context generation and `no_relevant_docs` fallback._

### Code Walkthrough: Grounded Answer Generation (`self_rag_step3.ipynb`)

The notebook [`self_rag_step3.ipynb`](self_rag_step3.ipynb) adds `generate_from_context` and `no_relevant_docs` branching after relevance filtering.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool

    docs: List[Document]
    relevant_docs: List[Document]

    context: str # New
    answer: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `need_retrieval`, `docs`, and `answer`.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

# IMPORTANT: no `.content` for structured output
should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: "State"):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {
        "answer": out.content
    }
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question, else False."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for answering the question."
        ),
        (
            "human",
            "Question:\n{question}\n\nDocument:\n{document}"
        ),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):

    relevant_docs: List[Document] = []

    for doc in state["docs"]:
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content
            )
        )

        if decision.is_relevant:
            relevant_docs.append(doc)

    return {"relevant_docs": relevant_docs}
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business RAG assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say:\n"
            "'No relevant document found.'\n"
            "Do not use outside knowledge.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

def generate_from_context(state: State):
    # Stuff relevant docs into one block
    context = "\n\n---\n\n".join(
        [d.page_content for d in state.get("relevant_docs", [])]
    ).strip()

    if not context:
        return {"answer": "No relevant document found.", "context": ""}

    out = llm.invoke(
        rag_generation_prompt.format_messages(
            question=state["question"],
            context=context
        )
    )
    return {"answer": out.content, "context": context}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define fallback node when no relevant documents are found

```python
# Define fallback node when no relevant documents are found
def no_relevant_docs(state: State):
    return {"answer": "No relevant document found.", "context": ""}
```

- Fallback terminal node returning `"No relevant document found."` when no retrieved chunks pass relevance filtering.

#### Step 13: Define conditional edge routing after retrieval decision

```python
# Define conditional edge routing after retrieval decision
def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "generate_direct"
```

- Routes execution to `retrieve` when `need_retrieval` is `True`, or directly to `generate_direct` otherwise.

#### Step 14: Define conditional edge routing after document relevance filtering

```python
# Define conditional edge routing after document relevance filtering
def route_after_relevance(state: State) -> Literal["generate_from_context", "no_relevant_docs"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_relevant_docs"
```

- Routes to `generate_from_context` when `relevant_docs` is non-empty, or to the fallback branch (`no_relevant_docs` / `rewrite_query`) when empty.

#### Step 15: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)
g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_relevant_docs", no_relevant_docs)

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {
        "generate_direct": "generate_direct",
        "retrieve": "retrieve",
    },
)

g.add_edge("generate_direct", END)

g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "no_relevant_docs": "no_relevant_docs",
    },
)

g.add_edge("generate_from_context", END)
g.add_edge("no_relevant_docs", END)

app = g.compile()

app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 16: Compiled Step 3 Self-RAG graph (`is_relevant -> generate_from_context / no_relevant_docs`) rendered inside `self_rag_step3.ipynb`.](images/self_rag_step3_graph.png)
_Compiled Step 3 Self-RAG graph (`is_relevant -> generate_from_context / no_relevant_docs`) rendered inside `self_rag_step3.ipynb`._

#### Step 16: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
    {
        "question": "What is the refund policy of NexaAI",
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
    }
)

print(result["answer"])
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 17: Sample test queries for verifying Self-RAG branches

```python
# Sample test queries for verifying Self-RAG branches
# Who is the CEO of NexaAI?
# What is the refund policy of NexaAI
```

- Sample test queries for verifying Self-RAG branches.

#### Step 18: Print filtered relevant document chunks

```python
# Print filtered relevant document chunks
for doc in result['relevant_docs']:
    print(doc.page_content)
    print("*"*100)
```

- Iterates through `result['relevant_docs']` and prints each filtered relevant chunk.

### Code Walkthrough: Optional Web Search Fallback Extension (`self_rag_web.ipynb`)

The bonus notebook [`self_rag_web.ipynb`](self_rag_web.ipynb) replaces `no_relevant_docs` with `rewrite_query -> web_search` via Tavily when internal PDFs lack relevant documents.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool

    docs: List[Document]
    relevant_docs: List[Document]

    context: str
    answer: str

    # web query (no loop flags)
    web_query: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `retrieval_query` (when query rewriting is active), `need_retrieval`, `docs`, and `relevant_docs`.
- Adds reflection state fields (`context`, `answer`, `issup`, `evidence`, `retries`, `isuse`, `use_reason`, `rewrite_tries`) as later Self-RAG stages are enabled.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

# IMPORTANT: no `.content` for structured output
should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: "State"):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {
        "answer": out.content
    }
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question, else False."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for answering the question."
        ),
        (
            "human",
            "Question:\n{question}\n\nDocument:\n{document}"
        ),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):

    relevant_docs: List[Document] = []

    for doc in state["docs"]:
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content
            )
        )

        if decision.is_relevant:
            relevant_docs.append(doc)

    return {"relevant_docs": relevant_docs}
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business RAG assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say:\n"
            "'No relevant document found.'\n"
            "Do not use outside knowledge.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

def generate_from_context(state: State):
    # Stuff relevant docs into one block
    context = "\n\n---\n\n".join(
        [d.page_content for d in state.get("relevant_docs", [])]
    ).strip()

    if not context:
        return {"answer": "No relevant document found.", "context": ""}

    out = llm.invoke(
        rag_generation_prompt.format_messages(
            question=state["question"],
            context=context
        )
    )
    return {"answer": out.content, "context": context}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define web query rewriter and Tavily web search fallback node

```python
# Define web query rewriter and Tavily web search fallback node
class WebQuery(BaseModel):
    query: str

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6–14 words).\n"
            "- If the question implies recency, add (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)

def rewrite_query_node(state: State):
    out = rewrite_chain.invoke({"question": state["question"]})
    return {"web_query": out.query}

tavily = TavilySearchResults(max_results=5)

def web_search_node(state: State):
    q = state.get("web_query") or state["question"]
    results = tavily.invoke({"query": q})

    docs = []
    for r in results or []:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        docs.append(
            Document(
                page_content=text,
                metadata={"source": "web", "url": url, "title": title},
            )
        )

    return {"docs": docs}
```

- Rewrites failed internal queries into concise web search keywords (`rewrite_query_node`) and queries Tavily (`TavilySearchResults`).
- Converts web search results into LangChain `Document` objects stored in `relevant_docs`.

#### Step 13: Define fallback node when no relevant documents are found

```python
# Define fallback node when no relevant documents are found
def no_relevant_docs(state: State):
    return {"answer": "No relevant document found.", "context": ""}
```

- Fallback terminal node returning `"No relevant document found."` when no retrieved chunks pass relevance filtering.

#### Step 14: Define conditional edge routing after retrieval decision

```python
# Define conditional edge routing after retrieval decision
def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "generate_direct"
```

- Routes execution to `retrieve` when `need_retrieval` is `True`, or directly to `generate_direct` otherwise.

#### Step 15: Define conditional edge routing after document relevance filtering

```python
# Define conditional edge routing after document relevance filtering
def route_after_relevance(state: State) -> Literal["generate_from_context", "rewrite_query"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "rewrite_query"
```

- Routes to `generate_from_context` when `relevant_docs` is non-empty, or to the fallback branch (`no_relevant_docs` / `rewrite_query`) when empty.

#### Step 16: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)

# ✅ new nodes (replace no_relevant_docs)
g.add_node("rewrite_query", rewrite_query_node)
g.add_node("web_search", web_search_node)

# Edges
g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {
        "generate_direct": "generate_direct",
        "retrieve": "retrieve",
    },
)

g.add_edge("generate_direct", END)

# vector retrieval → relevance
g.add_edge("retrieve", "is_relevant")

# relevance router: if relevant → generate, else → rewrite_query
g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "rewrite_query": "rewrite_query",
    },
)

# web fallback path
g.add_edge("rewrite_query", "web_search")
g.add_edge("web_search", "is_relevant")  # 🔁 circle back

# final
g.add_edge("generate_from_context", END)

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 17: Compiled Self-RAG graph with Tavily web search fallback rendered inside `self_rag_web.ipynb`.](images/self_rag_web_graph.png)
_Compiled Self-RAG graph with Tavily web search fallback rendered inside `self_rag_web.ipynb`._

#### Step 17: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
    {
        "question": "Who won the Aus vs Zim World T20 match 2026 and who was the top scorer",
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
    }
)

print(result["answer"])
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 18: Print filtered relevant document chunks

```python
# Print filtered relevant document chunks
for doc in result['relevant_docs']:
    print(doc.page_content)
    print("*"*100)
```

- Iterates through `result['relevant_docs']` and prints each filtered relevant chunk.

#### Step 19: Inspect len(result['relevant_docs'])

```python
# Inspect len(result['relevant_docs'])
len(result['relevant_docs'])
```

- Inspect len(result['relevant_docs']).

## Step 4: Detecting Hallucinations (Support Node)

In Step 4, a **Support Node** (`is_supported`) is added right after `generate_from_context` to inspect whether every factual claim in the generated answer is actually backed by the retrieved context rather than fabricated by the LLM:

- **State & Structured Schema**: Extends state with `issup` (`"fully_supported"`, `"partially_supported"`, or `"no_support"`) and an `evidence` list capturing supporting context facts. A structured-output LLM receives the `question`, generated `answer`, and `context` to emit the verdict and supporting evidence.
- **Verifying Across Three Test Cases**:
  - **Fully Supported (`"How many employees does Nexa AI have?"`)**: Answers _"over 85 employees"_ directly from the context, returning `issup = "fully_supported"` with matching evidence.
  - **Partially Supported (`"Describe Nexa AI company culture"`)**: The LLM combines context facts with extra unstated details from its own phrasing, which the Support Node flags as `issup = "partially_supported"`.
  - **No Support (`"Does Nexa AI have a free trial? If yes, how many days?"`)**: Because the documents do not mention a free trial, the LLM guesses from parametric priors (_"14 days free trial"_), and the Support Node catches the hallucination with `evidence = []` and `issup = "no_support"`.

![Figure 18: Hallucination Detection Support Flow Infographic](images/hallucination_detection_support_flow_infographic.png)
_Step 4 Support Node classifying answers into `fully_supported`, `partially_supported`, or `no_support`._

### Code Walkthrough: Hallucination Detection (Support Node) (`self_rag_step4.ipynb`)

The notebook [`self_rag_step4.ipynb`](self_rag_step4.ipynb) adds `is_sup` to classify generated answers as `fully_supported`, `partially_supported`, or `no_support`.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `retrieval_query` (when query rewriting is active), `need_retrieval`, `docs`, and `relevant_docs`.
- Adds reflection state fields (`context`, `answer`, `issup`, `evidence`, `retries`, `isuse`, `use_reason`, `rewrite_tries`) as later Self-RAG stages are enabled.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON with key: should_retrieve (boolean).\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts from company documents.\n"
            "- should_retrieve=False for general explanations/definitions.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: State):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}

def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only your general knowledge.\n"
            "If it requires specific company info, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    return {"answer": out.content}
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance at a TOPIC level.\n"
            "Return JSON matching the schema.\n\n"
            "A document is relevant if it discusses the same entity or topic area as the question.\n"
            "It does NOT need to contain the exact answer.\n\n"
            "Examples:\n"
            "- HR policies are relevant to questions about notice period, probation, termination, benefits.\n"
            "- Pricing documents are relevant to questions about refunds, trials, billing terms.\n"
            "- Company profile is relevant to questions about leadership, culture, size, or strategy.\n\n"
            "Do NOT decide whether the document fully answers the question.\n"
            "That will be checked later by IsSUP.\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for doc in state.get("docs", []):
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content,
            )
        )
        if decision.is_relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}

def route_after_relevance(state: State) -> Literal["generate_from_context", "no_answer_found"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_answer_found"
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business rag chatbot.\n\n"
            "You will receive a CONTEXT block from internal company documents.\n"
            "Task:\n"
            "Answer the question based on the context"
            "Dont mention that you are getting a context in your answer"
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

def generate_from_context(state: State):
    context = "\n\n---\n\n".join([d.page_content for d in state.get("relevant_docs", [])]).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(
        rag_generation_prompt.format_messages(question=state["question"], context=context)
    )
    return {"answer": out.content, "context": context}

def no_answer_found(state: State):
    return {"answer": "No answer found.", "context": ""}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define hallucination check schema (IsSUPDecision) and support evaluation node

```python
# Define hallucination check schema (IsSUPDecision) and support evaluation node
class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)

issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, generous, robust, designed to,\n"
            "  supports professional development, best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling policies 'culture', saying leave is 'generous',\n"
            "  or inferring outcomes like 'supports professional development').\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

issup_llm = llm.with_structured_output(IsSUPDecision)

def is_sup(state: State):
    decision: IsSUPDecision = issup_llm.invoke(
        issup_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {"issup": decision.issup, "evidence": decision.evidence}
```

- Defines `IsSUPDecision` (`issup`: `fully_supported`, `partially_supported`, or `no_support`; `evidence`: supporting facts) and the verification prompt.
- Evaluates `answer` against `context` to detect hallucinations or unsupported claims.

#### Step 13: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found", no_answer_found)

g.add_node("is_sup", is_sup)

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)

g.add_edge("generate_direct", END)

g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {"generate_from_context": "generate_from_context", "no_answer_found": "no_answer_found"},
)

# If no answer found, end
g.add_edge("no_answer_found", END)

# If generated from context, verify with IsSUP loop
g.add_edge("generate_from_context", "is_sup")
g.add_edge("is_sup", END)

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 19: Compiled Step 4 Self-RAG graph (`generate_from_context -> is_sup`) rendered inside `self_rag_step4.ipynb`.](images/self_rag_step4_graph.png)
_Compiled Step 4 Self-RAG graph (`generate_from_context -> is_sup`) rendered inside `self_rag_step4.ipynb`._

#### Step 14: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
        {
            "question": 'Do NexaAI plans include a free trial? If yes, how many days?',
            "docs": [],
            "relevant_docs": [],
            "context": "",
            "answer": "",
            "issup": "",
            "evidence": [],
        },
    )

print("need_retrieval:", result.get("need_retrieval"))
print("#docs:", len(result.get("docs", [])))
print("#relevant_docs:", len(result.get("relevant_docs", [])))
print("issup:", result.get("issup"))
print("evidence:", result.get("evidence"))
print("answer:", result.get("answer"))
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 15: Sample test queries for verifying Self-RAG branches

```python
# Sample test queries for verifying Self-RAG branches
# How many employees does NexaAI have?
# Describe NexaAI’s company culture.
# Do NexaAI plans include a free trial? If yes, how many days?
```

- Sample test queries for verifying Self-RAG branches.

## Step 5: Implementing the Revised Answer Loop

The Revised Answer Loop is an iterative process used in the Self-RAG architecture to correct answers that are detected as partially supported or unsupported by the context.

### How the Revised Answer Loop Works

- **Revision Trigger**: If the Support Node identifies that an answer contains fabrications or is not grounded in the retrieved documents, the system routes the flow to a dedicated Revised Answer Node (`revise_answer`).
- **Strict Revision Prompt**: The revised answer node uses an LLM prompted as a strict reviser. Its task is to rewrite the existing answer so that every fact presented is directly sourced from the provided context, eliminating external information or fabrications.
- **Feedback Loop**: Once the answer is revised, it is sent back through the Support Node to be re-evaluated. This creates a cycle that continues until the answer reaches a `"fully_supported"` state.
- **Loop Termination**: To prevent an infinite loop, the system implements a `max_retries` mechanism. If the system fails to achieve a fully supported answer after a set number of attempts (e.g., 5–10 times), it breaks the loop and finalizes the output cleanly.

![Figure 20: Step 5 Revised Answer Loop Infographic](images/step5_revised_answer_loop_infographic.png)
_Step 5 strict answer-revision loop with `max_retries` termination guard._

### Code Walkthrough: Strict Answer Revision Loop (`self_rag_step5.ipynb`)

The notebook [`self_rag_step5.ipynb`](self_rag_step5.ipynb) adds `accept_answer` and the `revise_answer -> is_sup` loop with a `max_retries` guard.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

    # ✅ NEW
    retries: int
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `retrieval_query` (when query rewriting is active), `need_retrieval`, `docs`, and `relevant_docs`.
- Adds reflection state fields (`context`, `answer`, `issup`, `evidence`, `retries`, `isuse`, `use_reason`, `rewrite_tries`) as later Self-RAG stages are enabled.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON with key: should_retrieve (boolean).\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts from company documents.\n"
            "- should_retrieve=False for general explanations/definitions.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: State):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}

def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only your general knowledge.\n"
            "If it requires specific company info, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    return {"answer": out.content}
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance at a TOPIC level.\n"
            "Return JSON matching the schema.\n\n"
            "A document is relevant if it discusses the same entity or topic area as the question.\n"
            "It does NOT need to contain the exact answer.\n\n"
            "Examples:\n"
            "- HR policies are relevant to questions about notice period, probation, termination, benefits.\n"
            "- Pricing documents are relevant to questions about refunds, trials, billing terms.\n"
            "- Company profile is relevant to questions about leadership, culture, size, or strategy.\n\n"
            "Do NOT decide whether the document fully answers the question.\n"
            "That will be checked later by IsSUP.\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for doc in state.get("docs", []):
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content,
            )
        )
        if decision.is_relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}

def route_after_relevance(state: State) -> Literal["generate_from_context", "no_answer_found"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_answer_found"
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business rag chatbot.\n\n"
            "You will receive a CONTEXT block from internal company documents.\n"
            "Task:\n"
            "Answer the question based on the context"
            "Dont mention that you are getting a context in your answer"
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

def generate_from_context(state: State):
    context = "\n\n---\n\n".join([d.page_content for d in state.get("relevant_docs", [])]).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(
        rag_generation_prompt.format_messages(question=state["question"], context=context)
    )
    return {"answer": out.content, "context": context}

def no_answer_found(state: State):
    return {"answer": "No answer found.", "context": ""}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define hallucination check schema (IsSUPDecision) and support evaluation node

```python
# Define hallucination check schema (IsSUPDecision) and support evaluation node
class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)

issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, generous, robust, designed to,\n"
            "  supports professional development, best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling policies 'culture', saying leave is 'generous',\n"
            "  or inferring outcomes like 'supports professional development').\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

issup_llm = llm.with_structured_output(IsSUPDecision)

def is_sup(state: State):
    decision: IsSUPDecision = issup_llm.invoke(
        issup_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {"issup": decision.issup, "evidence": decision.evidence}

MAX_RETRIES = 10

def route_after_issup(state: State) -> Literal["accept_answer", "revise_answer"]:
    # accept if fully supported
    if state.get("issup") == "fully_supported":
        return "accept_answer"

    # stop if we've already tried enough
    if state.get("retries", 0) >= MAX_RETRIES:
        return "accept_answer"   # or return a "give_up" node if you want

    # otherwise revise again
    return "revise_answer"
```

- Defines `IsSUPDecision` (`issup`: `fully_supported`, `partially_supported`, or `no_support`; `evidence`: supporting facts) and the verification prompt.
- Evaluates `answer` against `context` to detect hallucinations or unsupported claims.

#### Step 13: Define accept_answer pass-through node and post-support routing logic

```python
# Define accept_answer pass-through node and post-support routing logic
def accept_answer(state: State):
    return {}  # keep answer as-is
```

- Defines `accept_answer` pass-through and conditional post-support routing (`fully_supported` -> accept, else -> `revise_answer` up to `max_retries`).

#### Step 14: Define strict answer-revision prompt and revise_answer node

```python
# Define strict answer-revision prompt and revise_answer node
revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "You must output based on the following format:\n\n"
            "FORMAT (quote-only answer):\n"
            "- <direct quote from the CONTEXT>\n"
            "- <direct quote from the CONTEXT>\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', 'not provided', etc.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}"
        ),
    ]
)

def revise_answer(state: State):
    out = llm.invoke(
        revise_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {
        "answer": out.content,
        "retries": state.get("retries", 0) + 1,  # ✅ increment
    }
```

- Uses a strict `revise_prompt` to strip unsupported claims from `answer` so every statement stays strictly grounded in `context`.
- Increments `retries` before looping back to `is_sup` for re-verification.

#### Step 15: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found", no_answer_found)

g.add_node("is_sup", is_sup)

# ✅ NEW nodes
g.add_node("accept_answer", accept_answer)
g.add_node("revise_answer", revise_answer)

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)

g.add_edge("generate_direct", END)

g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {"generate_from_context": "generate_from_context", "no_answer_found": "no_answer_found"},
)

# If no answer found, end
g.add_edge("no_answer_found", END)

g.add_edge("generate_from_context", "is_sup")

g.add_conditional_edges(
    "is_sup",
    route_after_issup,  # fully_supported -> accept_answer else revise_answer
    {"accept_answer": "accept_answer", "revise_answer": "revise_answer"},
)

g.add_edge("revise_answer", "is_sup")  # 🔁 loop back to verify
g.add_edge("accept_answer", END)

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 21: Compiled Step 5 Self-RAG graph (`is_sup -> accept_answer / revise_answer` loop) rendered inside `self_rag_step5.ipynb`.](images/self_rag_step5_graph.png)
_Compiled Step 5 Self-RAG graph (`is_sup -> accept_answer / revise_answer` loop) rendered inside `self_rag_step5.ipynb`._

#### Step 16: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
result = app.invoke(
    {
        "question": "Describe NexaAI’s company culture.",
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "issup": "",
        "evidence": [],
        "retries": 0,
    },
    config={"recursion_limit": 80},  # ✅ bump limit
)

print("need_retrieval:", result.get("need_retrieval"))
print("#docs:", len(result.get("docs", [])))
print("#relevant_docs:", len(result.get("relevant_docs", [])))
print("issup:", result.get("issup"))
print("evidence:", result.get("evidence"))
print("answer:", result.get("answer"))
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

#### Step 17: Sample test queries for verifying Self-RAG branches

```python
# Sample test queries for verifying Self-RAG branches
# How many employees does NexaAI have?
# Describe NexaAI’s company culture.
# Do NexaAI plans include a free trial? If yes, how many days?
```

- Sample test queries for verifying Self-RAG branches.

#### Step 18: Print total revision retry count

```python
# Print total revision retry count
print(result.get("retries"))
```

- Prints the number of `revise_answer` loop iterations executed.

#### Step 19: Print filtered relevant document chunks

```python
# Print filtered relevant document chunks
for doc in result['relevant_docs']:
    print(doc.page_content)
```

- Iterates through `result['relevant_docs']` and prints each filtered relevant chunk.

## Step 6: Testing Answer Usefulness & Query Rewriting

The final step in the Self-RAG architecture ensures the generated answer is genuinely helpful for the user's specific request. If the response is deemed unhelpful, the system intelligently iterates by rewriting the query.

### How Usefulness Testing & Query Rewriting Works

- **Usefulness Assessment Node (`is_use`)**: An LLM evaluates whether the generated answer effectively justifies and addresses the user's initial question. It returns a verdict of `useful` or `not_useful`, along with a short `reason` for its decision.
- **Query Rewrite Mechanism (`rewrite_question`)**: If the answer is marked as `not_useful`, the system enters a query-rewriting phase. The LLM acts as an optimizer, taking the original question and the previously generated (unsatisfactory) answer to create an optimized `retrieval_query`.
- **Optimized Retrieval**: This new query is designed to better align with the available internal company documents, enhancing the precision of the next retrieval attempt.
- **Feedback Loop**: The system resets the process using this new query, looping back to the retrieval stage to fetch more relevant information until a useful response is generated or a maximum retry count (`rewrite_tries`) is reached.

![Figure 22: Step 6 Answer Usefulness Workflow](images/step6_answer_usefulness_workflow.png)
_Step 6 usefulness assessment (`is_use`) and `rewrite_question` feedback loop._

### Code Walkthrough: Answer Usefulness Verification (`self_rag_step6.ipynb`)

The notebook [`self_rag_step6.ipynb`](self_rag_step6.ipynb) adds `is_use` after `accept_answer` to verify whether the grounded reply truly answers the user's question.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

    retries: int

    # ✅ NEW: usefulness check
    isuse: Literal["useful", "not_useful"]
    use_reason: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `retrieval_query` (when query rewriting is active), `need_retrieval`, `docs`, and `relevant_docs`.
- Adds reflection state fields (`context`, `answer`, `issup`, `evidence`, `retries`, `isuse`, `use_reason`, `rewrite_tries`) as later Self-RAG stages are enabled.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON with key: should_retrieve (boolean).\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts from company documents.\n"
            "- should_retrieve=False for general explanations/definitions.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: State):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}

def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only your general knowledge.\n"
            "If it requires specific company info, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    return {"answer": out.content}
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    return {"docs": retriever.invoke(state["question"])}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance at a TOPIC level.\n"
            "Return JSON matching the schema.\n\n"
            "A document is relevant if it discusses the same entity or topic area as the question.\n"
            "It does NOT need to contain the exact answer.\n\n"
            "Examples:\n"
            "- HR policies are relevant to questions about notice period, probation, termination, benefits.\n"
            "- Pricing documents are relevant to questions about refunds, trials, billing terms.\n"
            "- Company profile is relevant to questions about leadership, culture, size, or strategy.\n\n"
            "Do NOT decide whether the document fully answers the question.\n"
            "That will be checked later by IsSUP.\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for doc in state.get("docs", []):
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content,
            )
        )
        if decision.is_relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}

def route_after_relevance(state: State) -> Literal["generate_from_context", "no_answer_found"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_answer_found"
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business rag chatbot.\n\n"
            "You will receive a CONTEXT block from internal company documents.\n"
            "Task:\n"
            "Answer the question based on the context"
            "Dont mention that you are getting a context in your answer"
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

def generate_from_context(state: State):
    context = "\n\n---\n\n".join([d.page_content for d in state.get("relevant_docs", [])]).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(
        rag_generation_prompt.format_messages(question=state["question"], context=context)
    )
    return {"answer": out.content, "context": context}

def no_answer_found(state: State):
    return {"answer": "No answer found.", "context": ""}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define hallucination check schema (IsSUPDecision) and support evaluation node

```python
# Define hallucination check schema (IsSUPDecision) and support evaluation node
class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)

issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, generous, robust, designed to,\n"
            "  supports professional development, best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling policies 'culture', saying leave is 'generous',\n"
            "  or inferring outcomes like 'supports professional development').\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

issup_llm = llm.with_structured_output(IsSUPDecision)

def is_sup(state: State):
    decision: IsSUPDecision = issup_llm.invoke(
        issup_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {"issup": decision.issup, "evidence": decision.evidence}

MAX_RETRIES = 10

def route_after_issup(state: State) -> Literal["accept_answer", "revise_answer"]:
    # fully supported -> move forward to IsUSE (via "accept_answer" label)
    if state.get("issup") == "fully_supported":
        return "accept_answer"

    if state.get("retries", 0) >= MAX_RETRIES:
        return "accept_answer"  # will go to is_use, then likely not_useful -> no_answer_found

    return "revise_answer"
```

- Defines `IsSUPDecision` (`issup`: `fully_supported`, `partially_supported`, or `no_support`; `evidence`: supporting facts) and the verification prompt.
- Evaluates `answer` against `context` to detect hallucinations or unsupported claims.

#### Step 13: Define accept_answer pass-through node and post-support routing logic

```python
# Define accept_answer pass-through node and post-support routing logic
def accept_answer(state: State):
    return {}  # keep answer as-is
```

- Defines `accept_answer` pass-through and conditional post-support routing (`fully_supported` -> accept, else -> `revise_answer` up to `max_retries`).

#### Step 14: Define strict answer-revision prompt and revise_answer node

```python
# Define strict answer-revision prompt and revise_answer node
revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "You must output based on the following format:\n\n"
            "FORMAT (quote-only answer):\n"
            "- <direct quote from the CONTEXT>\n"
            "- <direct quote from the CONTEXT>\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', 'not provided', etc.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}"
        ),
    ]
)

def revise_answer(state: State):
    out = llm.invoke(
        revise_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {
        "answer": out.content,
        "retries": state.get("retries", 0) + 1,  # ✅ increment
    }
```

- Uses a strict `revise_prompt` to strip unsupported claims from `answer` so every statement stays strictly grounded in `context`.
- Increments `retries` before looping back to `is_sup` for re-verification.

#### Step 15: Define answer usefulness schema (IsUSEDecision) and usefulness evaluation node

```python
# Define answer usefulness schema (IsUSEDecision) and usefulness evaluation node
class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="Short reason in 1 line.")

isuse_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
            "Goal:\n"
            "- Decide if the answer actually addresses what the user asked.\n\n"
            "Return JSON with keys: isuse, reason.\n"
            "isuse must be one of: useful, not_useful.\n\n"
            "Rules:\n"
            "- useful: The answer directly answers the question or provides the requested specific info.\n"
            "- not_useful: The answer is generic, off-topic, or only gives related background without answering.\n"
            "- Do NOT use outside knowledge.\n"
            "- Do NOT re-check grounding (IsSUP already did that). Only check: 'Did we answer the question?'\n"
            "- Keep reason to 1 short line."
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}"
        ),
    ]
)

isuse_llm = llm.with_structured_output(IsUSEDecision)

def is_use(state: State):
    decision: IsUSEDecision = isuse_llm.invoke(
        isuse_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
        )
    )
    return {"isuse": decision.isuse, "use_reason": decision.reason}

def route_after_isuse(state: State) -> Literal["END", "no_answer_found"]:
    if state.get("isuse") == "useful":
        return "END"
    return "no_answer_found"
```

- Defines `IsUSEDecision` (`isuse`: `useful` or `not_useful`; `reason`: 1-line explanation).
- Checks whether the grounded `answer` actually resolves the user's original `question`.

#### Step 16: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found", no_answer_found)

# IsSUP + revise loop
g.add_node("is_sup", is_sup)
g.add_node("revise_answer", revise_answer)

# ✅ NEW: IsUSE + finalize
g.add_node("is_use", is_use)

g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)

g.add_edge("generate_direct", END)

g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "no_answer_found": "no_answer_found",
    },
)

# If no answer found, end
g.add_edge("no_answer_found", END)

g.add_edge("generate_from_context", "is_sup")

g.add_conditional_edges(
    "is_sup",
    route_after_issup,
    {
        "accept_answer": "is_use",      # ✅ fully_supported goes to IsUSE
        "revise_answer": "revise_answer",
    },
)

# revise then re-check support
g.add_edge("revise_answer", "is_sup")  # 🔁 loop back to IsSUP

g.add_conditional_edges(
    "is_use",
    route_after_isuse,
    {
        "END": END,
        "no_answer_found": "no_answer_found",
    },
)

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 23: Compiled Step 6 Self-RAG graph (`accept_answer -> is_use`) rendered inside `self_rag_step6.ipynb`.](images/self_rag_step6_graph.png)
_Compiled Step 6 Self-RAG graph (`accept_answer -> is_use`) rendered inside `self_rag_step6.ipynb`._

#### Step 17: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
initial_state = {
    "question": "What is refund policy of NexaAI",
    "docs": [],
    "relevant_docs": [],
    "context": "",
    "answer": "",
    "issup": "",
    "evidence": [],
    "retries": 0,
}

result = app.invoke(
    initial_state,
    config={"recursion_limit": 80},  # allow revise → verify loops
)

print("\n===== RAG EXECUTION RESULT =====\n")

print("Question:", initial_state["question"])
print("Need Retrieval:", result.get("need_retrieval"))

print("\nRetrieval:")
print("  Total retrieved docs:", len(result.get("docs", [])))
print("  Relevant docs:", len(result.get("relevant_docs", [])))

print("\nVerification (IsSUP):")
print("  issup:", result.get("issup"))
print("  evidence:")
for e in result.get("evidence", []):
    print("   -", e)

print("Final Answer:", result.get("answer"))
print("Usefulness Status - ", result.get("isuse"))
print("Usefulness Reason ", result.get("use_reason"))

print("\nRetries used:", result.get("retries", 0))
print("\n===============================\n")
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

### Code Walkthrough: Complete Self-RAG with Query Rewriting Loop (`self_rag_step7.ipynb`)

The final notebook [`self_rag_step7.ipynb`](self_rag_step7.ipynb) connects `not_useful` responses to `rewrite_question -> retrieve` (bounded by `rewrite_tries`) to complete the full Self-RAG pipeline.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, rate limiter, and LLM libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using ChatOpenAI / OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter

from langgraph.graph import StateGraph, START, END
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three NexaAI PDF documents (policies, profile, products)

```python
# Load the three NexaAI PDF documents (policies, profile, products)
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

- Loads all pages from the three NexaAI company PDFs (`Company_Policies.pdf`, `Company_Profile.pdf`, and `Product_and_Pricing.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into 600-character overlapping chunks

```python
# Split loaded PDFs into 600-character overlapping chunks
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)
```

- Splits the loaded NexaAI PDFs into 600-character chunks with 150-character overlap.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS store, and create retriever
# If using OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# If using GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# If running locally (free, zero API rate limits)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_dir = Path("./faiss_index")
if index_dir.exists():
    vector_store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_dir))
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (keeping `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, saves the FAISS index locally, and wraps it as a top-4 `retriever`.

#### Step 5: Initialize the chat model (OpenAI or Gemini) with rate limiting

```python
# Initialize the chat model (OpenAI or Gemini) with rate limiting
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize rate limiter and ChatGoogleGenerativeAI (12 RPM, safely under 15 RPM Free Tier limit)
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)
```

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely within the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State TypedDict schema for the Self-RAG workflow

```python
# Define LangGraph State TypedDict schema for the Self-RAG workflow
class State(TypedDict):
    question: str

    # ✅ NEW: what we actually send to vector retriever
    retrieval_query: str
    rewrite_tries: int

    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

    retries: int

    isuse: Literal["useful", "not_useful"]
    use_reason: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, `retrieval_query` (when query rewriting is active), `need_retrieval`, `docs`, and `relevant_docs`.
- Adds reflection state fields (`context`, `answer`, `issup`, `evidence`, `retries`, `isuse`, `use_reason`, `rewrite_tries`) as later Self-RAG stages are enabled.

#### Step 7: Define retrieval decision schema, prompt, and decide_retrieval node

```python
# Define retrieval decision schema, prompt, and decide_retrieval node
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON with key: should_retrieve (boolean).\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts from company documents.\n"
            "- should_retrieve=False for general explanations/definitions.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: State):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}

def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"
```

- Defines the `RetrieveDecision` Pydantic schema (`should_retrieve: bool`) and decision prompt.
- Invokes the structured LLM on `state["question"]` to set `need_retrieval` (`True` for NexaAI facts, `False` for general knowledge).

#### Step 8: Define direct answer prompt and generate_direct node (no retrieval)

```python
# Define direct answer prompt and generate_direct node (no retrieval)
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only your general knowledge.\n"
            "If it requires specific company info, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: State):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    return {"answer": out.content}
```

- Generates an answer directly from the LLM's general parametric knowledge (`generate_direct`) when retrieval is unnecessary.

#### Step 9: Define retrieve node to fetch top-4 chunks from FAISS

```python
# Define retrieve node to fetch top-4 chunks from FAISS
def retrieve(state: State):
    q = state.get("retrieval_query") or state["question"]
    return {"docs": retriever.invoke(q)}
```

- Queries the FAISS `retriever` (using `retrieval_query` when present, or `question`) and stores the top-4 chunks in `docs`.

#### Step 10: Define document relevance filter schema, prompt, and is_relevant node

```python
# Define document relevance filter schema, prompt, and is_relevant node
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance at a TOPIC level.\n"
            "Return JSON matching the schema.\n\n"
            "A document is relevant if it discusses the same entity or topic area as the question.\n"
            "It does NOT need to contain the exact answer.\n\n"
            "Examples:\n"
            "- HR policies are relevant to questions about notice period, probation, termination, benefits.\n"
            "- Pricing documents are relevant to questions about refunds, trials, billing terms.\n"
            "- Company profile is relevant to questions about leadership, culture, size, or strategy.\n\n"
            "Do NOT decide whether the document fully answers the question.\n"
            "That will be checked later by IsSUP.\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

relevance_llm = llm.with_structured_output(RelevanceDecision)

def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for doc in state.get("docs", []):
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["question"],
                document=doc.page_content,
            )
        )
        if decision.is_relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}

def route_after_relevance(state: State) -> Literal["generate_from_context", "no_answer_found"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_answer_found"
```

- Defines `RelevanceDecision` (`is_relevant: bool`) and a strict judge prompt.
- Loops over every chunk in `docs` and keeps only chunks marked relevant inside `state["relevant_docs"]`.

#### Step 11: Define grounded RAG prompt and generate_from_context node

```python
# Define grounded RAG prompt and generate_from_context node
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business rag chatbot.\n\n"
            "You will receive a CONTEXT block from internal company documents.\n"
            "Task:\n"
            "Answer the question based on the context"
            "Dont mention that you are getting a context in your answer"
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

def generate_from_context(state: State):
    context = "\n\n---\n\n".join([d.page_content for d in state.get("relevant_docs", [])]).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(
        rag_generation_prompt.format_messages(question=state["question"], context=context)
    )
    return {"answer": out.content, "context": context}

def no_answer_found(state: State):
    return {"answer": "No answer found.", "context": ""}
```

- Joins `relevant_docs` into `context` and invokes `rag_generation_prompt` to produce a context-grounded `answer`.

#### Step 12: Define hallucination check schema (IsSUPDecision) and support evaluation node

```python
# Define hallucination check schema (IsSUPDecision) and support evaluation node
class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)

issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, generous, robust, designed to,\n"
            "  supports professional development, best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling policies 'culture', saying leave is 'generous',\n"
            "  or inferring outcomes like 'supports professional development').\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

issup_llm = llm.with_structured_output(IsSUPDecision)

def is_sup(state: State):
    decision: IsSUPDecision = issup_llm.invoke(
        issup_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {"issup": decision.issup, "evidence": decision.evidence}

MAX_RETRIES = 10

def route_after_issup(state: State) -> Literal["accept_answer", "revise_answer"]:
    # fully supported -> move forward to IsUSE (via "accept_answer" label)
    if state.get("issup") == "fully_supported":
        return "accept_answer"

    if state.get("retries", 0) >= MAX_RETRIES:
        return "accept_answer"  # will go to is_use, then likely not_useful -> no_answer_found

    return "revise_answer"
```

- Defines `IsSUPDecision` (`issup`: `fully_supported`, `partially_supported`, or `no_support`; `evidence`: supporting facts) and the verification prompt.
- Evaluates `answer` against `context` to detect hallucinations or unsupported claims.

#### Step 13: Define accept_answer pass-through node and post-support routing logic

```python
# Define accept_answer pass-through node and post-support routing logic
def accept_answer(state: State):
    return {}  # keep answer as-is
```

- Defines `accept_answer` pass-through and conditional post-support routing (`fully_supported` -> accept, else -> `revise_answer` up to `max_retries`).

#### Step 14: Define strict answer-revision prompt and revise_answer node

```python
# Define strict answer-revision prompt and revise_answer node
revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "You must output based on the following format:\n\n"
            "FORMAT (quote-only answer):\n"
            "- <direct quote from the CONTEXT>\n"
            "- <direct quote from the CONTEXT>\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', 'not provided', etc.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}"
        ),
    ]
)

def revise_answer(state: State):
    out = llm.invoke(
        revise_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {
        "answer": out.content,
        "retries": state.get("retries", 0) + 1,  # ✅ increment
    }
```

- Uses a strict `revise_prompt` to strip unsupported claims from `answer` so every statement stays strictly grounded in `context`.
- Increments `retries` before looping back to `is_sup` for re-verification.

#### Step 15: Define answer usefulness schema (IsUSEDecision) and usefulness evaluation node

```python
# Define answer usefulness schema (IsUSEDecision) and usefulness evaluation node
class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="Short reason in 1 line.")

isuse_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
            "Goal:\n"
            "- Decide if the answer actually addresses what the user asked.\n\n"
            "Return JSON with keys: isuse, reason.\n"
            "isuse must be one of: useful, not_useful.\n\n"
            "Rules:\n"
            "- useful: The answer directly answers the question or provides the requested specific info.\n"
            "- not_useful: The answer is generic, off-topic, or only gives related background without answering.\n"
            "- Do NOT use outside knowledge.\n"
            "- Do NOT re-check grounding (IsSUP already did that). Only check: 'Did we answer the question?'\n"
            "- Keep reason to 1 short line."
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}"
        ),
    ]
)

isuse_llm = llm.with_structured_output(IsUSEDecision)

def is_use(state: State):
    decision: IsUSEDecision = isuse_llm.invoke(
        isuse_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
        )
    )
    return {"isuse": decision.isuse, "use_reason": decision.reason}

MAX_REWRITE_TRIES = 3  # tune (2–4 is usually fine)

def route_after_isuse(state: State) -> Literal["END", "rewrite_question", "no_answer_found"]:
    if state.get("isuse") == "useful":
        return "END"

    if state.get("rewrite_tries", 0) >= MAX_REWRITE_TRIES:
        return "no_answer_found"

    return "rewrite_question"
```

- Defines `IsUSEDecision` (`isuse`: `useful` or `not_useful`; `reason`: 1-line explanation).
- Checks whether the grounded `answer` actually resolves the user's original `question`.

#### Step 16: Define query-rewriting schema and rewrite_question node for failed usefulness checks

```python
# Define query-rewriting schema and rewrite_question node for failed usefulness checks
class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ...,
        description="Rewritten query optimized for vector retrieval against internal company PDFs."
    )

rewrite_for_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's QUESTION into a query optimized for vector retrieval over INTERNAL company PDFs.\n\n"
            "Rules:\n"
            "- Keep it short (6–16 words).\n"
            "- Preserve key entities (e.g., NexaAI, plan names).\n"
            "- Add 2–5 high-signal keywords that likely appear in policy/pricing docs.\n"
            "- Remove filler words.\n"
            "- Do NOT answer the question.\n"
            "- Output JSON with key: retrieval_query\n\n"
            "Examples:\n"
            "Q: 'Do NexaAI plans include a free trial?'\n"
            "-> {{'retrieval_query': 'NexaAI free trial duration trial period plans'}}\n\n"
            "Q: 'What is NexaAI refund policy?'\n"
            "-> {{'retrieval_query': 'NexaAI refund policy cancellation refund timeline charges'}}"
        ),
        (
            "human",
            "QUESTION:\n{question}\n\n"
            "Previous retrieval query:\n{retrieval_query}\n\n"
            "Answer (if any):\n{answer}"
        ),
    ]
)

rewrite_llm = llm.with_structured_output(RewriteDecision)

def rewrite_question(state: State):
    decision: RewriteDecision = rewrite_llm.invoke(
        rewrite_for_retrieval_prompt.format_messages(
            question=state["question"],
            retrieval_query=state.get("retrieval_query", ""),
            answer=state.get("answer", ""),
        )
    )

    return {
        "retrieval_query": decision.retrieval_query,
        "rewrite_tries": state.get("rewrite_tries", 0) + 1,
        # ✅ optional: reset these so next pass is clean
        "docs": [],
        "relevant_docs": [],
        "context": "",
    }
```

- Defines `RewriteDecision` (`retrieval_query: str`) to optimize failed queries with 2–5 high-signal keywords for internal PDF retrieval.
- Increments `rewrite_tries` and loops back to `retrieve` when `isuse == "not_useful"`.

#### Step 17: Build, connect, and compile the Self-RAG LangGraph workflow

```python
# Build, connect, and compile the Self-RAG LangGraph workflow
g = StateGraph(State)

# Nodes
g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found", no_answer_found)

# IsSUP + revise loop
g.add_node("is_sup", is_sup)
g.add_node("revise_answer", revise_answer)

# IsUSE
g.add_node("is_use", is_use)

# ✅ NEW: rewrite question for better retrieval
g.add_node("rewrite_question", rewrite_question)

# Edges
g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)

g.add_edge("generate_direct", END)

# Retrieve -> relevance -> (generate | no_answer_found)
g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "no_answer_found": "no_answer_found",
    },
)

g.add_edge("no_answer_found", END)

# Generate -> IsSUP -> (IsUSE | revise) loop
g.add_edge("generate_from_context", "is_sup")

g.add_conditional_edges(
    "is_sup",
    route_after_issup,
    {
        "accept_answer": "is_use",      # fully_supported (or max retries) -> go to IsUSE
        "revise_answer": "revise_answer",
    },
)

g.add_edge("revise_answer", "is_sup")  # 🔁 loop back to IsSUP

# IsUSE routing
#   - useful -> END
#   - not_useful -> rewrite_question -> retrieve (try again)
#   - give up -> no_answer_found -> END
g.add_conditional_edges(
    "is_use",
    route_after_isuse,
    {
        "END": END,
        "rewrite_question": "rewrite_question",
        "no_answer_found": "no_answer_found",
    },
)

# rewrite -> retrieve -> relevance -> ...
g.add_edge("rewrite_question", "retrieve")

app = g.compile()
app
```

- Registers all Self-RAG nodes on `StateGraph(State)` and wires all conditional reflection edges and loops.
- Compiles `app` and renders the compiled LangGraph workflow diagram.

![Figure 24: Complete compiled Self-RAG LangGraph workflow rendered inside `self_rag_step7.ipynb`.](images/self_rag_step7_graph.png)
_Complete compiled Self-RAG LangGraph workflow rendered inside `self_rag_step7.ipynb`._

#### Step 18: Run the compiled Self-RAG workflow on a test query

```python
# Run the compiled Self-RAG workflow on a test query
initial_state = {
    "question": "Describe NexaAI’s company culture.",
    "retrieval_query": "What is the refund policy of NexaAI",  # ✅ important
    "rewrite_tries": 0,                                        # ✅ important
    "docs": [],
    "relevant_docs": [],
    "context": "",
    "answer": "",
    "issup": "",
    "evidence": [],
    "retries": 0,
    "isuse": "not_useful",
    "use_reason": "",
}

result = app.invoke(
    initial_state,
    config={"recursion_limit": 80},  # allow revise → verify loops
)

# Debug / inspection output (clean + complete)
print("\n===== RAG EXECUTION RESULT =====\n")

print("Question:", initial_state.get("question"))
print("Need Retrieval:", result.get("need_retrieval"))

# If you added these counters/fields in your State:
print("Rewrite tries (retrieval):", result.get("rewrite_tries", 0))
print("Support revise tries:", result.get("retries", 0))

print("\nRetrieval:")
print("  Total retrieved docs:", len(result.get("docs", []) or []))
print("  Relevant docs:", len(result.get("relevant_docs", []) or []))

# Optional: show sources/pages for relevant docs
relevant_docs = result.get("relevant_docs", []) or []
if relevant_docs:
    print("\nRelevant docs (source/page):")
    for i, d in enumerate(relevant_docs, 1):
        src = (d.metadata or {}).get("source", "unknown")
        page = (d.metadata or {}).get("page", None)
        title = (d.metadata or {}).get("title", "")
        extra = f", title={title}" if title else ""
        if page is not None:
            print(f"  {i}. source={src}, page={page}{extra}")
        else:
            print(f"  {i}. source={src}{extra}")

print("\nVerification (IsSUP):")
print("  issup:", result.get("issup"))
evidence = result.get("evidence", []) or []
if evidence:
    print("  evidence:")
    for e in evidence:
        print("   -", e)
else:
    print("  evidence: (none)")

print("\nUsefulness (IsUSE):")
print("  isuse:", result.get("isuse"))
print("  reason:", result.get("use_reason", ""))

print("\nFinal Answer:")
print(result.get("answer"))

print("\n===============================\n")
```

- Runs the compiled Self-RAG graph on a test query and inspects routing flags, support/usefulness verdicts, and the final `answer`.

## Conclusion & Final Summary

This tutorial provides a comprehensive guide on building Self-RAG (Self-Reflective Retrieval-Augmented Generation) using LangGraph to overcome the core limitations of traditional RAG systems.

### Key Takeaways

- **Addressing Traditional RAG Flaws**: The architecture effectively solves issues like indiscriminate retrieval, blind trust in documents, and a lack of answer verification.
- **The Four Key Questions**: Self-RAG operates by constantly reflecting on four critical aspects: whether retrieval is needed, whether documents are relevant, if the answer is grounded (supporting evidence), and whether the final response is useful.
- **Step-by-Step Implementation**: The tutorial builds the system organically, adding nodes for retrieval decision-making, document filtering, grounded generation, hallucination detection, revised answering, and query rewriting.
- **Actionable Outcome**: By implementing these self-reflective loops, the system ensures that AI responses are not only accurate but also strictly aligned with the provided internal knowledge, significantly reducing fabrications.
