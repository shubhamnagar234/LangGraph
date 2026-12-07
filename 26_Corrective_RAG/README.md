# Advanced RAG: How Corrective RAG (CRAG) Solves Traditional RAG Problems

## Overview

Traditional RAG systems often suffer from "blind trust," where they generate answers based on irrelevant retrieved documents, leading to hallucinations. In this tutorial, we explore **Corrective RAG (CRAG)**, a robust architecture that evaluates the quality of retrieval before generating a response.

We walk through the first principles of CRAG, moving from a traditional RAG setup to a complete system featuring Retrieval Evaluation, Knowledge Refinement, and Web Search integration using tools like Tavily. Whether the retrieval is correct, ambiguous, or incorrect, you'll learn how to ensure your LLM always has the best context to provide accurate answers.

## What is Corrective RAG (CRAG)?

Corrective RAG (CRAG) is an advanced architecture designed to solve the "blind trust" problem in traditional Retrieval-Augmented Generation (RAG) systems.

In a traditional RAG setup, an LLM often hallucinates or provides inaccurate answers because it is forced to rely on retrieved documents that may be irrelevant to the user's query. CRAG introduces a Retrieval Evaluator step that inspects retrieved documents before they reach the LLM:

- **Retrieval Evaluation**: After documents are retrieved, a model evaluates their quality and assigns one of three verdicts: `Correct`, `Incorrect`, or `Ambiguous`.
- **Knowledge Refinement**: CRAG performs decomposition and filtration on documents to ensure only high-quality information is used, improving the accuracy of final generation.
- **Web Search Integration**: If retrieval is deemed `Incorrect` or `Ambiguous`, CRAG performs a web search (using tools like Tavily) to gather fresh or missing context.
- **Query Rewriting**: To improve the quality of external web searches, CRAG rewrites conversational user queries into concise, search-engine-friendly queries.

![Figure 1: Corrective RAG (CRAG) Overview Flow](images/corrective_rag_infographic_flow.png)
_High-level flow showing how CRAG evaluates retrieval before generation._

## The problem with Traditional RAG: "Blind Trust" & Hallucinations

The core problem with traditional RAG systems is **blind trust**, where an LLM is forced to generate an answer based on retrieved documents even when they are irrelevant to the user's query. Because the model is instructed to use those documents, it struggles to respond accurately and can produce hallucinations.

For example, if a user asks about a topic (like Large Language Models) that is not covered in the vector database, the system still retrieves the closest available chunks—such as those on Random Forests or XGBoost—and feeds them to the LLM. The LLM then attempts to construct an answer from unrelated context, which can cause serious errors in business or production scenarios (e.g., internal HR or leave-policy queries).

![Figure 2: Traditional RAG Blind Trust and Hallucinations](images/traditional_rag_blind_trust_and_hallucinations.png)
_Why blind trust in irrelevant retrieved documents leads to hallucinations in traditional RAG._

![Figure 3: Traditional RAG Failure Mode](images/traditional_rag_failure.jpg)
_Diagram illustrating traditional RAG failure when retrieved chunks do not match the query._

## Visualising the Vector Database & Retrieval Workflow

In a traditional Retrieval-Augmented Generation (RAG) system, the workflow involves three primary components to retrieve and use information:

- **Query Embedding**: When a user submits a query (e.g., _"What is machine learning?"_), an embedding model converts the text query into a dense numerical vector.
- **Vector Database Retrieval**: The system performs semantic similarity search inside the vector database (which stores private documents as vectors) to extract the closest matching chunks.
- **Augmentation and Generation**: The retrieved documents and original user query are combined in a prompt and sent to the LLM, which generates the response from that context.

![Figure 4: Vector Database Retrieval Workflow](images/vector_database_retrieval_workflow.png)
_Traditional RAG pipeline: query embedding, vector database semantic search, augmentation, and generation._

## Practical Example: When LLMs fail on "Out of Distribution" queries

To illustrate the "blind trust" problem in practice, this tutorial builds a traditional RAG chatbot over three classic ML/DL textbooks (_Hands-On Machine Learning_, _Deep Learning_, and _Pattern Recognition and Machine Learning_) using FAISS semantic search (`top_k = 4`) and a strict context-only prompt (`"Answer only from context; if not in context, say you don't know"`):

- **In-Distribution Query (`"What is bias-variance tradeoff?"`)**: Semantic search retrieves four directly relevant textbook chunks covering bias, variance, and their tradeoff, so the LLM produces an accurate, grounded answer.
- **Out-of-Distribution Recent Query (`"What are the top AI news from last month?"`)**: Because classic textbooks contain nothing about last month's news, retrieval returns unrelated text and the strict prompt forces the model to respond `"I don't know"`.
- **Out-of-Distribution Conceptual Query (`"What is a transformer in deep learning?"`)**: Even though none of the four retrieved chunks cover Transformer architecture (instead returning snippets on MLPs, CNNs, regularization, and index pages), the LLM still outputs a detailed explanation of Transformers and self-attention by falling back on its own **parametric training knowledge**.

While parametric fallback looks harmless on well-known public concepts like Transformers, it becomes dangerous on **private or domain-specific queries** (such as a company's internal leave policy). When the vector database returns irrelevant chunks for an out-of-distribution private query, an unverified RAG pipeline can silently fall back to guessing or hallucinating instead of correcting its retrieval.

![Figure 5: Practical Example of Out-of-Distribution Queries](images/practical_example_llms_and_ood_queries.png)
_Comparison of in-distribution vs. out-of-distribution queries on a static textbook vector store._

## Code Walkthrough: Loading ML books and creating a basic Retriever

The process for loading machine learning books and creating a basic retriever involves four steps:

- **Loading Documents**: Loads the three machine learning and deep learning PDF books into LangChain `Document` objects.
- **Text Splitting**: Processes the documents with a recursive character text splitter (900-character chunks, 150-character overlap) while cleaning PDF encoding artifacts.
- **Embedding Creation**: Converts the text chunks into vector representations using an OpenAI embedding model.
- **Vector Store & Retriever**: Stores the vectors in a FAISS vector database and creates a top-4 similarity retriever for semantic search.

![Figure 6: ML Book Loading to Retriever Pipeline](images/ml_book_loading_to_retriever_pipeline.png)
_Pipeline loading the three ML/DL PDFs, splitting into chunks, embedding, and indexing into FAISS._

### Code Walkthrough: Baseline Traditional RAG (`01_basic_rag.ipynb`)

The notebook [`01_basic_rag.ipynb`](01_basic_rag.ipynb) implements the traditional 2-node RAG baseline (`retrieve -> generate`) over the three ML/DL PDFs.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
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
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load() +
    PyPDFLoader("./documents/book2.pdf").load() +
    PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Inspect len(docs)

```python
# Inspect len(docs)
len(docs)
```

- Inspect len(docs).

#### Step 4: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)

# 3) Clean text to avoid UnicodeEncodeError (surrogates from PDF extraction)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 5: Inspect len(chunks)

```python
# Inspect len(chunks)
len(chunks)
```

- Inspect len(chunks).

#### Step 6: Initialize embeddings (OpenAI, Gemini, or local HuggingFace) and build/load FAISS vector store

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace) and build/load FAISS vector store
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
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.

#### Step 7: Create similarity retriever returning top-4 matching chunks

```python
# Create similarity retriever returning top-4 matching chunks
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k':4})
```

- Wraps the FAISS vector store as a similarity retriever returning the top `k = 4` chunks.

#### Step 8: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 9: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):
    question: str
    docs: List[Document]
    answer: str
```

- Defines the LangGraph `State` `TypedDict` tracking `question`, retrieved `docs`, and generated `answer`.

#### Step 10: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve(state):
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 11: Define answer prompt and generation node

```python
# Define answer prompt and generation node
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the context. If not in context, say you don't know."),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)
def generate(state):
    context = "\n\n".join(d.page_content for d in state["docs"])
    out = (prompt | llm).invoke({"question": state["question"], "context": context})
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 12: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
app = g.compile()

app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 7: Compiled baseline RAG graph (`__start__ -> retrieve -> generate -> __end__`) rendered inside `01_basic_rag.ipynb`.](images/01_basic_rag_graph.png)
_Compiled baseline RAG graph (`__start__ -> retrieve -> generate -> __end__`) rendered inside `01_basic_rag.ipynb`._

#### Step 13: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke({"question": "WHat is a transformer in deep learning.", "docs": [], "answer": ""})
print(res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

#### Step 14: Inspect retrieved document chunks

```python
# Inspect retrieved document chunks
print(res['docs'][0].page_content)
print('*'*100)
print(res['docs'][1].page_content)
print('*'*100)
print(res['docs'][2].page_content)
print('*'*100)
print(res['docs'][3].page_content)
```

- Prints the raw retrieved chunk contents to inspect whether they actually match the user query.

## Testing the Baseline: Bias-Variance Tradeoff vs. Recent AI News

Testing the traditional RAG baseline with two distinct queries highlights its limits:

- **Bias-Variance Tradeoff**: This foundational ML concept is thoroughly covered in the loaded textbooks, so semantic search retrieves accurate context and the LLM produces a solid, grounded answer.
- **Recent AI News**: Querying _"What are the top AI news from last month?"_ falls completely outside the static textbooks, causing retrieval to fail and forcing `"I don't know"`.

This contrast shows how traditional RAG depends strictly on its static vector store—performing well in-distribution, while failing or risking hallucination on out-of-distribution queries.

![Figure 8: RAG Baseline In-Distribution Success vs OOD Failure](images/rag_baseline_in_distribution_success_ood_failure.png)
_Baseline behavior comparing Bias-Variance Tradeoff (success) against Recent AI News (out-of-distribution failure)._

## Identifying Hallucinations in the Transformer architecture query

Querying _"What is a transformer in deep learning?"_ exposes a subtler failure mode:

- **Irrelevant Context Retrieved**: Inspecting the four returned chunks shows snippets on MLPs, CNNs, regularization, and index pages—none mentioning Transformers.
- **Hidden Parametric Fallback**: Despite instructions to answer only from context, the LLM draws on its pretraining knowledge to describe Transformers cleanly. For proprietary or company-specific topics where the LLM has no training knowledge, this same blind-trust behavior leads directly to hallucinations.

![Figure 9: Unveiling LLM Hallucinations](images/unveiling_llm_hallucinations.png)
_How irrelevant retrieved chunks trigger hidden parametric fallback and hallucination risks._

## Deep Dive: The CRAG Research Paper & Proposed Architecture

Corrective RAG (CRAG) is a framework proposed to eliminate blind trust by evaluating and correcting retrieval before generation:

- **Retrieval Evaluator**: Scores retrieved documents (`d1`, `d2`, ...) against the query `x` and routes execution into `Correct`, `Incorrect`, or `Ambiguous`.
- **Knowledge Refinement**: For `Correct` retrievals, decomposes documents into sentence strips, filters relevant strips, and recombines them into `Knowledge (Internal)`.
- **Web Search Integration**: For `Incorrect` retrievals, queries the web to build `Knowledge (External)`; for `Ambiguous` retrievals, combines internal and external knowledge before generation.

![Figure 10: Complete CRAG Architecture](images/complete_crag_architecture.jpg)
_Original CRAG paper architecture diagram showing Retrieval Evaluator, Knowledge Refinement, and Web Search._

![Figure 11: CRAG Architecture Overview](images/crag_architecture_overview.png)
_LangGraph CRAG system architecture supporting OpenAI, Gemini, and local HuggingFace embeddings._

![Figure 12: CRAG Inference Flow](images/crag_inference.jpg)
_CRAG inference pipeline illustrating internal, external, and combined knowledge paths._

## The 3 Retrieval Cases: Correct, Incorrect, and Ambiguous

Based on document relevance scores relative to the lower and upper thresholds (`0.3` and `0.7`), CRAG handles three distinct cases:

- **Correct**: At least one retrieved document scores above the upper threshold (`> 0.7`), sending relevant internal documents into knowledge refinement.
- **Incorrect**: No retrieved document meets the lower threshold (`<= 0.3`), discarding internal chunks and triggering an external web search.
- **Ambiguous**: Scores fall between `0.3` and `0.7`, merging partially helpful internal documents with external web search results.

![Figure 13: Retrieval Cases Decision Infographic](images/retrieval_cases_decision_infographic.png)
_Three-way classification thresholds separating Correct, Incorrect, and Ambiguous retrievals._

## Retrieval Evaluator: Refining Internal vs. External Knowledge

The Retrieval Evaluator acts as a quality-control gate deciding how internal and external knowledge are refined before reaching the generator:

- **Refining Internal Knowledge**: Applies a decompose-then-recompose algorithm to strip irrelevant adjacent sentences from high-scoring local chunks.
- **Refining External Knowledge**: Also refines raw web search results into clean strips so noisy snippets from search pages do not pollute the prompt.
- **Balancing Local vs. Web Sources**: Dynamically routes between internal-only, external-only, and merged internal+external context depending on retrieval quality.

![Figure 14: Retrieval Evaluator Knowledge Flow](images/retrieval_evaluator_knowledge_flow.png)
_How the Retrieval Evaluator routes and refines internal vs. external knowledge._

## Iteration 1: Knowledge Refinement (Decomposition & Filtration)

In the first iteration, a **Knowledge Refinement** node (`refine`) is placed between retrieval and generation (`retrieve -> refine -> generate`) to strip out noisy or off-topic text from retrieved chunks.

### Why Chunk Refinement Is Necessary

When splitting PDFs by character length (e.g., 900-character chunks with 150 overlap), a single chunk frequently captures sentences from neighboring topics. For example, querying _"What is gradient descent?"_ may return a chunk whose first two sentences explain gradient descent while the next two sentences discuss Convolutional Neural Networks (CNNs).

![Figure 15: Knowledge Refinement Illustration](images/knowledge_refinement_illustration.jpg)
_Decompose-then-recompose Knowledge Refinement removing irrelevant sentences from chunks._

![Figure 16: Knowledge Refinement Pipeline](images/knowledge_refinement_pipeline.png)
_Sentence-level decomposition, relevance filtration, and context recombination flow._

## Code: Building the Refined Value Node with Sentence Strips

Implementing the `refine` node follows a three-step pipeline:

1. **Decomposition (`decompose_to_sentences`)**: Breaks retrieved documents into granular sentence-level "strips" (`S1`, `S2`, `S3`, `S4`).
2. **Filtration (`filter_chain`)**: Evaluates each strip against the query (`keep: True/False`). While the CRAG paper uses a fine-tuned 770M-parameter Google `T5-large` model, this implementation uses a structured-output LLM (`ChatOpenAI`).
3. **Recombination**: Merges only the kept strips (`kept_strips`) into `refined_context` for the final `generate` node.

![Figure 17: Building the Refined Value Node](images/building_the_refined_value_node.png)
_Sentence-strip filtering inside the `refine` node using Pydantic structured output._

### Code Walkthrough: Knowledge Refinement (`02_retrieval_refinement.ipynb`)

The notebook [`02_retrieval_refinement.ipynb`](02_retrieval_refinement.ipynb) adds sentence-level decomposition and filtration (`retrieve -> refine -> generate`).

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

# If running locally with free HuggingFace embeddings (no API rate limits)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load()
    + PyPDFLoader("./documents/book2.pdf").load()
    + PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever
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
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.
- Exposes `retriever` returning the top-4 semantically similar chunks per query.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):
    question: str
    docs: List[Document]

    strips: List[str]            # output of decomposition (sentence strips)
    kept_strips: List[str]       # after filtering (kept sentences)
    refined_context: str         # recomposed internal knowledge (joined kept_strips)

    answer: str
```

- Defines the LangGraph `State` `TypedDict` holding `question`, raw `docs`, filtered `good_docs`, `verdict`, and `reason`.
- Tracks refinement fields (`strips`, `kept_strips`, `refined_context`), external search state (`web_query`, `web_docs` when enabled), and final `answer`.

#### Step 7: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve(state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 8: Define knowledge refinement helpers and refine node (decompose, filter, recombine)

```python
# Define knowledge refinement helpers and refine node (decompose, filter, recombine)
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:

    q = state["question"]

    # Combine retrieved docs into one context string
    context = "\n\n".join(d.page_content for d in state["docs"]).strip()

    # 1) DECOMPOSITION: context -> sentence strips
    strips = decompose_to_sentences(context)

    # 2) FILTER: keep only relevant strips
    kept: List[str] = []

    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    # 3) RECOMPOSE: glue kept strips back together (internal knowledge)
    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }
```

- Defines `decompose_to_sentences` and `KeepOrDrop` (`keep: bool`) structured relevance filtering (`filter_chain`).
- Selects the active document source (`good_docs`, `web_docs`, or merged `good_docs + web_docs` in `AMBIGUOUS` mode), filters strips sentence-by-sentence, and builds `refined_context`.

#### Step 9: Define answer prompt and generation node

```python
# Define answer prompt and generation node
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided refined bullets.\n"
            "If the bullets are empty or insufficient, say: 'I don't know based on the provided books.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke({"question": state["question"], "refined_context": state['refined_context']})
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 10: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("refine", refine)
g.add_node("generate", generate)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "refine")
g.add_edge("refine", "generate")
g.add_edge("generate", END)

app = g.compile()

app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 18: Compiled refinement RAG graph (`__start__ -> retrieve -> refine -> generate -> __end__`) rendered inside `02_retrieval_refinement.ipynb`.](images/02_retrieval_refinement_graph.png)
_Compiled refinement RAG graph (`__start__ -> retrieve -> refine -> generate -> __end__`) rendered inside `02_retrieval_refinement.ipynb`._

#### Step 11: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke({
    "question": "Explain the bias–variance tradeoff",
    "docs": [],
    "strips": [],
    "kept_strips": [],
    "refined_context": "",
    "answer": ""
})
print(res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

#### Step 12: Inspect retrieved document chunks

```python
# Inspect retrieved document chunks
print(res['docs'][0].page_content)
print('*'*100)
print(res['docs'][1].page_content)
print('*'*100)
print(res['docs'][2].page_content)
print('*'*100)
print(res['docs'][3].page_content)
```

- Prints the raw retrieved chunk contents to inspect whether they actually match the user query.

#### Step 13: Inspect the refined context after sentence filtration

```python
# Inspect the refined context after sentence filtration
print(res['refined_context'])
```

- Prints the clean `refined_context` produced after sentence-level decomposition and filtration.

#### Step 14: Define sentence-level decomposer helper to split text into strips

```python
# Define sentence-level decomposer helper to split text into strips
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]
```

- Splits a paragraph into clean sentence strips (`> 20` characters) using regex boundary splitting.

#### Step 15: Test sentence decomposition on a sample paragraph

```python
# Test sentence decomposition on a sample paragraph
decompose_to_sentences("""A transformer in deep learning is a type of model architecture that is particularly effective for processing sequential data, such as text. It utilizes mechanisms called self-attention and feedforward neural networks to weigh the importance of different parts of the input data, allowing it to capture long-range dependencies and relationships within the data. Unlike traditional recurrent neural networks (RNNs), transformers do not process data sequentially, which enables them to be more parallelizable and efficient in training. This architecture has become foundational in natural language processing tasks and has led to significant advancements in the field.""")
```

- Tests `decompose_to_sentences(...)` on a sample paragraph about Transformers.

## Iteration 2: Retrieval Evaluation (Thresholding Logic)

In the second iteration, a **Retrieval Evaluator** node (`evaluate`) is added immediately after `retrieve` so the system scores every chunk before deciding whether to trust it.

- **Thresholds**: Defines `LOWER_THRESHOLD = 0.3` and `UPPER_THRESHOLD = 0.7` to separate irrelevant, ambiguous, and strongly relevant chunks.
- **Good-Docs Filtering**: Even when the overall verdict is `Correct` (`any score > 0.7`), only chunks with `score > 0.3` (`good_docs`) proceed to `refine -> generate` (e.g., if `D1 = 0.8`, `D2 = 0.4`, `D3 = 0.2`, `D3` is dropped).

![Figure 19: Iteration 2 Retrieval Evaluation](images/iteration2_retrieval_evaluation.png)
_Per-document scoring and thresholding (`0.3` / `0.7`) in the `evaluate` node._

## Code: Implementing the Evaluation Node & Pydantic Schema

The `evaluate` node enforces consistent scoring using Pydantic structured output:

- **Pydantic Schema Design**: Defines a schema with two fields—`score` (`float` in `[0.0, 1.0]`, where `1.0` means sufficient on its own and `0.0` means irrelevant) and `reason` (`str` explaining the score).
- **System Prompt Configuration**: Instructs the LLM to act as a strict retrieval evaluator and remain conservative with high scores.
- **Evaluation Node Logic**: Loops over every retrieved chunk, collects `scores` and `reasons`, retains chunks scoring `> 0.3` in `good_docs`, and classifies the verdict as `Correct`, `Incorrect`, or `Ambiguous`.

### Code Walkthrough: Retrieval Evaluation (`03_retrieval_evaluator.ipynb`)

The notebook [`03_retrieval_evaluator.ipynb`](03_retrieval_evaluator.ipynb) adds the `eval_each_doc` node and threshold-based conditional routing (`CORRECT`, `INCORRECT`, `AMBIGUOUS`).

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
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
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load()
    + PyPDFLoader("./documents/book2.pdf").load()
    + PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever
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
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.
- Exposes `retriever` returning the top-4 semantically similar chunks per query.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Set upper and lower relevance score thresholds for evaluation

```python
# Set upper and lower relevance score thresholds for evaluation
UPPER_TH = 0.7
LOWER_TH = 0.3
```

- Defines `UPPER_TH = 0.7` and `LOWER_TH = 0.3` as the relevance thresholds separating `CORRECT`, `AMBIGUOUS`, and `INCORRECT` retrievals.

#### Step 7: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):
    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    answer: str
```

- Defines the LangGraph `State` `TypedDict` holding `question`, raw `docs`, filtered `good_docs`, `verdict`, and `reason`.
- Tracks refinement fields (`strips`, `kept_strips`, `refined_context`), external search state (`web_query`, `web_docs` when enabled), and final `answer`.

#### Step 8: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve_node(state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 9: Define retrieval evaluator schema, prompt, and scoring node

```python
# Define retrieval evaluator schema, prompt, and scoring node
class DocEvalScore(BaseModel):
    score: float
    reason: str

doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:

    q = state["question"]

    scores: List[float] = []
    reasons: List[str] = []
    good: List[Document] = []

    for d in state["docs"]:
        out = doc_eval_chain.invoke({"question": q, "chunk": d.page_content})
        scores.append(out.score)
        reasons.append(out.reason)

        # 5) for CORRECT case we will refine only docs with score > LOWER_TH
        if out.score > LOWER_TH:
            good.append(d)

    # 2) CORRECT if at least one doc > UPPER_TH
    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    # 3) INCORRECT if all docs < LOWER_TH
    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        why = "No chunk was sufficient."
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}. {why}",
        }

    # 4) Anything in between => AMBIGUOUS
    why = "Mixed relevance signals."
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}. {why}",
    }
```

- Defines the `DocEvalScore` Pydantic schema (`score: float`, `reason: str`) and strict evaluation prompt.
- Scores every retrieved chunk individually against `question`, keeps chunks scoring `> LOWER_TH` (`0.3`) in `good_docs`, and assigns `CORRECT`, `INCORRECT`, or `AMBIGUOUS`.

#### Step 10: Define knowledge refinement helpers and refine node (decompose, filter, recombine)

```python
# Define knowledge refinement helpers and refine node (decompose, filter, recombine)
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:
    q = state["question"]

    # Combine retrieved docs into one context string
    # 5) In CORRECT case, eval node populates good_docs with docs having score > LOWER_TH
    context = "\n\n".join(d.page_content for d in state["good_docs"]).strip()

    # 1) DECOMPOSITION: context -> sentence strips
    strips = decompose_to_sentences(context)

    # 2) FILTER: keep only relevant strips
    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    # 3) RECOMPOSE: glue kept strips back together (internal knowledge)
    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }
```

- Defines `decompose_to_sentences` and `KeepOrDrop` (`keep: bool`) structured relevance filtering (`filter_chain`).
- Selects the active document source (`good_docs`, `web_docs`, or merged `good_docs + web_docs` in `AMBIGUOUS` mode), filters strips sentence-by-sentence, and builds `refined_context`.

#### Step 11: Define answer prompt and generation node

```python
# Define answer prompt and generation node
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke(
        {"question": state["question"], "refined_context": state["refined_context"]}
    )
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 12: Define fallback nodes and conditional routing logic after evaluation

```python
# Define fallback nodes and conditional routing logic after evaluation
def fail_node(state: State) -> State:
    return {"answer": f"FAIL: {state['reason']}"}

def ambiguous_node(state: State) -> State:
    return {"answer": f"Ambiguous: {state['reason']}"}

def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    elif state["verdict"] == "INCORRECT":
        return "web_search"
    else:
        return "ambiguous"
```

- Defines conditional routing (`route_after_eval`) based on `verdict` (`CORRECT` -> `refine`; `INCORRECT` / `AMBIGUOUS` -> `rewrite_query` / `web_search` / placeholder).

#### Step 13: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)
g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("refine", refine)
g.add_node("generate", generate)
g.add_node("fail", fail_node)
g.add_node("ambiguous", ambiguous_node)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {"refine": "refine", "web_search": "fail", "ambiguous": "ambiguous"}
)
g.add_edge("refine", "generate")
g.add_edge("generate", END)
g.add_edge("fail", END)

app = g.compile()
app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 20: Compiled evaluation graph with 3-way conditional routing rendered inside `03_retrieval_evaluator.ipynb`.](images/03_retrieval_evaluator_graph.png)
_Compiled evaluation graph with 3-way conditional routing rendered inside `03_retrieval_evaluator.ipynb`._

#### Step 14: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke(
    {
        "question": "What are attention mechanisms and why are they important in current models?",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "answer": "",
    }
)

print("VERDICT:", res["verdict"])
print("REASON:", res["reason"])
print("\nOUTPUT:\n", res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

#### Step 15: Sample queries for testing Correct, Incorrect, and Ambiguous paths

```python
# Sample queries for testing Correct, Incorrect, and Ambiguous paths
# Bias variance tradeoff
# AI news from last week
# What are attention mechanisms and why are they important in current models?
```

- Sample queries for testing Correct, Incorrect, and Ambiguous paths.

## Testing the Evaluator: Correct vs. Incorrect Verdicts

Testing the evaluator across three query types confirms its routing logic:

- **Correct Verdict**: Querying _"bias-variance tradeoff"_ scores above `0.7` on textbook chunks and routes to `refine -> generate`.
- **Incorrect Verdict**: Querying _"AI news from last week"_ scores below `0.3` on every chunk, routing to the placeholder failure branch (replaced by web search in Iteration 3).
- **Ambiguous Verdict**: Mixed queries like _"What are attention mechanisms and why are they important in current models?"_ produce scores between `0.3` and `0.7` and route to the placeholder ambiguous branch.

## Iteration 3: Web Search Integration using Tavily

In the third iteration, the `Incorrect` verdict branch is upgraded from a placeholder failure node to a live **Tavily Web Search** node (`web_search`) so out-of-distribution queries still receive accurate answers.

### How Web Search Integrates with Refinement

1. **Fetching & Normalizing Web Results**: When `verdict == "INCORRECT"`, `web_search` queries Tavily (`TavilySearchResults`), extracts each result's `title`, `url`, and `content`, converts them into LangChain `Document` objects, and stores them in `state["web_docs"]`.
2. **Refining External Context**: Raw search snippets can still contain noisy or partially relevant text, so `web_search` routes directly into the **shared `refine` node** (`web_search -> refine -> generate`).
3. **Source-Aware `refine` Node**: Rather than duplicating refinement and generation code, `refine` checks `verdict`: it refines `good_docs` when `CORRECT` and refines `web_docs` when `INCORRECT`.

Testing with `"AI news from last month"` triggers `INCORRECT` on the local textbooks, fetches fresh results from Tavily, refines the external snippets, and generates an up-to-date summary.

![Figure 21: Iteration 3 Tavily Web Search Workflow](images/iteration3_tavily_web_search_workflow.png)
_Routing `INCORRECT` retrievals through Tavily web search and shared sentence refinement._

### Code Walkthrough: Tavily Web Search Integration (`04_web_search_refinement.ipynb`)

The notebook [`04_web_search_refinement.ipynb`](04_web_search_refinement.ipynb) wires the `INCORRECT` branch into `web_search` using Tavily and routes web results through `refine`.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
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

# ✅ add this import
from langchain_community.tools.tavily_search import TavilySearchResults
load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load()
    + PyPDFLoader("./documents/book2.pdf").load()
    + PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever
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
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.
- Exposes `retriever` returning the top-4 semantically similar chunks per query.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Set upper and lower relevance score thresholds for evaluation

```python
# Set upper and lower relevance score thresholds for evaluation
UPPER_TH = 0.7
LOWER_TH = 0.3
```

- Defines `UPPER_TH = 0.7` and `LOWER_TH = 0.3` as the relevance thresholds separating `CORRECT`, `AMBIGUOUS`, and `INCORRECT` retrievals.

#### Step 7: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):

    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_docs: List[Document]   # ✅ added

    answer: str
```

- Defines the LangGraph `State` `TypedDict` holding `question`, raw `docs`, filtered `good_docs`, `verdict`, and `reason`.
- Tracks refinement fields (`strips`, `kept_strips`, `refined_context`), external search state (`web_query`, `web_docs` when enabled), and final `answer`.

#### Step 8: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve_node(state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 9: Define retrieval evaluator schema, prompt, and scoring node

```python
# Define retrieval evaluator schema, prompt, and scoring node
class DocEvalScore(BaseModel):
    score: float
    reason: str

doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    scores: List[float] = []
    good: List[Document] = []

    for d in state["docs"]:
        out = doc_eval_chain.invoke({"question": q, "chunk": d.page_content})
        scores.append(out.score)

        if out.score > LOWER_TH:
            good.append(d)

    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        why = "No chunk was sufficient."
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}. {why}",
        }

    why = "Mixed relevance signals."
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}. {why}",
    }
```

- Defines the `DocEvalScore` Pydantic schema (`score: float`, `reason: str`) and strict evaluation prompt.
- Scores every retrieved chunk individually against `question`, keeps chunks scoring `> LOWER_TH` (`0.3`) in `good_docs`, and assigns `CORRECT`, `INCORRECT`, or `AMBIGUOUS`.

#### Step 10: Define knowledge refinement helpers and refine node (decompose, filter, recombine)

```python
# Define knowledge refinement helpers and refine node (decompose, filter, recombine)
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:
    q = state["question"]

    if state.get("verdict") == "CORRECT":
        context = "\n\n".join(d.page_content for d in state["good_docs"]).strip()
    else:
        context = "\n\n".join(d.page_content for d in state["web_docs"]).strip()

    strips = decompose_to_sentences(context)

    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }
```

- Defines `decompose_to_sentences` and `KeepOrDrop` (`keep: bool`) structured relevance filtering (`filter_chain`).
- Selects the active document source (`good_docs`, `web_docs`, or merged `good_docs + web_docs` in `AMBIGUOUS` mode), filters strips sentence-by-sentence, and builds `refined_context`.

#### Step 11: Define Tavily web search node to fetch external documents

```python
# Define Tavily web search node to fetch external documents
tavily = TavilySearchResults(max_results=5)

def web_search_node(state: State) -> State:

    q = state["question"]  # no query rewrite
    results = tavily.invoke({"query": q})  # no knowledge selection

    web_docs = []
    for r in results or []:

        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")

        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"

        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}
```

- Calls `TavilySearchResults(max_results=5)` to fetch live web results.
- Formats each result's `title`, `url`, and `content` into a `Document` stored in `state["web_docs"]`.

#### Step 12: Define answer prompt and generation node

```python
# Define answer prompt and generation node
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke(
        {"question": state["question"], "refined_context": state["refined_context"]}
    )
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 13: Define fallback nodes and conditional routing logic after evaluation

```python
# Define fallback nodes and conditional routing logic after evaluation
def ambiguous_node(state: State) -> State:
    return {"answer": f"Ambiguous: {state['reason']}"}

def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    elif state["verdict"] == "INCORRECT":
        return "web_search"
    else:
        return "ambiguous"
```

- Defines conditional routing (`route_after_eval`) based on `verdict` (`CORRECT` -> `refine`; `INCORRECT` / `AMBIGUOUS` -> `rewrite_query` / `web_search` / placeholder).

#### Step 14: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("web_search", web_search_node)
g.add_node("refine", refine)          # uses verdict to pick good_docs vs web_docs
g.add_node("generate", generate)
g.add_node("ambiguous", ambiguous_node)

# flow
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

# route after evaluation
g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",          # CORRECT -> refine (good_docs)
        "web_search": "web_search",  # INCORRECT -> web_search
        "ambiguous": "ambiguous",    # AMBIGUOUS -> end (your current choice)
    },
)

# ✅ key change: web_search now goes through refine
g.add_edge("web_search", "refine")    # INCORRECT -> refine (web_docs)
g.add_edge("refine", "generate")      # CORRECT/INCORRECT -> generate

g.add_edge("generate", END)
g.add_edge("ambiguous", END)

app = g.compile()
app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 22: Compiled CRAG graph with Tavily web search on `INCORRECT` rendered inside `04_web_search_refinement.ipynb`.](images/04_web_search_refinement_graph.png)
_Compiled CRAG graph with Tavily web search on `INCORRECT` rendered inside `04_web_search_refinement.ipynb`._

#### Step 15: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke(
    {
        "question": "AI news from the last month",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_docs": [],   # ✅ added
        "answer": "",
    }
)

print("VERDICT:", res["verdict"])
print("REASON:", res["reason"])
print("\nOUTPUT:\n", res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

#### Step 16: Sample queries for testing Correct, Incorrect, and Ambiguous paths

```python
# Sample queries for testing Correct, Incorrect, and Ambiguous paths
# Bias variance tradeoff
# AI news from last week
# What are attention mechanisms and why are they important in current models?
```

- Sample queries for testing Correct, Incorrect, and Ambiguous paths.

## Iteration 4: Query Rewriting for Better Search Results

In the fourth iteration, a **Query Rewriting** node (`rewrite_query`) is inserted directly before `web_search` (`evaluate -> rewrite_query -> web_search -> refine -> generate`) to match the CRAG paper's architecture.

### Why Query Rewriting Matters

Conversational prompts (e.g., _"Who was the screenwriter for Death of a Batman?"_ or _"Recent AI news"_) are often vague, underspecified, or missing explicit keywords and time constraints that web search engines expect.

### Implementation Details

- **Structured Query Composer**: Passes `state["question"]` to an LLM with a Pydantic `Query` schema (`web_query: str`) and a web-search composer prompt instructing it to keep queries short, inject time constraints when recency is implied (such as `"last 30 days"`), and avoid answering the question directly.
- **Updated Search Input**: `web_search` queries Tavily using `state["web_query"]` rather than the raw user question—for example, rewriting `"Recent AI news"` into `"Recent AI news last 30 days"` for sharper web results.

![Figure 23: Query Rewriting for Better Search Results](images/query_rewriting_for_better_search_results.png)
_Optimizing conversational user prompts into search-engine-friendly web queries before calling Tavily._

### Code Walkthrough: Query Rewriting (`05_query_rewrite.ipynb`)

The notebook [`05_query_rewrite.ipynb`](05_query_rewrite.ipynb) inserts `rewrite_query` ahead of `web_search` to optimize vague conversational prompts before calling Tavily.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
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

from langchain_community.tools.tavily_search import TavilySearchResults
load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load()
    + PyPDFLoader("./documents/book2.pdf").load()
    + PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever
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
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.
- Exposes `retriever` returning the top-4 semantically similar chunks per query.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Set upper and lower relevance score thresholds for evaluation

```python
# Set upper and lower relevance score thresholds for evaluation
UPPER_TH = 0.7
LOWER_TH = 0.3
```

- Defines `UPPER_TH = 0.7` and `LOWER_TH = 0.3` as the relevance thresholds separating `CORRECT`, `AMBIGUOUS`, and `INCORRECT` retrievals.

#### Step 7: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):

    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_docs: List[Document]

    web_query: str          # ✅ NEW

    answer: str
```

- Defines the LangGraph `State` `TypedDict` holding `question`, raw `docs`, filtered `good_docs`, `verdict`, and `reason`.
- Tracks refinement fields (`strips`, `kept_strips`, `refined_context`), external search state (`web_query`, `web_docs` when enabled), and final `answer`.

#### Step 8: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve_node(state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 9: Define retrieval evaluator schema, prompt, and scoring node

```python
# Define retrieval evaluator schema, prompt, and scoring node
class DocEvalScore(BaseModel):
    score: float
    reason: str

doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    scores: List[float] = []
    good: List[Document] = []

    for d in state["docs"]:
        out = doc_eval_chain.invoke({"question": q, "chunk": d.page_content})
        scores.append(out.score)

        if out.score > LOWER_TH:
            good.append(d)

    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        why = "No chunk was sufficient."
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}. {why}",
        }

    why = "Mixed relevance signals."
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}. {why}",
    }
```

- Defines the `DocEvalScore` Pydantic schema (`score: float`, `reason: str`) and strict evaluation prompt.
- Scores every retrieved chunk individually against `question`, keeps chunks scoring `> LOWER_TH` (`0.3`) in `good_docs`, and assigns `CORRECT`, `INCORRECT`, or `AMBIGUOUS`.

#### Step 10: Define knowledge refinement helpers and refine node (decompose, filter, recombine)

```python
# Define knowledge refinement helpers and refine node (decompose, filter, recombine)
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:
    q = state["question"]

    if state.get("verdict") == "CORRECT":
        context = "\n\n".join(d.page_content for d in state["good_docs"]).strip()
    else:
        context = "\n\n".join(d.page_content for d in state["web_docs"]).strip()

    strips = decompose_to_sentences(context)

    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }
```

- Defines `decompose_to_sentences` and `KeepOrDrop` (`keep: bool`) structured relevance filtering (`filter_chain`).
- Selects the active document source (`good_docs`, `web_docs`, or merged `good_docs + web_docs` in `AMBIGUOUS` mode), filters strips sentence-by-sentence, and builds `refined_context`.

#### Step 11: Define query-rewriting node to optimize queries for web search

```python
# Define query-rewriting node to optimize queries for web search
class WebQuery(BaseModel):
    query: str

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6–14 words).\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), add a constraint like (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)

def rewrite_query_node(state: State) -> State:
    out = rewrite_chain.invoke({"question": state["question"]})
    return {"web_query": out.query}

tavily = TavilySearchResults(max_results=5)

def web_search_node(state: State) -> State:
    q = state.get("web_query") or state["question"]   # ✅ fallback if empty
    results = tavily.invoke({"query": q})

    web_docs = []
    for r in results or []:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}
```

- Defines the `WebQuery` Pydantic schema and `rewrite_prompt` to convert conversational questions into concise 6–14 word search queries (adding recency terms like `last 30 days` when implied).
- Stores the optimized search string in `state["web_query"]`.
- Also executes `TavilySearchResults` in `web_search_node` using the rewritten `web_query` and wraps results as LangChain `Document` objects.

#### Step 12: Define answer prompt and generation node

```python
# Define answer prompt and generation node
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke(
        {"question": state["question"], "refined_context": state["refined_context"]}
    )
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 13: Define fallback nodes and conditional routing logic after evaluation

```python
# Define fallback nodes and conditional routing logic after evaluation
def ambiguous_node(state: State) -> State:
    return {"answer": f"Ambiguous: {state['reason']}"}

def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    elif state["verdict"] == "INCORRECT":
        return "rewrite_query"   # ✅ changed
    else:
        return "ambiguous"
```

- Defines conditional routing (`route_after_eval`) based on `verdict` (`CORRECT` -> `refine`; `INCORRECT` / `AMBIGUOUS` -> `rewrite_query` / `web_search` / placeholder).

#### Step 14: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)

g.add_node("rewrite_query", rewrite_query_node)  # ✅ NEW
g.add_node("web_search", web_search_node)

g.add_node("refine", refine)
g.add_node("generate", generate)
g.add_node("ambiguous", ambiguous_node)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "rewrite_query": "rewrite_query",  # ✅ NEW branch
        "ambiguous": "ambiguous",
    },
)

# INCORRECT path: rewrite -> web_search -> refine -> generate
g.add_edge("rewrite_query", "web_search")
g.add_edge("web_search", "refine")
g.add_edge("refine", "generate")

g.add_edge("generate", END)
g.add_edge("ambiguous", END)

app = g.compile()

app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 24: Compiled CRAG graph with `rewrite_query -> web_search` rendered inside `05_query_rewrite.ipynb`.](images/05_query_rewrite_graph.png)
_Compiled CRAG graph with `rewrite_query -> web_search` rendered inside `05_query_rewrite.ipynb`._

#### Step 15: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke(
    {
        "question": "Recent AI news",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_docs": [],   # ✅ added
        "answer": "",
    }
)

print("VERDICT:", res["verdict"])
print("REASON:", res["reason"])
print("\nOUTPUT:\n", res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

#### Step 16: Inspect res['web_query']

```python
# Inspect res['web_query']
res['web_query']
```

- Inspect res['web_query'].

#### Step 17: Sample queries for testing Correct, Incorrect, and Ambiguous paths

```python
# Sample queries for testing Correct, Incorrect, and Ambiguous paths
# Bias variance tradeoff
# AI news from last week
# What are attention mechanisms and why are they important in current models?
```

- Sample queries for testing Correct, Incorrect, and Ambiguous paths.

## Handling Ambiguous Knowledge: Merging Internal & External Context

In Corrective RAG (CRAG), an `Ambiguous` verdict occurs when retrieved chunks score between the lower (`0.3`) and upper (`0.7`) thresholds (e.g., _"Batch Normalization vs Layer Normalization"_, where only Batch Normalization appears in the textbooks). Rather than maintaining a separate branch, LangGraph state lets `Ambiguous` share the web-search path:

- **Web Search Trigger**: Both `Incorrect` and `Ambiguous` route through `rewrite_query -> web_search` to populate `state["web_docs"]`.
- **Knowledge Merging & Refinement**: Inside `refine`, `Ambiguous` merges internal `good_docs` (`score > 0.3`) with external `web_docs`, decomposing and filtering both together into a unified `refined_context`.
- **Final Generation**: The `generate` node synthesizes an accurate response grounded in both internal textbook knowledge and external web context.

![Figure 25: CRAG Ambiguity Context Flow](images/crag_ambiguity_context_flow.png)
_Merging `good_docs` and `web_docs` inside `refine` for `AMBIGUOUS` queries._

### Code Walkthrough: Complete CRAG with Ambiguous Merging (`06_ambiguous.ipynb`)

The notebook [`06_ambiguous.ipynb`](06_ambiguous.ipynb) completes the CRAG paper architecture by merging internal `good_docs` and external `web_docs` inside `refine` when `verdict == "AMBIGUOUS"`.

#### Step 1: Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries

```python
# Import LangGraph, LangChain, FAISS, Pydantic, and Gemini/OpenAI libraries
from typing import List, TypedDict, Literal
from pydantic import BaseModel
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
# If using OpenAI (ChatOpenAI + OpenAIEmbeddings)
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# If using Gemini (ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings)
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

from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()
```

- Imports LangGraph (`StateGraph`, `START`, `END`), FAISS, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryRateLimiter`, and `load_dotenv`.
- Provides clean toggles for OpenAI (`ChatOpenAI` / `OpenAIEmbeddings`), Google Gemini (`ChatGoogleGenerativeAI`), and local `HuggingFaceEmbeddings`.

#### Step 2: Load the three ML and deep learning PDF textbooks

```python
# Load the three ML and deep learning PDF textbooks
docs = (
    PyPDFLoader("./documents/book1.pdf").load()
    + PyPDFLoader("./documents/book2.pdf").load()
    + PyPDFLoader("./documents/book3.pdf").load()
)
```

- Loads all pages from the three ML/DL textbook PDFs (`book1.pdf`, `book2.pdf`, `book3.pdf`) into `docs`.

#### Step 3: Split loaded PDFs into overlapping chunks and clean encoding artifacts

```python
# Split loaded PDFs into overlapping chunks and clean encoding artifacts
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
```

- Splits the loaded PDFs into 900-character chunks with 150-character overlap.
- Strips invalid Unicode surrogates from PDF text extraction to prevent encoding errors.

#### Step 4: Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever

```python
# Initialize embeddings (OpenAI, Gemini, or local HuggingFace), build/load FAISS index, and create retriever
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
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

- Configures `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` locally (with `OpenAIEmbeddings` and `GoogleGenerativeAIEmbeddings` kept commented as options).
- Loads the cached `./faiss_index` if present, or embeds `chunks`, builds the FAISS vector store, and saves it locally.
- Exposes `retriever` returning the top-4 semantically similar chunks per query.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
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

- Configures `InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1)` (~12 RPM) to stay safely below the Gemini Free Tier 15 RPM limit.
- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash", rate_limiter=rate_limiter)` (with `ChatOpenAI` kept commented).

#### Step 6: Set upper and lower relevance score thresholds for evaluation

```python
# Set upper and lower relevance score thresholds for evaluation
UPPER_TH = 0.7
LOWER_TH = 0.3
```

- Defines `UPPER_TH = 0.7` and `LOWER_TH = 0.3` as the relevance thresholds separating `CORRECT`, `AMBIGUOUS`, and `INCORRECT` retrievals.

#### Step 7: Define LangGraph State schema for the CRAG pipeline

```python
# Define LangGraph State schema for the CRAG pipeline
class State(TypedDict):
    question: str

    docs: List[Document]
    good_docs: List[Document]

    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_query: str

    web_docs: List[Document]

    answer: str
```

- Defines the LangGraph `State` `TypedDict` holding `question`, raw `docs`, filtered `good_docs`, `verdict`, and `reason`.
- Tracks refinement fields (`strips`, `kept_strips`, `refined_context`), external search state (`web_query`, `web_docs` when enabled), and final `answer`.

#### Step 8: Define retrieve node to fetch top matching chunks from FAISS

```python
# Define retrieve node to fetch top matching chunks from FAISS
def retrieve_node(state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}
```

- Invokes `retriever.invoke(state["question"])` and stores the top-4 chunks in `docs`.

#### Step 9: Define retrieval evaluator schema, prompt, and scoring node

```python
# Define retrieval evaluator schema, prompt, and scoring node
class DocEvalScore(BaseModel):
    score: float
    reason: str

doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    scores: List[float] = []
    good: List[Document] = []

    for d in state["docs"]:
        out = doc_eval_chain.invoke({"question": q, "chunk": d.page_content})
        scores.append(out.score)

        # Keep any doc above LOWER_TH as "weakly relevant"
        if out.score > LOWER_TH:
            good.append(d)

    # CORRECT: at least one doc > UPPER_TH
    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    # INCORRECT: all docs < LOWER_TH
    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}.",
        }

    # AMBIGUOUS: otherwise
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}.",
    }
```

- Defines the `DocEvalScore` Pydantic schema (`score: float`, `reason: str`) and strict evaluation prompt.
- Scores every retrieved chunk individually against `question`, keeps chunks scoring `> LOWER_TH` (`0.3`) in `good_docs`, and assigns `CORRECT`, `INCORRECT`, or `AMBIGUOUS`.

#### Step 10: Define knowledge refinement helpers and refine node (decompose, filter, recombine)

```python
# Define knowledge refinement helpers and refine node (decompose, filter, recombine)
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:
    q = state["question"]

    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:  # AMBIGUOUS
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = "\n\n".join(d.page_content for d in docs_to_use).strip()

    strips = decompose_to_sentences(context)

    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }
```

- Defines `decompose_to_sentences` and `KeepOrDrop` (`keep: bool`) structured relevance filtering (`filter_chain`).
- Selects the active document source (`good_docs`, `web_docs`, or merged `good_docs + web_docs` in `AMBIGUOUS` mode), filters strips sentence-by-sentence, and builds `refined_context`.

#### Step 11: Define query-rewriting node to optimize queries for web search

```python
# Define query-rewriting node to optimize queries for web search
class WebQuery(BaseModel):
    query: str

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6–14 words).\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), add a constraint like (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)

def rewrite_query_node(state: State) -> State:
    out = rewrite_chain.invoke({"question": state["question"]})
    return {"web_query": out.query}

tavily = TavilySearchResults(max_results=5)

def web_search_node(state: State) -> State:
    q = state.get("web_query") or state["question"]
    results = tavily.invoke({"query": q})

    web_docs: List[Document] = []
    for r in results or []:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}
```

- Defines the `WebQuery` Pydantic schema and `rewrite_prompt` to convert conversational questions into concise 6–14 word search queries (adding recency terms like `last 30 days` when implied).
- Stores the optimized search string in `state["web_query"]`.
- Also executes `TavilySearchResults` in `web_search_node` using the rewritten `web_query` and wraps results as LangChain `Document` objects.

#### Step 12: Define answer prompt and generation node

```python
# Define answer prompt and generation node
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke({"question": state["question"], "context": state["refined_context"]})
    return {"answer": out.content}
```

- Combines the user `question` with the active context (`refined_context` or joined `docs`) via `answer_prompt` and invokes `llm` to produce `answer`.

#### Step 13: Define fallback nodes and conditional routing logic after evaluation

```python
# Define fallback nodes and conditional routing logic after evaluation
def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    else:
        return "rewrite_query"
```

- Defines conditional routing (`route_after_eval`) based on `verdict` (`CORRECT` -> `refine`; `INCORRECT` / `AMBIGUOUS` -> `rewrite_query` / `web_search` / placeholder).

#### Step 14: Build, connect, and compile the Corrective RAG LangGraph workflow

```python
# Build, connect, and compile the Corrective RAG LangGraph workflow
g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)

g.add_node("rewrite_query", rewrite_query_node)
g.add_node("web_search", web_search_node)

g.add_node("refine", refine)
g.add_node("generate", generate)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "rewrite_query": "rewrite_query",
    },
)

# non-correct path
g.add_edge("rewrite_query", "web_search")
g.add_edge("web_search", "refine")

# correct path already goes to refine
g.add_edge("refine", "generate")
g.add_edge("generate", END)

app = g.compile()

app
```

- Registers all CRAG nodes on `StateGraph(State)` and wires conditional evaluation edges and refinement/generation flow.
- Compiles `app` and renders the compiled LangGraph diagram.

![Figure 26: Complete compiled CRAG graph (`retrieve -> eval_each_doc -> refine / rewrite_query -> web_search -> refine -> generate`) rendered inside `06_ambiguous.ipynb`.](images/06_ambiguous_graph.png)
_Complete compiled CRAG graph (`retrieve -> eval_each_doc -> refine / rewrite_query -> web_search -> refine -> generate`) rendered inside `06_ambiguous.ipynb`._

#### Step 15: Run the Corrective RAG workflow on a sample query

```python
# Run the Corrective RAG workflow on a sample query
res = app.invoke(
    {
        "question": "Batch normalization vs layer normalization",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_query": "",
        "web_docs": [],
        "answer": "",
    }
)

print("VERDICT:", res["verdict"])
print("REASON:", res["reason"])
print("WEB_QUERY:", res["web_query"])
print("\nOUTPUT:\n", res["answer"])
```

- Runs the compiled CRAG graph on a test query and prints the verdict, reason, and generated `answer`.

## Conclusion: Comparing our implementation to the Original Paper

This modular LangGraph implementation closely aligns with the core principles of the original Corrective RAG (CRAG) research paper:

- **Architecture Fidelity**: Maps the full three-way classification logic (`Correct`, `Incorrect`, `Ambiguous`), routing queries to internal refinement, external web search, or merged hybrid refinement.
- **Knowledge Handling**: Applies sentence-level Knowledge Refinement to both local chunks and Tavily web search results, eliminating blind trust.
- **Deviations from the Paper**: While the original paper uses a specialized fine-tuned `T5-large` (770M-parameter) transformer for retrieval evaluation and strip filtration, this implementation uses a general-purpose structured-output `ChatOpenAI` model because the authors' fine-tuned weights are not publicly accessible.

![Figure 27: CRAG Implementation Comparison Infographic](images/crag_implementation_comparison_infographic.png)
_Comparison between the original CRAG paper (`T5-large`) and this LangGraph implementation._

## Final Thoughts and Key Takeaways

Building **Corrective RAG (CRAG)** from first principles in LangGraph demonstrates how to turn fragile, "blind-trust" RAG pipelines into resilient, self-correcting systems:

- **Eliminate Blind Trust**: Never assume semantic search always returns relevant chunks; evaluate every retrieved document against the query before passing context to the generator.
- **Threshold-Driven 3-Way Routing**: Use explicit upper and lower thresholds (`0.7` and `0.3`) to classify retrievals cleanly into `CORRECT`, `INCORRECT`, and `AMBIGUOUS` paths.
- **Sentence-Level Knowledge Refinement**: Decompose chunks into sentence strips and filter out off-topic lines so both local textbook chunks and external Tavily search snippets remain noise-free.
- **Query Rewriting & Hybrid Merging**: Rewrite underspecified conversational questions before searching the web, and merge `good_docs` with `web_docs` whenever local knowledge is only partially sufficient (`AMBIGUOUS`).
- **Practical Rate-Limiting & Local Caching**: Combining local `HuggingFaceEmbeddings`, one-time `FAISS.save_local` caching, and `InMemoryRateLimiter` keeps multi-step evaluation and refinement smooth and cost-free on Gemini Free Tier quotas.
