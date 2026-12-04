# Long Term Memory in LangGraph

## Overview

This guide explores how to implement **Long-Term Memory (LTM)** in LangGraph so AI agents can remember user identity, preferences, ongoing projects, and durable facts **across separate conversation threads and sessions**.

While Short-Term Memory (via checkpointers like `InMemorySaver` or `PostgresSaver`) keeps message history scoped to a single `thread_id`, LangGraph's Store API (`BaseStore`) enables persistent, user-scoped cross-thread memory that survives across new chats and even application restarts.

Key topics covered include:

- **Short-Term Memory vs. Long-Term Memory**: Why checkpointers handle single-thread dialogue while Stores manage cross-thread knowledge.
- **LangGraph Store API (`BaseStore` & `InMemoryStore`)**: Organizing data with tuple namespaces, keys, and JSON payloads, performing CRUD operations (`put`, `get`, `search`), and enabling vector-indexed **semantic search**.
- **Reading Memories for Personalization**: Injecting stored user profile details into the system prompt at runtime.
- **Autonomous Memory Creation & Deduplication**: Using LLMs with Pydantic structured outputs (`with_structured_output`) to decide _what_ to remember and prevent storing duplicate facts (`is_new`).
- **Merged Read + Write Chatbot Workflow**: Combining a `remember` node and a `chat` node (`START -> remember -> chat -> END`).
- **Production Persistence with PostgreSQL (`PostgresStore`)**: Running PostgreSQL 16 via Docker Compose and verifying long-term memory survival across restarts.

---

## Why Long-Term Memory? (Multi-Thread Context & Personalization)

In real-world AI assistants (like ChatGPT), users create separate conversation threads for completely different topics over time:

- **Thread 1 (Technical Chat)**: The user discusses LangChain and mentions they are a programmer who prefers Python.
- **Thread 2 (Travel Planning)**: The user mentions planning a trip or move to Mumbai in two months.
- **Thread 3 (Deep Reflections)**: The user talks about philosophy or spirituality.

![Figure 1: Multi-Thread AI Assistant Conversations (Tech Talk, Travel Plans, Deep Thoughts)](images/ai_assistant_multi_thread_chat_example.png)

Important facts about a user do **not** live inside one single chat window—they are scattered across multiple independent threads. If you only rely on thread-scoped short-term memory, closing a thread means those insights are unreachable in future sessions.

By introducing a persistent **Memory Store (Database)**:

1. On every incoming user turn, the system not only answers the prompt but also inspects whether the message reveals durable information worth remembering—extracting and saving it into the persistent store.
2. When generating future replies—even in a brand-new thread—the LLM checks the store for relevant user context. For instance, if the user asks _"Write code for a Fibonacci series"_, retrieving `"User prefers Python"` lets the assistant automatically respond with a Python implementation without needing to ask again.

![Figure 2: Why Long-Term Memory? (Multi-Thread Context & Personalization)](images/why_long_term_memory_multi_thread_context_and_personalization.png)

---

## Short-Term Memory vs. Long-Term Memory in LangGraph

![Figure 3: Short-Term Memory vs. Long-Term Memory in LangGraph](images/short_term_memory_vs_long_term_memory_in_langgraph.png)

Understanding when to use a **Checkpointer** versus a **Store** is central to designing stateful LangGraph applications:

| Dimension             | Short-Term Memory (`Checkpointer`)                        | Long-Term Memory (`BaseStore`)                                                |
| :-------------------- | :-------------------------------------------------------- | :---------------------------------------------------------------------------- |
| **Scope**             | Thread-scoped (`thread_id`)                               | Cross-thread (e.g., `("user", user_id, "details")` namespace)                 |
| **Primary Data**      | Turn-by-turn conversation history & graph state snapshots | Durable user facts, preferences, profile attributes, ongoing projects         |
| **How It Updates**    | Automatic at every graph superstep                        | Explicit inside nodes (`store.put(...)`, `store.search(...)`, `get()`)        |
| **Built-In Backends** | `InMemorySaver`, `PostgresSaver`, `SqliteSaver`           | `InMemoryStore`, `PostgresStore`, `RedisStore`                                |
| **Semantic Lookup**   | Not built-in (sequential state history per thread)        | Supported via `index={"embed": ..., "dims": ...}` + `store.search(query=...)` |

---

## Core Architecture of LangGraph Memory Stores (`BaseStore`)

![Figure 4: Core Architecture of LangGraph Memory Stores (`BaseStore`)](images/core_architecture_of_langgraph_memory_stores_basestore.png)

In LangGraph, the Memory Store concept is built around an **abstract base class** called **`BaseStore`** (inheriting from Python's `ABC`). `BaseStore` defines the standard interface for creating, searching, retrieving, editing, and deleting long-term memories.

Three concrete store implementations inherit from `BaseStore`:

- **`InMemoryStore`**: Stores memories in local **RAM**. Volatile (lost when the Python kernel or process restarts) and not suitable for production, but ideal for fast prototyping and learning.
- **`PostgresStore`**: Stores memories durably in a **PostgreSQL** database—built for production-grade agentic systems.
- **`RedisStore`**: Production-grade implementation that persists memories in **Redis**.

Every stored memory inside a `BaseStore` consists of three parts:

1. **Namespace** (`tuple[str, ...]`): A hierarchical folder-like path—similar to organizing files inside **Google Drive folders**—used to partition memories cleanly across users and categories. For example:
   - `("users", "u1")` and `("users", "u2")` separate memories per user.
   - Nested sub-folders such as `("users", "u1", "profile")` (name, profession, age, gender) and `("users", "u1", "preferences")` (dark mode, Python preference) keep structured categories organized.
   - Always pass namespaces as Python tuples of strings (`tuple[str, ...]`).
2. **Key** (`str`): A unique identifier for an item within that namespace (such as `"1"`, `"profile_1"`, or `str(uuid.uuid4())`).
3. **Value** (`dict`): A JSON-serializable dictionary holding the memory payload (e.g., `{"data": "User prefers dark mode"}`).

Core operations exposed on any `BaseStore`:

- **`store.put(namespace, key, value)`**: Inserts or updates a memory item under the specified namespace and key.
- **`store.get(namespace, key)`**: Fetches a single `Item` directly when you already know its exact namespace and key, returning metadata (`namespace`, `key`, `value`, `created_at`, `updated_at`).
- **`store.search(namespace)`**: Returns all items inside a namespace, or—when configured with an embedding index—performs semantic similarity search via `store.search(namespace, query="...", limit=k)`.

---

## LangGraph Store Basics & Semantic Search

![Figure 5: LangGraph Store Basics & Semantic Search](images/langgraph_store_basics_and_semantic_search.png)

Before integrating long-term memory into a chatbot graph, it helps to understand how LangGraph stores, partitions, and queries memories directly:

- **Namespace Isolation**: Using tuple paths such as `("user", "u1")` and `("user", "u2")` partitions memories cleanly per user so different users never leak context into each other's prompts.
- **Exact Retrieval (`get`) vs. Full Scan (`search`)**:
  - `store.get(namespace, key)` fetches one specific record when you already know its exact key.
  - Plain `store.search(namespace)` returns **every** item stored under that namespace.
- **Why Semantic Search Matters**: If a user already has `100` stored memories (name, profession, coding language, UI theme, upcoming Mumbai travel plan, etc.) and opens a conversation about their **Mumbai trip**, injecting all `100` memories into the prompt clutters the LLM's context window and degrades answer quality.
- **Vector-Indexed Lookup**: Passing `index={"embed": embedding_model, "dims": ...}` (e.g., `3072` for Gemini `models/gemini-embedding-001` or `1536` for OpenAI `text-embedding-3-small`) to `InMemoryStore(...)` automatically embeds each memory payload. Calling `store.search(namespace, query="...", limit=k)` then ranks stored facts by **meaning** and returns only the top `k` most relevant items.

### Code Walkthrough: Store CRUD & Semantic Search (`01_long_term_memory_basics.ipynb`)

The notebook [`01_long_term_memory_basics.ipynb`](01_long_term_memory_basics.ipynb) demonstrates standalone `InMemoryStore` operations in two stages: first basic CRUD and multi-user namespace isolation (`u1` vs. `u2`), and then embedding-backed semantic search using `GoogleGenerativeAIEmbeddings` (with `OpenAIEmbeddings` included as a toggle).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│        NOTEBOOK FLOW: InMemoryStore CRUD & EMBEDDING SEMANTIC SEARCH        │
└─────────────────────────────────────────────────────────────────────────────┘

  Part A: Basic Store Operations (No Embedding Index)
    InMemoryStore() ──► put(("user", "u1"), ...) & put(("user", "u2"), ...)
      ├─ store.get(namespace2, "2")   ──► Single Item with timestamps
      └─ store.search(namespace2)     ──► All items in ("user", "u2")

  Part B: Semantic Search (With GoogleGenerativeAIEmbeddings / OpenAIEmbeddings)
    InMemoryStore(index=...) ──► put 10 memories under ("users", "u1")
      ├─ query="what is the user currently learning", limit=1 ──► Top 1 match
      └─ query="what are user's preferences", limit=3         ──► Top 3 matches
```

#### Step 1: Import `InMemoryStore`

```python
# Import InMemoryStore from LangGraph
from langgraph.store.memory import InMemoryStore
```

- Imports LangGraph's built-in RAM-backed store implementation (`InMemoryStore`), which implements the `BaseStore` interface.

#### Step 2: Create an `InMemoryStore` Instance

```python
# Create an InMemoryStore instance
store = InMemoryStore()
```

- Creates an empty in-memory store instance without a vector index for basic key/namespace operations.

#### Step 3: Define a Tuple Namespace for User `u1`

```python
# Define a tuple namespace for user u1
namespace = ("user", "u1")
```

- Uses a tuple of strings `("user", "u1")` to isolate memories belonging to user `u1`.

#### Step 4: Add Memories for User `u1` (`store.put`)

```python
# Add memories for user u1 under namespace
store.put(namespace, "1", {"data": "User likes pizza"})
store.put(namespace, "2", {"data": "User prefers dark mode"})
```

- Inserts two JSON-serializable memory dictionaries under keys `"1"` and `"2"` inside `("user", "u1")`.

#### Step 5: Create `namespace2` for User `u2` and Add Memories

```python
# Create namespace2 for user u2 and add memories
namespace2 = ("user", "u2")

# Add memories
store.put(namespace2, "1", {"data": "User likes pasta"})
store.put(namespace2, "2", {"data": "User prefers grid style navigation"})
```

- Stores completely separate facts under `("user", "u2")`, keeping `u1` and `u2` isolated even though both reuse keys `"1"` and `"2"`.

#### Step 6: Fetch a Single Memory Item by Exact Key (`store.get`)

```python
# Fetch a single memory item by namespace and exact key
store.get(namespace2, "2")
```

- **Output**:
  `Item(namespace=['user', 'u2'], key='2', value={'data': 'User prefers grid style navigation'}, created_at='2026-12-04T17:02:31.436055+00:00', updated_at='2026-12-04T17:02:31.436056+00:00')`
- Returns the full `Item` wrapper including `.namespace`, `.key`, `.value`, `.created_at`, and `.updated_at`.

#### Step 7: Retrieve All Memories in `namespace2` (`store.search`)

```python
# Retrieve and print all memories under namespace2
items = store.search(namespace2)

for item in items:
    print(item.value)
```

- **Output**:
  - `{'data': 'User likes pasta'}`
  - `{'data': 'User prefers grid style navigation'}`
- Without a `query` argument, `store.search(namespace2)` returns every memory stored under `("user", "u2")`.

#### Step 8: Import Embedding & Environment Libraries

```python
# Import embedding libraries, load environment variables, and initialize the embedding model
# If using OpenAIEmbeddings
# from langchain_openai import OpenAIEmbeddings

# If using GoogleGenerativeAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
```

- Imports `GoogleGenerativeAIEmbeddings` (with `OpenAIEmbeddings` kept commented as a toggle) and `load_dotenv`.

#### Step 9: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads `GOOGLE_API_KEY` (or `OPENAI_API_KEY`) from `.env` into the process environment.

#### Step 10: Initialize the Embedding Model (OpenAI or Gemini)

```python
# Initialize the embeddings model (OpenAI or Gemini)
# If using OpenAIEmbeddings
# Initialize OpenAIEmbeddings
# embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# If using GoogleGenerativeAIEmbeddings
# Initialize GoogleGenerativeAIEmbeddings
embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
```

- Initializes `models/gemini-embedding-001` (`3072`-dimensional embeddings) as `embedding_model`, with OpenAI's `text-embedding-3-small` (`1536`-dimensional) ready as a one-comment switch.

#### Step 11: Create a Vector-Indexed `InMemoryStore`

```python
# Create a vector-indexed InMemoryStore for semantic search
# If using OpenAIEmbeddings (text-embedding-3-small -> dims=1536)
# store = InMemoryStore(index={'embed': embedding_model, 'dims': 1536})

# If using GoogleGenerativeAIEmbeddings (models/gemini-embedding-001 -> dims=3072)
store = InMemoryStore(index={'embed': embedding_model, 'dims': 3072})
```

- Configures `InMemoryStore` with `index={'embed': embedding_model, 'dims': 3072}` so every newly written memory is embedded automatically for semantic similarity search.

#### Step 12: Define a Namespace for Semantic Search Memories

```python
# Define a tuple namespace for semantic search memories
namespace = ('users', 'u1')
```

- Defines the target tuple namespace `('users', 'u1')` for the semantic lookup test.

#### Step 13: Store 10 Diverse User Memories

```python
# Store 10 diverse user memories that are automatically embedded
store.put(namespace, "1", {"data": "User prefers concise answers over long explanations"})
store.put(namespace, "2", {"data": "User likes examples in Python"})
store.put(namespace, "3", {"data": "User usually works late at night"})
store.put(namespace, "4", {"data": "User prefers dark mode in applications"})
store.put(namespace, "5", {"data": "User is learning machine learning"})
store.put(namespace, "6", {"data": "User dislikes overly theoretical explanations"})
store.put(namespace, "7", {"data": "User prefers step-by-step reasoning"})
store.put(namespace, "8", {"data": "User is based in India"})
store.put(namespace, "9", {"data": "User likes real-world analogies"})
store.put(namespace, "10", {"data": "User prefers bullet points over paragraphs"})
```

- Inserts 10 distinct memories covering formatting preferences, coding language, schedule, location, and learning topics—each embedded automatically on `put(...)`.

#### Step 14: Search for the Top-1 Semantic Match

```python
# Search for the top-1 semantically matching memory
items = store.search(namespace, query="what is the user currently learning", limit=1)

for item in items:
    print(item.value)
```

- **Output**: `{'data': 'User is learning machine learning'}`
- Semantic ranking matches the meaning of `"currently learning"` directly to key `"5"` without needing exact keyword overlap.

#### Step 15: Search for the Top-3 Semantic Matches

```python
# Search for the top-3 semantically matching preference memories
items = store.search(namespace, query="what are user's preferences", limit=3)

for item in items:
    print(item.value)
```

- **Output**:
  - `{'data': 'User prefers step-by-step reasoning'}`
  - `{'data': 'User prefers bullet points over paragraphs'}`
  - `{'data': 'User prefers dark mode in applications'}`
- Setting `limit=3` retrieves the top 3 preference memories most semantically aligned with `"what are user's preferences"`.

---

## Limitations of Standalone Memory Stores

![Figure 6: Limitations of Standalone Memory Stores](images/limitations_of_standalone_memory_stores.png)

While `InMemoryStore` and semantic search cover raw storage and vector-based retrieval, standalone store scripts fall short for building a real conversational assistant:

- **Manual & Disconnected Execution**: `store.put(...)` and `store.search(...)` run manually in isolated code cells rather than automatically inside a LangGraph agent loop.
- **No Automatic Fact Extraction**: Standalone calls cannot inspect incoming user messages to filter out casual chitchat, extract durable personal facts, or prevent duplicate entries automatically.
- **No Dynamic Prompt Personalization**: Retrieved memories are not yet wired into a `SystemMessage` or bound to a graph runtime via `store: BaseStore` and `RunnableConfig` (`user_id`), so the LLM cannot automatically personalize its replies across turns.

To bridge this gap, the next stage integrates the memory store directly inside a LangGraph chatbot workflow.

---

## Chatbot Integration Stages

![Figure 7: Chatbot Integration Stages](images/chatbot_integration_stages.png)

To move from a standalone `InMemoryStore` script to an autonomous memory-enabled assistant inside LangGraph, a chatbot integrates long-term memory through two distinct responsibilities—**reading** context for personalization and **writing** new durable facts without duplicates:

- **Store Injection in Nodes (`store: BaseStore`)**: Compiling a graph with `builder.compile(store=store)` lets any node accept `store: BaseStore` and `config: RunnableConfig`, reading `config["configurable"]["user_id"]` to scope memories by user rather than by `thread_id`.
- **Reading for Personalization**: Before calling the chat LLM, `chat_node` fetches user memories from `("user", user_id, "details")` and formats them into a `SystemMessage` so responses address the user by name, adapt to their preferred language/style, and reference active projects.
- **Autonomous Structured Extraction**: Instead of manually calling `store.put(...)`, an extraction LLM configured with `.with_structured_output(MemoryDecision)` inspects the latest user message, ignores casual chitchat (`should_write=False`), and emits concise atomic sentences (`str(uuid.uuid4())`).
- **Deduplication (`is_new`)**: Before writing, the extractor compares the user's message against existing memories in the store and sets `is_new=False` for facts whose meaning is already known—preventing duplicate bloat.
- **Merged Read + Write Pipeline**: Putting a `remember` node ahead of `chat` (`START -> remember -> chat -> END`) ensures new facts stated in the current turn are saved **immediately** and picked up by `chat_node` in the very same invocation.

### Code Walkthrough: Progressive Chatbot Integration (`02_long_term_memory_implementation.ipynb`)

The notebook [`02_long_term_memory_implementation.ipynb`](02_long_term_memory_implementation.ipynb) builds the complete assistant across four incremental iterations:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│             PROGRESSIVE LTM CHATBOT IMPLEMENTATION STAGES                   │
└─────────────────────────────────────────────────────────────────────────────┘

  Stage 1: Read-Only LTM      Seed store manually ──► START -> chat -> END
  Stage 2: Write-Only LTM     Extract MemoryDecision ──► START -> remember -> END
  Stage 3: Deduplicated Write Extract MemoryItem(is_new) ──► skip duplicates
  Stage 4: Merged Read+Write  START -> remember -> chat -> END (Full Agent)
```

#### Chatbot Reading Existing Memories (Read-Only LTM)

Pre-seeded facts under `("user", user_id, "details")` are fetched inside `chat_node` via `store: BaseStore` and injected into `SYSTEM_PROMPT_TEMPLATE`:

##### Step 1: Import Required Libraries

```python
# Import LangGraph, InMemoryStore, LLM, and environment libraries
from dotenv import load_dotenv

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore
```

- Imports `ChatGoogleGenerativeAI` (with `ChatOpenAI` kept commented as an alternative), `RunnableConfig`, `SystemMessage`, `StateGraph`, `InMemoryStore`, and `BaseStore`.

##### Step 2: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads `GOOGLE_API_KEY` (or `OPENAI_API_KEY`) from `.env`.

##### Step 3: Seed Shubham's Initial Profile Memories

```python
# Create InMemoryStore and seed Shubham's initial profile memories
store = InMemoryStore()

user_id = "u1"

# Store user details under a tuple namespace
user_details = ("user", user_id, "details")

store.put(user_details, "profile_1", {"data": "Name: Shubham"})
store.put(user_details, "profile_2", {"data": "Profession: Full Stack AI Engineer"})
store.put(user_details, "preference_1", {"data": "Prefers concise answers"})
store.put(user_details, "preference_2", {"data": "Likes examples in Python"})
store.put(user_details, "project_1", {"data": "Writes technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP"})
```

- Manually seeds 5 profile, preference, and Medium-writing memories under `("user", "u1", "details")`.

##### Step 4: Define Personalized System Prompt Template

```python
# Define personalized system prompt template with memory placeholder
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored
assistance that reflects the user’s preferences, context, and past interactions.

If the user’s name or relevant personal context is available, always personalize your responses by:
    – Always Address the user by name (e.g., "Sure, Shubham...") when appropriate
    – Referencing known projects, tools, or preferences (e.g., "your Medium articles on FastAPI, LangGraph, and MCP")
    – Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible. For example, instead of "In TypeScript apps..."
say "Since your project is built with TypeScript..."

Use personalization especially in:
    – Greetings and transitions
    – Help or guidance tailored to tools and frameworks the user uses
    – Follow-up messages that continue from past context

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest 3 relevant further questions based on the current response and user profile

The user’s memory (which may be empty) is provided as: {user_details_content}
"""
```

- Uses `{user_details_content}` as a runtime placeholder so retrieved long-term facts shape greetings, Python/FastAPI/LangGraph references, and 3 suggested follow-up questions.

##### Step 5: Initialize the Chat Model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `llm` using `ChatGoogleGenerativeAI(model="gemini-2.5-flash")`.

##### Step 6: Define `chat_node` to Inject Retrieved Memories

```python
# Define chat_node to read user memories and inject them into SystemMessage
def chat_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

    user_id = config["configurable"]["user_id"]

    # Read-only: fetch user details memory (no writes)
    user_details = ("user", user_id, "details")
    items = store.search(user_details)

    # Convert memory items into a string blob for {user_details_content}
    # Keep it dead simple for teaching.
    if items:
        user_details_content = "\n".join(f"- {it.value.get('data', '')}" for it in items)
    else:
        user_details_content = ""  # prompt says it may be empty

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        user_details_content=user_details_content
    )

    system_msg = SystemMessage(content=system_prompt)

    response = llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}
```

- Reads `user_id` from `config["configurable"]["user_id"]`, searches `("user", user_id, "details")`, and prepends the formatted `SystemMessage` ahead of `state["messages"]`.

##### Step 7: Build, Compile, and Visualize Read-Only LTM Graph

```python
# Build, compile, and visualize read-only LTM graph with store
builder = StateGraph(MessagesState)
builder.add_node("chat", chat_node)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

graph = builder.compile(store=store)

graph
```

![Figure 8: Compiled Read-Only LTM Graph Topology (`__start__ -> chat -> __end__`)](images/02_long_term_memory_implementation_graph_1.png)
_Compiled read-only LTM graph (`__start__ -> chat -> __end__`) rendered inside `02_long_term_memory_implementation.ipynb`._

- Compiling with `builder.compile(store=store)` injects `store` automatically into `chat_node`.

##### Step 8: Run Read-Only LTM Demo for User `u1`

```python
# Run read-only LTM demo for user u1
config = {"configurable": {"user_id": "u1"}}

result = graph.invoke(
    {"messages": [{"role": "user", "content": "Explain gen ai in simple terms."}]},
    config,
)

print(result["messages"][-1].content)
```

- **Output**: Greets `"Hey Shubham!"`, explains GenAI using a concise Python Markov-chain snippet referencing FastAPI backend boilerplate and RAG pipelines, and ends with 3 tailored follow-up suggestions (including mapping it out for a Medium article and LangChain structured outputs).

#### Chatbot Creating New Memories (Write-Only LTM)

Next, instead of manually seeding `store.put(...)`, an extraction LLM evaluates each user message via a Pydantic `MemoryDecision` schema and stores extracted atomic facts with `uuid.uuid4()` keys:

##### Step 1: Import Libraries & Load `.env`

```python
# Import LangGraph, Pydantic, InMemoryStore, and LLM libraries
from dotenv import load_dotenv
load_dotenv()

import uuid
from typing import List
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore
```

##### Step 2: Initialize an Empty `InMemoryStore`

```python
# Initialize an empty InMemoryStore for memory extraction demo
store = InMemoryStore()
```

##### Step 3: Initialize the Extraction LLM

```python
# Initialize the memory extraction LLM (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# extractor_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
extractor_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
```

- Uses `temperature=0` for consistent, deterministic fact extraction.

##### Step 4: Define `MemoryDecision` Pydantic Schema

```python
# Define Pydantic schema for memory write decision and atomic facts
class MemoryDecision(BaseModel):
    should_write: bool = Field(description="Whether to store any memories")
    memories: List[str] = Field(default_factory=list, description="Atomic user memories to store")
```

##### Step 5: Bind Schema With `.with_structured_output(MemoryDecision)`

```python
# Bind MemoryDecision schema to extractor_llm for structured output
memory_extractor = extractor_llm.with_structured_output(MemoryDecision)
```

##### Step 6: Define `remember_only_node`

```python
# Define remember_only_node to extract and store durable user memories
def remember_only_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

    user_id = config["configurable"]["user_id"]

    namespace = ("user", user_id, "details")

    # take latest user message
    last_msg = state["messages"][-1].content

    # LLM decides what to store
    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(
                content=(
                    "Extract LONG-TERM memories from the user's message.\n"
                    "Only store stable, user-specific info (identity, preferences, ongoing projects).\n"
                    "Do NOT store transient info.\n"
                    "Return should_write=false if nothing is worth storing.\n"
                    "Each memory should be a short atomic sentence."
                )
            ),
            {"role": "user", "content": last_msg},
        ]
    )

    # Write to store (LTM)
    if decision.should_write:
        for mem in decision.memories:
            store.put(namespace, str(uuid.uuid4()), {"data": mem})

    # IMPORTANT: we are NOT using memory, not even responding with the LLM.
    # We just return a fixed acknowledgement.
    return {"messages": [{"role": "assistant", "content": "Noted."}]}
```

- Filters out transient chitchat (`should_write=False`), persists atomic facts with `uuid.uuid4()` keys, and returns a fixed `"Noted."` acknowledgment.

##### Step 7: Build, Compile, and Visualize Write-Only LTM Graph

```python
# Build, compile, and visualize write-only LTM graph with store
builder = StateGraph(MessagesState)
builder.add_node("remember", remember_only_node)
builder.add_edge(START, "remember")
builder.add_edge("remember", END)

graph = builder.compile(store=store)

graph
```

![Figure 9: Compiled Write-Only LTM Graph Topology (`__start__ -> remember -> __end__`)](images/02_long_term_memory_implementation_graph_2.png)
_Compiled write-only LTM graph (`__start__ -> remember -> __end__`) rendered inside `02_long_term_memory_implementation.ipynb`._

##### Steps 8–10: Run Three Multi-Turn Extraction Prompts

```python
# Turn 1: Send user introduction to extract and store name
config = {"configurable": {"user_id": "u1"}}

res = graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Shubham"}]}, config)
print("Assistant:", res["messages"][-1].content)

# Turn 2: Share role and Medium writing topics to store new memories
res = graph.invoke({"messages": [{"role": "user", "content": "I am a Full Stack AI Engineer and I write technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP"}]}, config)
print("Assistant:", res["messages"][-1].content)

# Turn 3: Share programming preference to store another memory
res = graph.invoke({"messages": [{"role": "user", "content": "My favorite programming language is Python"}]},config)
print("Assistant:", res["messages"][-1].content)
```

- **Output** (all 3 turns): `Assistant: Noted.`

##### Step 11: Inspect Extracted Memories Stored for `u1`

```python
# Search and print all extracted memories stored for user u1
items = store.search(("user", "u1", "details"))

for item in items:
    print(item.value['data'])
```

- **Output**:
  - `User's name is Shubham`
  - `User is a Full Stack AI Engineer.`
  - `User writes technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP.`
  - `User's favorite programming language is Python`
- **Limitation solved next**: Because `remember_only_node` never reads existing memories before writing, repeating similar messages creates duplicate entries in `store`.

#### Chatbot Creating New Memories (without Duplication)

To prevent duplicate writes, each extracted memory becomes a `MemoryItem(text, is_new)` evaluated against `CURRENT USER DETAILS (existing memories)` inside `MEMORY_PROMPT`:

##### Steps 1–3: Imports, Store & Deduplicating `memory_llm`

```python
# Import LangGraph, Pydantic, InMemoryStore, and LLM libraries
from dotenv import load_dotenv
load_dotenv()

import uuid
from typing import List
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore

# Initialize an empty InMemoryStore for deduplication demo
store = InMemoryStore()

# Initialize the deduplicating memory LLM (OpenAI or Gemini)
# memory_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
memory_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
```

##### Steps 4–7: Upgrade Schemas (`MemoryItem`, `MemoryDecision`) & `MEMORY_PROMPT`

```python
# Define MemoryItem schema with is_new flag for duplicate filtering
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory as a short sentence")
    is_new: bool = Field(description="True if this memory is NEW and should be stored. False if duplicate/already known.")

# Define MemoryDecision schema containing a list of MemoryItem objects
class MemoryDecision(BaseModel):
    should_write: bool = Field(description="Whether to store any memories")
    memories: List[MemoryItem] = Field(default_factory=list, description="Atomic user memories to store")

# Bind MemoryDecision schema to memory_llm for structured extraction
memory_extractor = memory_llm.with_structured_output(MemoryDecision)

# Define system prompt instructing the extractor to skip duplicate facts
MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return an empty list.
"""
```

##### Step 8: Define `chat_creates_memory_node` Filtering `mem.is_new`

```python
# Define chat_creates_memory_node to store only new memories (is_new=True)
def chat_creates_memory_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

    user_id = config["configurable"]["user_id"]

    namespace = ("user", user_id, "details")

    # A) Load existing memories
    existing_items = store.search(namespace)
    existing_texts = [it.value.get("data", "") for it in existing_items if it.value.get("data")]
    user_details_content = "\n".join(f"- {t}" for t in existing_texts) if existing_texts else "(empty)"

    # B) Latest user message
    last_text = state["messages"][-1]

    # C) LLM extracts memories + marks new vs duplicate
    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(content=MEMORY_PROMPT.format(user_details_content=user_details_content)),
            {"role": "user", "content": f"USER MESSAGE:\n{last_text}"},
        ]
    )

    # D) Store ONLY new memories
    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new:
                store.put(namespace, str(uuid.uuid4()), {"data": mem.text})

    return {"messages": [{"role": "assistant", "content": "Noted."}]}
```

##### Steps 9–13: Compile Graph, Test Overlapping Inputs & Verify Deduplication

```python
# Build and compile deduplicating memory graph with store
builder = StateGraph(MessagesState)
builder.add_node("chat", chat_creates_memory_node)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

graph = builder.compile(store=store)

# Set user configuration for u1
config = {"configurable": {"user_id": "u1"}}

# Turn 1: Invoke with Shubham's name
r1 = graph.invoke({"messages": [{"role": "user", "content": "My name is Shubham"}]}, config)
print("Assistant:", r1["messages"][-1].content)

# Turn 2: Repeat name (skipped as duplicate) alongside new Full Stack AI Engineer & Medium facts
r2 = graph.invoke({"messages": [{"role": "user", "content": "My name is Shubham, and I am a Full Stack AI Engineer writing technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP."}]}, config)
print("\nAssistant:", r2["messages"][-1].content)

# Inspect deduplicated memories stored for user u1
for it in store.search(("user", "u1", "details")):
    print(it.value['data'])
```

- **Output**:
  - `The user's name is Shubham.`
  - `Shubham is a Full Stack AI Engineer.`
  - `Shubham writes technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP.`
- Even though Turn 2 repeated `"My name is Shubham"`, `memory_extractor` marked the name as `is_new=False` and stored only the two new facts (`3` total memories instead of `4`).

#### Merged Workflow (`START -> remember -> chat -> END`)

Finally, Stage 4 combines `remember_node` (write + deduplication) and `chat_node` (read + personalized generation) in one end-to-end graph:

```
  START ──► remember_node (reads existing LTM -> extracts & stores NEW memories)
              │
              ▼
            chat_node (searches updated LTM -> injects into SystemMessage -> replies)
              │
              ▼
             END
```

##### Steps 1–8: Imports, Store, Prompts, `memory_llm` & Pydantic Schemas

```python
# Import LangGraph, Pydantic, InMemoryStore, and LLM libraries
from dotenv import load_dotenv
load_dotenv()

import uuid
from typing import List
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore

# Initialize an empty InMemoryStore for merged read-write workflow
store = InMemoryStore()

# Initialize memory extraction LLM (OpenAI or Gemini)
# memory_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
memory_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory")
    is_new: bool = Field(description="True if new, false if duplicate")

class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)

memory_extractor = memory_llm.with_structured_output(MemoryDecision)
```

- Uses `SYSTEM_PROMPT_TEMPLATE` (personalized for `Shubham` and his Medium articles) and `MEMORY_PROMPT` (returning `should_write=false` and an empty list when nothing memory-worthy appears).

##### Steps 9–12: `remember_node`, `chat_llm`, `chat_node` & Graph Visualization

```python
# Define remember_node to extract and save new user memories
def remember_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    # existing memory
    items = store.search(ns)
    existing = "\n".join(it.value["data"] for it in items) if items else "(empty)"

    # last user message
    last_msg = state["messages"][-1].content

    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(content=MEMORY_PROMPT.format(user_details_content=existing)),
            {"role": "user", "content": last_msg},
        ]
    )

    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new:
                store.put(ns, str(uuid.uuid4()), {"data": mem.text})

    return {}  # no message change

# Initialize conversational chat LLM (OpenAI or Gemini)
# chat_llm = ChatOpenAI(model="gpt-4o-mini")
chat_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Define chat_node to read stored memories and generate personalized reply
def chat_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    items = store.search(ns)
    user_details = "\n".join(it.value["data"] for it in items) if items else ""

    system_msg = SystemMessage(
        content=SYSTEM_PROMPT_TEMPLATE.format(
            user_details_content=user_details or "(empty)"
        )
    )

    response = chat_llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

# Build, compile, and visualize START -> remember -> chat -> END graph
builder = StateGraph(MessagesState)
builder.add_node("remember", remember_node)
builder.add_node("chat", chat_node)

builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)

graph = builder.compile(store=store)

graph
```

![Figure 10: Compiled Merged LTM Graph Topology (`__start__ -> remember -> chat -> __end__`)](images/02_long_term_memory_implementation_graph_3.png)
_Compiled merged read+write LTM graph (`__start__ -> remember -> chat -> __end__`) rendered inside `02_long_term_memory_implementation.ipynb`._

##### Steps 13–19: Run Multi-Turn Personalized Conversation & Verify Store Updates

```python
# Set thread-independent user configuration for u1
config = {"configurable": {"user_id": "u1"}}

# Turn 1: Introduce Shubham and verify same-turn memory recall
result = graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Shubham"}]}, config)
result['messages'][-1].content

# Turn 2: Share Full Stack AI Engineer role and Medium writing topics
result = graph.invoke({"messages": [{"role": "user", "content": "I am a Full Stack AI Engineer and write technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP"}]}, config)
print(result['messages'][-1].content)

# Turn 3: Ask a question to verify personalized reply without storing new facts
result = graph.invoke({"messages": [{"role": "user", "content": "Explain GenAI simply"}]}, config)
print(result['messages'][-1].content)

# Verify no redundant memories were written on Turn 3
for it in store.search(("user", "u1", "details")):
    print(it.value["data"])
```

- **Same-turn recall (Turn 1)**: `"Hi, my name is Shubham"` writes `User's name is Shubham.` in `remember_node` before `chat_node` runs, so the immediate reply greets `"Hello Shubham!..."` and offers tailored suggestions.
- **Cumulative personalization (Turn 2)**: Sharing Shubham's Full Stack AI Engineer role and Medium topics adds two new entries (`Shubham is a Full Stack AI Engineer.` and `Shubham writes technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP.`) while replying directly to those frameworks.
- **No spurious writes on general questions (Turn 3)**: Asking `"Explain GenAI simply"` returns a personalized breakdown referencing `LangChain`, `LangGraph`, `Agentic AI`, `MCP`, and upcoming Medium articles—while `store.search(("user", "u1", "details"))` confirms the exact same `3` memories remain (`0` extra writes).
- **Two dedicated LLMs**: `memory_llm` (`temperature=0`) handles deterministic structured memory extraction, while `chat_llm` generates natural conversational replies.

---

## Limitations of In-Memory Chatbot Integration

![Figure 11: Limitations of In-Memory Chatbot Integration](images/limitations_of_in_memory_chatbot_integration.png)

Even after merging autonomous extraction (`remember_node`), deduplication (`is_new`), and personalized generation (`chat_node`), using `InMemoryStore` introduces a critical limitation for real-world deployments:

- **Volatile RAM Storage**: Because `InMemoryStore` keeps all memories exclusively in local Python process RAM, restarting the Jupyter kernel, shutting down the application, or experiencing a server crash permanently wipes every stored fact—re-running `store.search(("user", "u1", "details"))` after a restart returns zero memories.
- **Not Production-Ready**: Real-world agentic systems require user memories to survive application restarts and deployments across days or weeks, making a durable database store such as **`PostgresStore`** (PostgreSQL) or **`RedisStore`** (Redis) essential.

---

## Setting up PostgreSQL using Docker

![Figure 12: Setting up PostgreSQL using Docker](images/setting_up_postgresql_using_docker.png)

Before connecting LangGraph's `PostgresStore`, set up a local PostgreSQL 16 instance using Docker:

1. **Install & Launch Docker Desktop**: Download Docker Desktop and ensure the Docker daemon is running in the background.
2. **Verify Docker CLI**: Run `docker --version` in your terminal to confirm Docker is active.
3. **Configure [`docker-compose.yml`](docker-compose.yml)**: Define the `postgres:16` service with database credentials and port mapping (`"5442:5432"` avoids colliding with any local PostgreSQL service on `5432`):

```yaml
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: postgres
    ports:
      - "5442:5432"
```

4. **Start & Verify Container**: Launch PostgreSQL in detached mode with `docker compose up -d`, then verify the container is up on port `5442` using `docker ps`.
5. **Install Python Packages**: Install `langgraph`, `langgraph-checkpoint-postgres`, and `psycopg[binary,pool]` so `PostgresStore` can connect to the container.

---

## Production Persistence with PostgreSQL

![Figure 13: Production Persistence with PostgreSQL](images/production_persistence_with_postgresql.png)

`InMemoryStore` keeps all long-term memories in system RAM, so restarting the Python kernel or redeploying your service permanently wipes user history. Transitioning to production-grade persistence requires replacing `InMemoryStore` with **`PostgresStore`** backed by a durable PostgreSQL database:

- **Same `BaseStore` Contract**: `PostgresStore` implements the identical `put`, `get`, and `search` API used by `InMemoryStore`, so node logic (`remember_node`, `chat_node`) and graph wiring stay unchanged.
- **Containerized PostgreSQL via Docker**: Running official `postgres:16` in Docker Compose isolates the database cleanly; mapping container port `5432` to host port `5442` prevents collisions with any local PostgreSQL service.
- **Connection Lifecycle & Table Setup**: Opening `with PostgresStore.from_conn_string(DB_URI) as store:` cleanly manages the connection pool, and calling `store.setup()` initializes the required PostgreSQL store tables on first use.
- **Cross-Restart Durability**: Once stored in PostgreSQL, user memories survive kernel restarts, server crashes, and fresh Python processes—a brand-new `PostgresStore` connection can immediately search `("user", "u1", "details")` and retrieve previously learned facts.

### Code Walkthrough: PostgreSQL Store & Docker Persistence (`03_long_term_memory_postgres.ipynb` & `docker-compose.yml`)

The notebook [`03_long_term_memory_postgres.ipynb`](03_long_term_memory_postgres.ipynb) pairs the same merged read+write graph (`START -> remember -> chat -> END`) with a containerized PostgreSQL 16 database defined in [`docker-compose.yml`](docker-compose.yml) so extracted user memories persist to disk across restarts:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│             POSTGRESQL LONG-TERM MEMORY PERSISTENCE FLOW                    │
└─────────────────────────────────────────────────────────────────────────────┘

  docker compose up -d ──► postgres:16 Container (localhost:5442)
                                ▲
                                │ PostgresStore.from_conn_string(DB_URI)
                                │   └─ store.setup() (creates LTM tables once)
                                ▼
  START ──► remember_node ──► chat_node ──► END (reads/writes persisted facts)
                                │
  [Kernel Restart] ─────────────┴─► Fresh PostgresStore.search(...) ──► Intact!
```

![Figure 14: `docker-compose.yml` Configuration and Running `postgres:16` Container on Port `5442`](images/03_long_term_memory_postgres_docker_terminal.png)
_`docker-compose.yml` alongside `docker compose up -d` and `docker ps` confirming the `postgres:16` container is running on host port `5442`._

#### Step 1: Install Dependencies & Import `PostgresStore`

```python
# Install required PostgreSQL and LangGraph dependencies (uncomment to run)
# ! pip install -U "psycopg[binary,pool]" langgraph langgraph-checkpoint-postgres
```

```python
# Import LangGraph, PostgresStore, Pydantic, LLM, and environment libraries
from dotenv import load_dotenv
load_dotenv()

import uuid
from typing import List
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.postgres import PostgresStore
from langgraph.store.base import BaseStore
```

- Installs `psycopg[binary,pool]`, `langgraph`, and `langgraph-checkpoint-postgres` (which bundles `PostgresStore`), then swaps `InMemoryStore` for `from langgraph.store.postgres import PostgresStore`.
- Loads API credentials from `.env` via `load_dotenv()` and activates `ChatGoogleGenerativeAI`, keeping `ChatOpenAI` commented out as an easy switch.

#### Step 2: Define Personalized System Prompt Template

```python
# Define personalized system prompt template with memory placeholder
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored
assistance that reflects the user’s preferences, context, and past interactions.

If the user’s name or relevant personal context is available, always personalize your responses by:
    – Always Address the user by name (e.g., "Sure, Shubham...") when appropriate
    – Referencing known projects, tools, or preferences (e.g., "your Medium articles on FastAPI, LangGraph, and MCP")
    – Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible.

Use personalization especially in:
    – Greetings and transitions
    – Help or guidance tailored to tools and frameworks the user uses
    – Follow-up messages that continue from past context

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest 3 relevant further questions based on the current response and user profile

The user’s memory (which may be empty) is provided as: {user_details_content}
"""
```

- Injects recalled memories from PostgreSQL into `{user_details_content}` and instructs the assistant to personalize greetings (`"Sure, Shubham..."`), tailor explanations around Shubham's Medium articles on `FastAPI`, `LangGraph`, and `MCP`, and append 3 relevant follow-up questions.

#### Step 3: Configure Memory Extraction LLM, Pydantic Schemas & Prompt

```python
# Initialize memory extraction LLM (OpenAI or Gemini)

# If using ChatOpenAI
# memory_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
memory_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
```

```python
# Define Pydantic schema for an extracted atomic memory item
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory")
    is_new: bool = Field(description="True if new, false if duplicate")
```

```python
# Define Pydantic schema for the memory extraction decision
class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)
```

```python
# Bind structured output schema to the memory extraction LLM
memory_extractor = memory_llm.with_structured_output(MemoryDecision)
```

```python
# Define prompt instructions for extracting new user memories
MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return should_write=false and an empty list.
"""
```

- Uses `temperature=0` on `memory_llm` for deterministic structured extraction (`MemoryItem` + `MemoryDecision`), comparing incoming messages against `CURRENT USER DETAILS` so duplicate facts get `is_new=false`.

#### Step 4: Define `remember_node`, `chat_llm` & `chat_node`

```python
# Define node to extract and persist new user memories in PostgresStore
def remember_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    # existing memory (all items under namespace)
    items = store.search(ns)
    existing = "\n".join(it.value.get("data", "") for it in items) if items else "(empty)"

    # latest user message
    last_text = state["messages"][-1].content

    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(content=MEMORY_PROMPT.format(user_details_content=existing)),
            {"role": "user", "content": last_text},
        ]
    )

    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new and mem.text.strip():
                store.put(ns, str(uuid.uuid4()), {"data": mem.text.strip()})

    return {}
```

```python
# Initialize conversational chat LLM (OpenAI or Gemini)

# If using ChatOpenAI
# chat_llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
chat_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

```python
# Define chat node to inject recalled memories and generate response
def chat_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    items = store.search(ns)
    user_details = "\n".join(it.value.get("data", "") for it in items) if items else ""

    system_msg = SystemMessage(
        content=SYSTEM_PROMPT_TEMPLATE.format(user_details_content=user_details or "(empty)")
    )

    response = chat_llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}
```

- Notice that neither `remember_node` nor `chat_node` hardcodes `PostgresStore`; both type-hint `store: BaseStore`, keeping all node code completely backend-agnostic until `builder.compile(store=store)` injects the PostgreSQL store at runtime.
- `remember_node` also guards against empty strings (`mem.text.strip()`) and uses `it.value.get("data", "")` when reading existing records from PostgreSQL.

#### Step 5: Build & Visualize the Graph Topology

```python
# Build, compile, and visualize START -> remember -> chat -> END graph with store
builder = StateGraph(MessagesState)
builder.add_node("remember", remember_node)
builder.add_node("chat", chat_node)
builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)

graph = builder.compile()

graph
```

![Figure 15: Compiled PostgreSQL-Backed LTM Graph Topology (`__start__ -> remember -> chat -> __end__`)](images/03_long_term_memory_postgres_graph.png)
_Compiled `START -> remember -> chat -> END` workflow rendered in `03_long_term_memory_postgres.ipynb` (re-compiled with `store=store` inside the `PostgresStore` context manager below)._

- Compiles `builder` standalone to inspect and render the `START -> remember -> chat -> END` graph before opening the PostgreSQL connection in the next step.

#### Step 6: Connect `PostgresStore`, Initialize Tables & Run Multi-Turn Chat

```python
# Connect PostgresStore, compile graph, and run multi-turn demo for Shubham
DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"

with PostgresStore.from_conn_string(DB_URI) as store:
    # IMPORTANT: run ONCE the first time you use this database
    store.setup()

    graph = builder.compile(store=store)

    config = {"configurable": {"user_id": "u1"}}

    graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Shubham"}]}, config)
    graph.invoke({"messages": [{"role": "user", "content": "I am a Full Stack AI Engineer and write technical articles on Medium about FastAPI, Generative AI, LangChain, RAG, LangGraph, Agentic AI, and MCP"}]}, config)

    out = graph.invoke({"messages": [{"role": "user", "content": "Explain GenAI simply"}]}, config)
    print(out["messages"][-1].content)

    print("\n--- Stored Memories (from Postgres) ---")
    for it in store.search(("user", "u1", "details")):
        print(it.value["data"])
```

- **Connection & table setup**: `with PostgresStore.from_conn_string(DB_URI) as store:` opens and cleanly closes the PostgreSQL connection pool against `localhost:5442`, while `store.setup()` creates the LangGraph store tables on first use.
- **Expected multi-turn behavior**:
  - **Turn 1 (`"Hi, my name is Shubham"`) & Turn 2 (`"I am a Full Stack AI Engineer and write technical articles on Medium..."`)**: `remember_node` extracts atomic facts about Shubham's name, Full Stack AI Engineer role, and Medium writing topics (`FastAPI`, `Generative AI`, `LangChain`, `RAG`, `LangGraph`, `Agentic AI`, `MCP`) and persists them into PostgreSQL under `("user", "u1", "details")`.
  - **Turn 3 (`"Explain GenAI simply"`)**: `chat_node` reads those persisted memories from PostgreSQL and responds personally (e.g., addressing `"Sure, Shubham..."`, connecting GenAI concepts to his Full Stack AI Engineer work and Medium articles, and ending with 3 suggested follow-up questions), while `store.search(("user", "u1", "details"))` prints the stored facts back from Postgres.

---

## Verifying Persistence After Application Restart

![Figure 16: Verifying Persistence After Application Restart](images/verifying_persistence_after_application_restart.png)

To prove that extracted long-term memories survive beyond Python's in-memory session:

1. **Restart the Python Kernel**: Clear all in-RAM variables, graph instances, and stores (`Restart` in Jupyter/VS Code).
2. **Open a Fresh `PostgresStore` Connection**: Reconnect to the Dockerized PostgreSQL instance with `PostgresStore.from_conn_string(DB_URI)`.
3. **Query the User Namespace**: Call `store.search(("user", "u1", "details"))` without re-running any chat turns and verify the previously stored memories return directly from disk.

### Code Walkthrough: Reloading Persisted Memories From PostgreSQL (`Check Persistence`)

```python
# Reopen PostgresStore in a fresh connection to verify persisted memories
from langgraph.store.postgres import PostgresStore

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"

with PostgresStore.from_conn_string(DB_URI) as store:
    ns = ("user", "u1", "details")
    items = store.search(ns)

for it in items:
    print(it.value["data"])
```

- **Expected Output**: Prints the persisted atomic facts for user `u1` directly from PostgreSQL (covering Shubham's name, Full Stack AI Engineer role, and Medium technical writing topics) even after restarting the Jupyter kernel or shutting down and relaunching the Python process—no `store.setup()` or prior conversation turns needed.

---

## Comparison: `InMemoryStore` vs. `PostgresStore`

![Figure 17: Comparison — `InMemoryStore` vs. `PostgresStore`](images/comparison_inmemorystore_vs_postgresstore.png)

| Dimension          | `InMemoryStore` (`01_`, `02_`)                     | `PostgresStore` (`03_` + Docker)                                    |
| :----------------- | :------------------------------------------------- | :------------------------------------------------------------------ |
| **Storage Medium** | Local Python process RAM                           | Durable PostgreSQL 16 database on disk                              |
| **Setup Required** | Zero external services (`store = InMemoryStore()`) | Docker + `PostgresStore.from_conn_string(DB_URI)` + `store.setup()` |
| **Data Survival**  | Lost on kernel or application restart              | Survives kernel restarts, crashes, and redeployments                |
| **Best Use Case**  | Prototyping, unit tests, notebook demos            | Production multi-user agentic AI deployments                        |

---

## Prerequisites & Installation Guide

### Python Environment & Docker

- Python 3.10+ (notebooks tested on Python 3.11+)
- Docker Desktop installed and running (required only for `03_long_term_memory_postgres.ipynb`)

### Dependency Installation

```bash
pip install -U "psycopg[binary,pool]" langgraph langgraph-checkpoint-postgres
pip install langchain-openai langchain-google-genai langchain-core pydantic python-dotenv
```

### Environment Variables (`.env`)

Create a `.env` file with your LLM/embedding API keys:

```env
OPENAI_API_KEY='your_openai_api_key_here'
GOOGLE_API_KEY='your_google_api_key_here'
# Optional: LangSmith Observability
# LANGCHAIN_TRACING_V2='true'
# LANGCHAIN_API_KEY='your_langsmith_api_key_here'
```

### How to Run the Notebooks

- **Store Basics & Semantic Search**: Open [`01_long_term_memory_basics.ipynb`](01_long_term_memory_basics.ipynb) and run cells top to bottom to test `put`, `get`, `search`, and embedding-backed semantic lookup.
- **Chatbot Integration Stages**: Open [`02_long_term_memory_implementation.ipynb`](02_long_term_memory_implementation.ipynb) and run the four workflows sequentially to observe read-only LTM, write-only LTM, deduplication (`is_new`), and the merged `remember -> chat` graph.
- **Production Persistence with PostgreSQL**:
  - Start PostgreSQL in Docker from inside `24_Long_Term_Memory_in_LangGraph/`:
    ```bash
    docker compose up -d
    docker ps
    ```
  - Open [`03_long_term_memory_postgres.ipynb`](03_long_term_memory_postgres.ipynb), run the workflow cells, then restart the kernel and run the **Check Persistence** cell to verify memories are read back from PostgreSQL.

---

## Final Thoughts & Key Takeaways

- **Cross-Thread Continuity**: LangGraph's `BaseStore` complements thread-scoped checkpointers by giving agents a durable, namespace-partitioned memory layer across separate conversations.
- **Explicit Read & Write Control**: Unlike automatic checkpoints, long-term memory updates are explicitly curated—allowing nodes to extract atomic facts, filter noise, deduplicate (`is_new`), and inject only relevant context back into prompts.
- **Seamless Dev-to-Prod Path**: Because both `InMemoryStore` and `PostgresStore` implement the same `BaseStore` interface (`put`, `get`, `search`), transitioning from local notebook prototyping to persistent PostgreSQL storage requires changing only the store initialization.
