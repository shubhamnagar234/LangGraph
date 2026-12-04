# Short Term Memory in LangGraph

## Overview

This guide continues the **Agentic AI using LangGraph** series by exploring how to implement short-term memory in LLM-based systems. It explains why LLMs are stateless, how short-term memory works using conversation history, and how to implement it in LangGraph using checkpointers and thread IDs. You will also learn why in-memory storage is not suitable for production, how to persist conversation state using PostgreSQL with Docker, and how to handle the context window problem using practical techniques like trimming, deletion, and summarization for long conversations in real-world agentic AI systems.

Key topics covered include:

- **LLM Statelessness**: A recap of why LLMs lack inherent memory and how this necessitates conversation history to maintain context.
- **Implementing Memory**: Practical techniques using checkpointers and thread IDs to manage state within LangGraph.
- **Persistence**: Transitioning from in-memory storage to production-grade persistence using PostgreSQL with Docker.
- **Context Management**: Strategies to address context window limitations, including trimming, deletion, and summarization techniques for handling long conversations reliably.

## LLMs are Stateless and Memory Fundamentals

![Figure 1: LLMs are Stateless and Memory Fundamentals](images/llms_are_stateless_and_memory_fundamentals.png)

Understanding LLM statelessness explains why external memory management is necessary:

- **Stateless Nature**: LLMs have no intrinsic memory; every time you call `llm.invoke`, it treats the interaction as a fresh, independent conversation. Because models do not automatically "remember" past exchanges, maintaining a coherent conversation requires external management.
- **Memory Fundamentals**: To maintain continuity, developers implement a conversation buffer by appending the full conversation history to each new user message before sending it to the model. By concatenating past dialogue, the model gains access to the necessary context within each call, effectively simulating short-term memory.

## Short-term Memory Concept and Checkpointers & Thread IDs in LangGraph

![Figure 2: Short-term Memory Concept and Checkpointers & Thread IDs in LangGraph](images/short_term_memory_concept_and_checkpointers_thread_ids_in_langgraph.png)

Short-term memory in LangGraph is achieved by managing conversation history through two primary mechanisms:

- **Checkpointers**: Internal components that store the graph state at every superstep, acting as a snapshot mechanism to track and save the progression of a conversation.
- **Thread IDs**: A unique identifier assigned to every distinct conversation, associating a specific sequence of messages with its thread so the system can retrieve the right history for any interaction.

By leveraging checkpointers and thread IDs, the LLM receives the relevant context during each invocation, simulating persistent memory within the agentic AI flow.

## Implementing Short-term Memory with Threads and In-Memory Storage

![Figure 3: Implementing Short-term Memory with Threads and In-Memory Storage](images/implementing_short_term_memory_with_threads_and_in_memory_storage.png)

Implementing short-term memory in LangGraph with threads and in-memory storage relies on maintaining a stateful history that the LLM can reference across turns:

- **In-Memory Saver (`InMemorySaver`)**: Acts as the checkpointer, saving your graph's state directly into the system's RAM (Random Access Memory).
- **Thread IDs in Configuration**: Assign a unique thread ID (e.g., `'thread-1'`) to each conversation and pass it inside the configuration on every `graph.invoke` call so LangGraph associates message history with that exact thread.

Including the same thread ID across invocations lets the system retrieve prior history from the in-memory store and maintain multi-turn context. Switching to a different thread ID starts a fresh, isolated conversation with no knowledge of earlier messages.

### Code Walkthrough: Stateless Graph vs. `InMemorySaver` & Thread IDs (`01_short_term_memory_basics.ipynb`)

The notebook [`01_short_term_memory_basics.ipynb`](01_short_term_memory_basics.ipynb) demonstrates both behaviors hands-on: first building a baseline `MessagesState` graph without a checkpointer, and then compiling it with `InMemorySaver` using separate `thread_id` configurations (`thread-1` vs. `thread-2`).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│       NOTEBOOK FLOW: STATELESS GRAPH VS. THREAD-SCOPED InMemorySaver        │
└─────────────────────────────────────────────────────────────────────────────┘

  Part A: Without Checkpointer (builder.compile())
    Turn 1: "Hi! My name is Shubham." ──► "Hi Shubham! It's great to meet you..."
    Turn 2: "What is my name?"        ──► "I don't know your name..." (No state)

  Part B: With InMemorySaver (builder.compile(checkpointer=InMemorySaver()))
    thread-1 (config):  "Hi! My name is Shubham." ──► Saved in RAM for thread-1
    thread-2 (config2): "What is my name?"        ──► Isolated from thread-1!
    get_state(config)  ──► 2 messages (Shubham)
    get_state(config2) ──► 2 messages (Unknown name)
```

#### Step 1: Import Required Libraries

```python
# Import required LangGraph, LLM, and environment libraries
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, MessagesState
from dotenv import load_dotenv
```

- Imports `ChatGoogleGenerativeAI` (with `ChatOpenAI` kept commented as an alternative), `StateGraph`, `START`, `MessagesState` (which provides built-in `add_messages` list state handling), and `load_dotenv`.

#### Step 2: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads API keys (such as `GOOGLE_API_KEY`) from `.env` so the chat model client authenticates automatically.

#### Step 3: Initialize the Chat Model

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Instantiates the `gemini-2.5-flash` chat model client as `llm`.

#### Step 4: Define the Chat Model Node

```python
# Define the chat model node
def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
```

- Invokes `llm` with the current `state["messages"]` and returns `{"messages": [response]}` so `MessagesState` appends the reply.

#### Step 5: Build the Baseline Stateless Graph

```python
# Build the baseline graph without a checkpointer
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
```

- Registers the single `call_model` node and connects `START -> call_model` on `StateGraph(MessagesState)`.

#### Step 6: Compile and Visualize the Stateless Graph

```python
# Compile and visualize the stateless graph
graph = builder.compile()
graph
```

![Figure 4: Compiled Short-Term Memory Graph (`__start__ -> call_model -> __end__`)](images/01_short_term_memory_basics_graph.png)
_Compiled single-node `StateGraph(MessagesState)` flow (`__start__ -> call_model -> __end__`) rendered inside `01_short_term_memory_basics.ipynb`._

- Compiles `builder` **without** a checkpointer (`builder.compile()`) and renders the graph diagram.

#### Step 7: Send First Message Without Memory Persistence

```python
# Send first message without memory persistence
graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Shubham."}]})
```

- **Output (`AIMessage`)**: `"Hi Shubham! It's great to meet you. How can I help you today?"`
- Because there is no checkpointer, this exchange is discarded as soon as the call finishes.

#### Step 8: Send Follow-Up Question to Demonstrate Statelessness

```python
# Send follow-up question to demonstrate statelessness
graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]})
```

- **Output (`AIMessage`)**: `"I don't know your name because you haven't told me yet! What would you like me to call you?"`
- Proves that separate `graph.invoke(...)` calls without a checkpointer retain zero memory between turns.

#### Step 9: Define the Chat Model Node for Short-Term Memory

```python
# Define the chat model node for short-term memory
def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}
```

- Re-defines the `call_model` node function before rebuilding the graph with a checkpointer (note: Step 9 references `model.invoke(...)` in the notebook).

#### Step 10: Build the Graph for Short-Term Memory

```python
# Build the graph for short-term memory
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
```

- Creates a fresh `StateGraph(MessagesState)` builder with the same `START -> call_model` topology.

#### Step 11: Compile the Graph With an `InMemorySaver` Checkpointer

```python
# Compile the graph with an InMemorySaver checkpointer
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

- Attaches `InMemorySaver()` at compile time so LangGraph automatically saves and loads per-thread state snapshots in RAM.

#### Step 12: Create Separate Thread Configurations

```python
# Create separate thread configurations for isolated conversations
config = {"configurable": {"thread_id": "thread-1"}}
config2 = {"configurable": {"thread_id": "thread-2"}}
```

- Defines two independent conversation thread IDs (`"thread-1"` and `"thread-2"`) to demonstrate thread isolation.

#### Step 13: Invoke `thread-1` With User Name

```python
# Invoke thread-1 with user name (saved in memory)
graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Shubham."}]}, config)
```

- **Output (`AIMessage`)**: `"Hi Shubham! It's great to meet you. How can I help you today?"`
- Stores both the `HumanMessage` and `AIMessage` in RAM under `"thread-1"`.

#### Step 14: Invoke `thread-2` With Follow-Up Question

```python
# Invoke thread-2 with follow-up question (isolated from thread-1)
graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config2)
```

- **Output (`AIMessage`)**: `"I don't know your name! You haven't told me yet. What is it?"`
- Because `"thread-2"` (`config2`) has its own separate checkpoint history, it has no access to `"Shubham"` from `"thread-1"`.

#### Step 15: Inspect Persisted Messages Stored in `thread-1`

```python
# Inspect persisted messages stored in thread-1
snap = graph.get_state(config)
vals = snap.values
for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content)
```

- **Output**:
  - `- HumanMessage : Hi! My name is Shubham.`
  - `- AIMessage : Hi Shubham! It's great to meet you. How can I help you today?`
- `graph.get_state(config)` returns the `StateSnapshot` saved for `"thread-1"`.

#### Step 16: Inspect Persisted Messages Stored in `thread-2`

```python
# Inspect persisted messages stored in thread-2
snap = graph.get_state(config2)
vals = snap.values
for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content)
```

- **Output**:
  - `- HumanMessage : What is my name?`
  - `- AIMessage : I don't know your name! You haven't told me yet. What is it?`
- Confirms that `"thread-2"` only holds its own isolated 2-message conversation.

## Limitations of In-Memory Storage

![Figure 5: Limitations of In-Memory Storage](images/limitations_of_in_memory_storage.png)

The primary limitation of using in-memory storage (such as `InMemorySaver` in LangGraph) for short-term memory is volatility:

- **RAM Dependency**: Because data lives in system RAM, all conversation state is permanently lost whenever the program stops or restarts.
- **Not Production-Ready**: Volatile memory is unsuitable for real-world production systems where user conversation history must persist reliably across sessions.

## Need for Persistence in Production Systems

![Figure 6: Need for Persistence in Production Systems](images/need_for_persistence_in_production_systems.png)

In production-grade AI systems, database persistence is critical for delivering a reliable user experience:

- **State Continuity**: User conversation history remains intact even after application restarts, updates, or server crashes.
- **Reliability**: Offloading state from system RAM into a durable database (such as PostgreSQL) lets the application reliably retrieve context for any given thread ID, ensuring a consistent and seamless dialogue for end users.

## Setting up PostgreSQL using Docker

![Figure 7: Setting up PostgreSQL using Docker](images/setting_up_postgresql_using_docker.png)

To set up persistent short-term memory in LangGraph using PostgreSQL with Docker, follow these steps:

1. **Install Docker**: Download and install Docker Desktop from https://www.docker.com/products/docker-desktop/.
2. **Launch Docker Desktop**: Open and start Docker Desktop on your machine so the Docker daemon is running.
3. **Check if Docker is Already Installed**: Verify the installation in your terminal by running `docker --version`.
4. **Create `docker-compose.yml`**: Set up a `docker-compose.yml` file to configure the PostgreSQL container, including the database image, required environment variables (username, password, database name), and port mappings.
5. **Start the Container (`docker compose up -d`)**: Run `docker compose up -d` in your terminal to launch the PostgreSQL instance in detached mode.
6. **Verify Running Containers (`docker ps`)**: Confirm that the container is running cleanly using `docker ps`.
7. **Install Python Dependencies**: Install the required Python packages (`langgraph-checkpoint-postgres`, `psycopg[binary,pool]`, `langgraph`, and LLM client packages) to connect LangGraph to the database.

#### PostgreSQL Container Configuration ([`docker-compose.yml`](docker-compose.yml))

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

- **`image: postgres:16`**: Pulls and runs the official PostgreSQL 16 Docker image.
- **`POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB`**: Sets the user, password, and database name (`postgres`) referenced later by `DB_URI`.
- **`ports: - "5442:5432"`**: Maps container port `5432` to host port `5442` to avoid conflicting with any local PostgreSQL service already bound to `5432`.

![Figure 8: Docker Compose Configuration and Running PostgreSQL Container](images/short_term_memory_in_langgraph_docker_terminal.png)
_`docker-compose.yml` alongside terminal verification: `docker --version` (`29.10.1`), `docker compose up -d` starting `23_short_term_memory_in_langgraph-postgres-1`, and `docker ps` confirming `0.0.0.0:5442->5432/tcp`._

Once the database is ready, you can use `PostgresSaver` from `langgraph.checkpoint.postgres` within a context manager to manage persistent graph states.

## Implementing Persistent Memory with PostgreSQL Checkpointer

![Figure 9: Implementing Persistent Memory with PostgreSQL Checkpointer](images/implementing_persistent_memory_with_postgresql_checkpointer.png)

To transition from volatile in-memory storage to production-grade persistence, replace the in-memory checkpointer with `PostgresSaver`:

1. **Define Database Connection**: Provide the PostgreSQL connection string (DB URI) pointing to your Docker-hosted database.
2. **Use Context Manager**: Initialize `PostgresSaver` inside a `with` statement as a context manager.
3. **Setup Checkpointer**: Explicitly call `.setup()` on the checkpointer instance to initialize the required database tables.
4. **Compile Graph**: Pass the checkpointer object when compiling your LangGraph workflow.

With this setup, conversation state is stored permanently in PostgreSQL, allowing session history to be retrieved even after restarting your application.

### Code Walkthrough: PostgreSQL Persistence (`02_short_term_memory_persistence.ipynb`)

The notebook [`02_short_term_memory_persistence.ipynb`](02_short_term_memory_persistence.ipynb) replaces `InMemorySaver` with `PostgresSaver` connected to the Dockerized `postgres:16` database on port `5442`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│             POSTGRESQL CHECKPOINTER PERSISTENCE FLOW                       │
└─────────────────────────────────────────────────────────────────────────────┘

  Python App (StateGraph) ──► PostgresSaver.from_conn_string(DB_URI)
                                 │
                                 ├─► checkpointer.setup()  (creates DB tables)
                                 └─► postgres:16 Docker Container (:5442)
                                       └─► Stores thread-1 & thread-2 on disk
```

#### Step 1: Install Required Packages

```python
# Install LangGraph, PostgreSQL checkpointer, and LLM dependencies
#!pip install -U langgraph langgraph-checkpoint-postgres psycopg[binary,pool] langchain-openai
```

- Commented-out `%pip`/`!pip` command to install `langgraph`, `langgraph-checkpoint-postgres`, `psycopg[binary,pool]`, and `langchain-openai` if not already present in the environment.

#### Step 2: Import Required Libraries

```python
# Import LangGraph, PostgresSaver, LLM, and environment libraries
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv
```

- Imports `PostgresSaver` from `langgraph.checkpoint.postgres` alongside `StateGraph`, `START`, `MessagesState`, `ChatGoogleGenerativeAI`, and `load_dotenv`.

#### Step 3: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads API keys from `.env` into the process environment.

#### Step 4: Initialize the Chat Model

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes the `gemini-2.5-flash` chat model client as `llm`.

#### Step 5: Define the Chat Model Node

```python
# Define the chat model node
def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
```

- Invokes `llm` with `state["messages"]` and returns `{"messages": [response]}` to append the AI reply onto state.

#### Step 6: Build the Message State Graph

```python
# Build the message state graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
```

- Defines the `StateGraph(MessagesState)` topology with `START -> call_model`.

#### Step 7: Compile and Visualize the Stateless Graph

```python
# Compile and visualize the stateless graph
graph = builder.compile()
graph
```

![Figure 10: Compiled Persistence Graph Topology (`__start__ -> call_model -> __end__`)](images/02_short_term_memory_persistence_graph.png)
_Compiled single-node `StateGraph(MessagesState)` flow rendered by `graph = builder.compile(); graph` in `02_short_term_memory_persistence.ipynb` before binding `PostgresSaver`._

- Compiling `builder` once on its own (`graph = builder.compile()`) lets you preview the graph structure (`__start__ -> call_model -> __end__`) before compiling again inside each `PostgresSaver` context manager.

#### Step 8: Define the PostgreSQL Database Connection URI

```python
# Define the PostgreSQL database connection URI
DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"
```

- `DB_URI` matches the exact username (`postgres`), password (`postgres`), database (`postgres`), and host port (`5442`) configured in [`docker-compose.yml`](docker-compose.yml).

#### Step 9: Persist and Query Conversation History in `thread-1`

```python
# Persist and query conversation history in thread-1 using PostgresSaver
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    # Run ONCE (creates tables)
    checkpointer.setup()

    graph = builder.compile(checkpointer=checkpointer)

    # Thread 1 (remembers)
    t1 = {"configurable": {"thread_id": "thread-1"}}
    graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Shubham"}]}, t1)
    out1 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, t1)
    print("Thread-1:", out1["messages"][-1].content)
```

- **Output**: `Thread-1: Your name is Shubham!`
- `with PostgresSaver.from_conn_string(DB_URI) as checkpointer:` opens and cleanly closes the PostgreSQL connection pool.
- `checkpointer.setup()` initializes LangGraph's checkpoint tables on first use.
- Calling `graph.invoke(..., t1)` twice saves `"Hi, my name is Shubham"` in PostgreSQL so the second invocation recalls `"Shubham"`.

## Verifying Persistence After Application Restart

![Figure 11: Verifying Persistence After Application Restart](images/verifying_persistence_after_application_restart.png)

To verify that conversation state persists across an application restart:

1. **Restart Your Environment**: Stop execution or restart your Python kernel/shell to clear all current RAM state.
2. **Reconnect to the Database**: Re-initialize `PostgresSaver` with the same PostgreSQL connection string.
3. **Fetch the State**: Instead of starting a new conversation, retrieve the existing state for a previously used thread ID (e.g., `'thread-1'` or `'thread-2'`) using `get_state` inside your context manager.
4. **Confirm History**: Confirm that the historical messages are pulled directly from PostgreSQL, showing the prior conversation exchange intact.

### Code Walkthrough: Thread Isolation & Post-Restart State Verification (Steps 10–11)

The final two code cells in [`02_short_term_memory_persistence.ipynb`](02_short_term_memory_persistence.ipynb) verify both **per-thread isolation** (`thread-2`) and **durable persistence after restarting** (`thread-1`).

#### Step 10: Verifying Thread Isolation (`thread-2`) in PostgreSQL

```python
# Verify isolated conversation state in a separate thread-2
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    # Run ONCE (creates tables)
    checkpointer.setup()

    graph = builder.compile(checkpointer=checkpointer)

    # Thread 2 (fresh)
    t2 = {"configurable": {"thread_id": "thread-2"}}
    out2 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, t2)
    print("Thread-2:", out2["messages"][-1].content)
```

- **Output**: `Thread-2: Still don't know! It's a secret, apparently. What is it?`
- Switching `thread_id` to `"thread-2"` creates a brand-new checkpoint trail inside PostgreSQL, confirming that persisted memories remain strictly isolated per thread.

#### Step 11: Reloading `thread-1` From PostgreSQL After Restart

```python
# Reload persisted messages from PostgreSQL after a restart
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"
t1 = {"configurable": {"thread_id": "thread-1"}}

with PostgresSaver.from_conn_string(DB_URI) as cp:
    g = builder.compile(checkpointer=cp)

    snap = g.get_state(t1)  # <-- pulls from Postgres
    msgs = snap.values.get("messages", [])
    print("Last message:", msgs[-1].content if msgs else None)
```

- **Output**: `Last message: Your name is Shubham!`
- Even after stopping execution or restarting the Python kernel (clearing all in-RAM state), opening a fresh `PostgresSaver.from_conn_string(DB_URI)` context manager and calling `g.get_state(t1)` pulls the full `"thread-1"` conversation directly from PostgreSQL, proving durable persistence across restarts.

## Context Window and Context Overflow Problem

![Figure 12: Context Window and Context Overflow Problem](images/context_window_and_context_overflow_problem.png)

The **context window** represents the maximum number of tokens (input plus output) that a Large Language Model (LLM) can process in a single pass.

### The Context Overflow Problem

- **Risk of Excess**: When managing short-term memory by appending the entire conversation history to every new request, total input size eventually exceeds the model's context limit.
- **Performance Impact**: Approaching or exceeding this window degrades reliability—causing the model to lose coherence, hallucinate, produce incorrect answers, or fail to process requests cleanly.
- **Mitigation Strategies**: To prevent overflow in long conversations, developers use techniques such as **trimming** (dropping older messages from the prompt), **deletion** (removing outdated messages from state), and **summarization** (compressing older history into a concise summary).

## Trimming Strategy to Control Token Limits

![Figure 13: Trimming Strategy to Control Token Limits](images/trimming_strategy_to_control_token_limits.png)

The trimming strategy manages context overflow by enforcing a maximum token budget on the input sent to the LLM. When total tokens in the conversation history exceed that limit, the system retains only the most recent messages that fit within the threshold and excludes older ones.

In LangGraph, this is implemented using `trim_messages`, which counts tokens across the message list and trims from the oldest messages onward until the remaining sequence fits the configured limit. Importantly, `trim_messages` does **not** permanently delete messages from persisted state or memory—it only limits which messages are passed to the LLM for that invocation.

### Code Walkthrough: Message Trimming with `trim_messages` (`03_short_term_memory_trimming.ipynb`)

The notebook [`03_short_term_memory_trimming.ipynb`](03_short_term_memory_trimming.ipynb) configures a strict `MAX_TOKENS = 150` budget inside the `call_model` node, runs a 4-turn conversation on thread `chat-1`, and inspects `graph.get_state(...)` afterward to prove that trimming affects only the prompt sent to the LLM while the checkpointer keeps the entire history.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│        NOTEBOOK FLOW: PROMPT TRIMMING (MAX_TOKENS = 150) VS. FULL STATE     │
└─────────────────────────────────────────────────────────────────────────────┘

  Turn 1 ("Hi, my name is Shubham.")      ──► 10 tokens  (1 msg sent to LLM)
  Turn 2 ("I am learning LangGraph.")     ──► 41 tokens  (3 msgs sent to LLM)
  Turn 3 ("Can you explain short term…")  ──► 133 tokens (Turn 1 trimmed out; 3 msgs sent)
  Turn 4 ("What is my name?")             ──► 8 tokens   (Turns 1–3 trimmed; 1 msg sent ──► Forgot name!)

  graph.get_state({"configurable": {"thread_id": "chat-1"}})
    └──► All 8 messages (Turns 1–4) still intact inside InMemorySaver!
```

#### Step 1: Import Required Libraries

```python
# Import required LangGraph, LLM, trimming, and environment libraries
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages,count_tokens_approximately
```

- Imports `trim_messages` and `count_tokens_approximately` from `langchain_core.messages.utils` alongside `StateGraph`, `START`, `MessagesState`, `InMemorySaver`, `ChatGoogleGenerativeAI`, and `load_dotenv`.

#### Step 2: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads environment variables from `.env`.

#### Step 3: Initialize the Chat Model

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

#### Step 4: Set the Maximum Token Budget

```python
# Set the maximum token budget for trimmed message history
MAX_TOKENS = 150
```

- Sets `MAX_TOKENS = 150` as an intentionally tight token ceiling so trimming behavior triggers within just a few turns.

#### Step 5: Define the Chat Model Node With Message Trimming

```python
# Define the chat model node with message trimming
def call_model(state: MessagesState):

    # Trim conversation history -> last N messages that fit within the token budget
    messages = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=MAX_TOKENS
    )

    print('Current Token Count ->', count_tokens_approximately(messages=messages))

    for message in messages:
        print(message.content)

    response = llm.invoke(messages)

    return {"messages": [response]}
```

- Inside `call_model`, `trim_messages(..., strategy="last", token_counter=count_tokens_approximately, max_tokens=MAX_TOKENS)` keeps only the newest messages that fit within `150` tokens and drops older ones **only** from the local `messages` list passed to `llm.invoke(messages)`.
- Prints the trimmed token count and surviving message contents, calls `llm.invoke(messages)`, and returns `{"messages": [response]}` without modifying prior checkpointed history.

#### Step 6: Build the Message State Graph

```python
# Build the message state graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
```

- Registers `call_model` on `StateGraph(MessagesState)` and connects `START -> call_model`.

#### Step 7: Compile the Graph With an `InMemorySaver` Checkpointer

```python
# Compile the graph with an InMemorySaver checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

- Attaches `InMemorySaver()` so the full thread history stays persisted in RAM while `call_model` trims only the LLM prompt window.

#### Step 8: Visualize the Compiled Graph

```python
# Visualize the compiled graph
graph
```

![Figure 14: Compiled Trimming Graph Topology (`__start__ -> call_model -> __end__`)](images/03_short_term_memory_trimming_graph.png)
_Compiled single-node `StateGraph(MessagesState)` flow (`__start__ -> call_model -> __end__`) rendered inside `03_short_term_memory_trimming.ipynb`._

#### Step 9: Turn 1 — Send User Introduction on Thread `chat-1`

```python
# Turn 1: Send user introduction on thread chat-1
config = {"configurable": {"thread_id": "chat-1"}}

result = graph.invoke(
    {"messages": [{"role": "user", "content": "Hi, my name is Shubham."}]},
    config,
)

result["messages"][-1].content
```

- **Stdout**: `Current Token Count -> 10` (`"Hi, my name is Shubham."`)
- **Output**: `"Hi Shubham! It's nice to meet you. How can I help you today?"`

#### Step 10: Turn 2 — Continue Conversation Within Token Budget

```python
# Turn 2: Continue conversation within token budget
result = graph.invoke(
    {"messages": [{"role": "user", "content": "I am learning LangGraph."}]},
    config,
)

result["messages"][-1].content
```

- **Stdout**: `Current Token Count -> 41` (all `3` messages—Turn 1 user + Turn 1 AI + `"I am learning LangGraph."`—fit under `MAX_TOKENS = 150`).
- **Output**: `"That's awesome! LangGraph is a fantastic tool for building stateful, multi-actor applications with LLMs..."`

#### Step 11: Turn 3 — Trigger a Longer Response Past `MAX_TOKENS`

```python
# Turn 3: Trigger a longer response to push older messages past MAX_TOKENS
result = graph.invoke(
    {"messages": [{"role": "user", "content": "Can you explain short term memory?"}]},
    config,
)

result["messages"][-1].content
```

- **Stdout**: `Current Token Count -> 133` (`trim_messages` drops Turn 1 user/AI messages and keeps Turn 2 user + Turn 2 AI + `"Can you explain short term memory?"`).
- **Output**: Detailed multi-section explanation of `State`, `Checkpointer`, and Short-Term vs. Long-Term Memory.

#### Step 12: Turn 4 — Ask Follow-Up After Older Turns Are Trimmed

```python
# Turn 4: Ask follow-up question after older turns are trimmed from prompt
result = graph.invoke(
    {"messages": [{"role": "user", "content": "What is my name?"}]},
    config,
)

result["messages"][-1].content
```

- **Stdout**: `Current Token Count -> 8` (only `"What is my name?"` remains, because Turn 3's long AI reply alone exceeds `MAX_TOKENS = 150`, trimming Turns 1–3 out of the prompt).
- **Output**: `"I don't know your name because you haven't told me yet! What would you like me to call you?"`

| Turn       | User Prompt                            | Token Count Sent to LLM | Messages Retained in Prompt            | Model Behavior                                                                            |
| :--------- | :------------------------------------- | :---------------------: | :------------------------------------- | :---------------------------------------------------------------------------------------- |
| **Turn 1** | `"Hi, my name is Shubham."`            |          `10`           | Turn 1 user message                    | Greets `"Shubham"`.                                                                       |
| **Turn 2** | `"I am learning LangGraph."`           |          `41`           | Turns 1–2 (`3` messages)               | All history fits within `MAX_TOKENS = 150`.                                               |
| **Turn 3** | `"Can you explain short term memory?"` |          `133`          | Turn 2 (`user` + `AI`) + Turn 3 `user` | Turn 1 trimmed; AI generates a long explanation.                                          |
| **Turn 4** | `"What is my name?"`                   |           `8`           | Turn 4 `user` only                     | Turn 3 AI reply alone exceeded `150` tokens, trimming Turns 1–3; LLM forgets `"Shubham"`. |

#### Step 13: Inspect Full Persisted Messages in Thread `chat-1` State

```python
# Inspect full persisted messages in thread chat-1 state
for item in graph.get_state({"configurable": {"thread_id": "chat-1"}}).values['messages']:
    print(item.content)
    print('-'*120)
```

- **Output**: Prints all **8** persisted messages from Turns 1–4—starting with `"Hi, my name is Shubham."` and ending with `"I don't know your name because you haven't told me yet! What would you like me to call you?"`.
- Confirms that `trim_messages` strictly trims the **ephemeral prompt input** sent to `llm.invoke(...)` inside `call_model`, while `InMemorySaver` continues storing the complete raw conversation history.

## Limitations of Trimming

![Figure 15: Limitations of Trimming](images/limitations_of_trimming.png)

While trimming helps prevent token limit overflow, it introduces significant drawbacks:

- **Loss of Context**: Trimming retains only the most recent `n` messages and drops older turns, assuming earlier history is no longer needed—which often fails when early context remains critical.
- **Disrupted Conversations**: Because the model becomes unaware of earlier messages, it can forget key instructions, facts, or user preferences established earlier in the session, breaking conversational continuity.

To overcome these limitations, developers use **summarization**—compressing older context instead of discarding it—often paired with **deletion** to keep state balanced and informative.

## Summarization Concept for Long Conversations

![Figure 16: Summarization Concept for Long Conversations](images/summarization_concept_for_long_conversations.png)

Summarization manages long conversation histories without losing essential historical context, improving on raw trimming:

- **Context Preservation**: Rather than discarding older turns once token thresholds are reached, an LLM generates a concise summary of the earlier conversation.
- **Hybrid Input**: When invoking the model, the system combines the compressed summary of prior exchanges (long-term session context) with the most recent `n` messages (immediate conversational flow).
- **Dynamic Updating**: As dialogue continues, newer conversation segments are summarized and merged into the running summary so the model always sees an up-to-date overview.
- **Role of Deletion**: After older messages have been folded into the summary, those raw messages are deleted from state to prevent redundancy and control token usage.

## Deletion and its Role in Summarization

![Figure 17: Deletion and its Role in Summarization](images/deletion_and_its_role_in_summarization.png)

Deleting raw messages after summarizing them plays an essential cleanup role in long-running graphs:

- **Preventing Redundancy**: Once an LLM summarizes older segments, keeping the original raw messages alongside the summary creates duplication and bloats graph state.
- **Managing Token Limits**: Permanently removing summarized messages frees space in the prompt and keeps token counts predictable.
- **State Cleanup**: The graph state retains only recent raw turns plus the compressed summary, yielding a cleaner and more reliable conversational flow.

### Code Walkthrough: Deleting Old Messages with `RemoveMessage` (`04_short_term_memory_deletion.ipynb`)

Unlike `trim_messages` (which only filters the prompt per call while keeping everything in the checkpointer), [`04_short_term_memory_deletion.ipynb`](04_short_term_memory_deletion.ipynb) **permanently deletes** older messages directly from `MessagesState` using a dedicated `cleanup` node and `RemoveMessage`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│          NOTEBOOK FLOW: POST-RESPONSE CLEANUP WITH RemoveMessage            │
└─────────────────────────────────────────────────────────────────────────────┘

  START ──► chat (llm.invoke) ──► cleanup (delete_old_messages) ──► __end__
                                      │
                                      ├─ if len(msgs) <= 10: return {}
                                      └─ if len(msgs) > 10:  RemoveMessage(id=m.id) for msgs[:6]

  Turns 1–5 ──► 2 → 4 → 6 → 8 → 10 messages (below threshold; nothing deleted)
  Turn 6    ──► 12 messages (> 10!) ──► deletes earliest 6 (Turns 1–3) ──► 6 left
  Turn 7    ──► 8 messages (Turns 4–7) ──► get_state() confirms 8 messages stored
```

#### Step 1: Import Required Libraries

```python
# Import required LangGraph, LLM, message deletion, and environment libraries
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from langchain_core.messages import RemoveMessage
```

- Imports `RemoveMessage` from `langchain_core.messages` to signal LangGraph's `add_messages` reducer to remove specific messages by `id`.

#### Step 2: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads environment variables from `.env`.

#### Step 3: Initialize the Chat Model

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

#### Step 4: Define `chat` and `delete_old_messages` Nodes

```python
# Define chat and old-message cleanup nodes
def chat(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def delete_old_messages(state: MessagesState):
    msgs = state["messages"]

    # if more than 10 messages, delete the earliest 6
    if len(msgs) > 10:
        to_remove = msgs[:6]
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}

    return {}
```

- `chat` generates the model reply from `state["messages"]`.
- `delete_old_messages` returns `{}` (no-op) while `len(msgs) <= 10`, and once `len(msgs) > 10`, deletes the earliest `6` messages (`msgs[:6]`) via `RemoveMessage(id=m.id)`.

#### Step 5: Initialize Graph Builder and Register Nodes

```python
# Initialize graph builder and register chat and cleanup nodes
builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_node("cleanup", delete_old_messages)
```

- Creates `StateGraph(MessagesState)` and registers the `chat` and `cleanup` nodes.

#### Step 6: Connect `START`, `chat`, `cleanup`, and `__end__` Edges

```python
# Connect START, chat, cleanup, and __end__ edges
builder.add_edge(START, "chat")
builder.add_edge("chat", "cleanup")   # run deletion after each response
builder.add_edge("cleanup", "__end__")
```

- Wires every invocation to run `chat` first and then unconditionally pass through `cleanup` before reaching `__end__`.

#### Step 7: Compile the Graph With an `InMemorySaver` Checkpointer

```python
# Compile the graph with an InMemorySaver checkpointer
graph = builder.compile(checkpointer=InMemorySaver())
```

- Compiles the two-node graph with `InMemorySaver()` so deletions apply directly to the checkpointed thread state.

#### Step 8: Visualize the Compiled Graph

```python
# Visualize the compiled graph
graph
```

![Figure 18: Compiled Deletion Graph Topology (`__start__ -> chat -> cleanup -> __end__`)](images/04_short_term_memory_deletion_graph.png)
_Compiled two-node graph (`__start__ -> chat -> cleanup -> __end__`) rendered inside `04_short_term_memory_deletion.ipynb`._

#### Step 9: Set Thread Configuration for Conversation `t1`

```python
# Set thread configuration for conversation t1
config = {"configurable": {"thread_id": "t1"}}
```

- Creates the thread configuration targeting `thread_id: "t1"`.

#### Step 10: Run Multiple Conversation Turns to Trigger Old-Message Deletion

```python
# Run multiple conversation turns to trigger old-message deletion
graph.invoke({"messages": [{"role": "user", "content": "Hi, I'm Shubham"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "Tell me about LangGraph"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "Now explain checkpointers"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "What is Langchain"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "What is Quantum Mechanics"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "What is Gen AI"}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "What is my name"}]}, config)
```

| Turn  | User Prompt                   | Count After `chat` | `cleanup` Action                               | Count After `cleanup` |
| :---: | :---------------------------- | :----------------: | :--------------------------------------------- | :-------------------: |
| **1** | `"Hi, I'm Shubham"`           |        `2`         | No-op (`<= 10`)                                |          `2`          |
| **2** | `"Tell me about LangGraph"`   |        `4`         | No-op (`<= 10`)                                |          `4`          |
| **3** | `"Now explain checkpointers"` |        `6`         | No-op (`<= 10`)                                |          `6`          |
| **4** | `"What is Langchain"`         |        `8`         | No-op (`<= 10`)                                |          `8`          |
| **5** | `"What is Quantum Mechanics"` |        `10`        | No-op (`<= 10`)                                |         `10`          |
| **6** | `"What is Gen AI"`            |        `12`        | **`12 > 10` → deletes `msgs[:6]` (Turns 1–3)** |        **`6`**        |
| **7** | `"What is my name"`           |        `8`         | No-op (`<= 10`)                                |        **`8`**        |

- **Note on Turn 7's output**: Even though Turn 1 (`"Hi, I'm Shubham"`) was deleted after Turn 6, the AI replies in Turns 4–6 (`"Great question, Shubham!"`, `"Shubham!"`, etc.) remained in state, so Gemini still saw `"Shubham"` inside those surviving messages and answered `"Your name is **Shubham**!"`. With a model that does not repeat the user's name in later replies, Turn 7 would forget the name once Turn 1 is deleted.

#### Step 11: Inspect Total Stored Messages Remaining After Cleanup

```python
# Inspect total stored messages remaining after cleanup
snap = graph.get_state(config)
print("Stored messages after cleanup:", len(snap.values["messages"]))
```

- **Output**: `Stored messages after cleanup: 8`
- **`snap.values["messages"]` contains only 8 messages (Turns 4–7)**: Turns 1–3 (`"Hi, I'm Shubham"`, `"Tell me about LangGraph"`, `"Now explain checkpointers"`, and their AI replies) are permanently gone from `InMemorySaver`—unlike `trim_messages`, where `get_state` still returned every historical message.

## Implementing Summarization Workflow in LangGraph

![Figure 19: Implementing Summarization Workflow in LangGraph](images/implementing_summarization_workflow_in_langgraph.png)

An automated summarization workflow in LangGraph triggers whenever message history crosses a configured count threshold:

- **State Management**: Extend the graph state with a dedicated `summary` key alongside the standard message history.
- **Chat Node Logic**: Checks whether a `summary` exists; if present, it provides both the summary and recent messages to the model.
- **Summary Node**:
  - **Generation**: Invokes the model to generate or incrementally update the running summary from older messages.
  - **Deletion**: Uses `remove_message` to permanently remove the summarized raw messages from state.
- **Conditional Edge**: Routes to the Summary Node only when the message count exceeds the configured threshold (e.g., more than `6` messages), avoiding unnecessary summarization overhead.

### Code Walkthrough: Summarization Workflow Setup (`05_short_term_memory_summarization.ipynb`)

The notebook [`05_short_term_memory_summarization.ipynb`](05_short_term_memory_summarization.ipynb) combines `MessagesState` with a running `summary` string, conditional routing via `should_summarize`, and `RemoveMessage` cleanup inside `summarize_conversation`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│        NOTEBOOK FLOW: CONDITIONAL SUMMARIZATION + RemoveMessage CLEANUP     │
└─────────────────────────────────────────────────────────────────────────────┘

  START ──► chat (chat_node)
              │   (prepends "Conversation summary:\n..." if state["summary"] exists)
              │
              ▼
        should_summarize (len(state["messages"]) > 6 ?)
              ├── False (<= 6 msgs) ──► __end__
              └── True  (>  6 msgs) ──► summarize (summarize_conversation)
                                            ├─ Generates / extends state["summary"]
                                            ├─ Deletes state["messages"][:-2] via RemoveMessage
                                            └─► __end__
```

#### Step 1: Import Required Libraries

```python
# Import required LangGraph, LLM, summarization, and environment libraries
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import MessagesState
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import InMemorySaver
```

- Imports `MessagesState`, `HumanMessage`, `RemoveMessage`, `StateGraph`, `START`, `InMemorySaver`, `ChatGoogleGenerativeAI`, and `load_dotenv`.

#### Step 2: Load Environment Variables

```python
# Load environment variables from .env
load_dotenv()
```

- Returns `True` and loads environment variables from `.env`.

#### Step 3: Initialize the Chat Model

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

#### Step 4: Define Custom `ChatState` With a Running `summary` Field

```python
# Define custom graph state with a running summary field
class ChatState(MessagesState):
    summary: str
```

- Subclassing `MessagesState` inherits the built-in `messages` list (with `add_messages` reducer semantics) while adding a `summary: str` field to hold the compressed conversation recap.

#### Step 5: Define `summarize_conversation` Node

```python
# Define node to summarize older turns and delete old raw messages
def summarize_conversation(state: ChatState):

    existing_summary = state["summary"]

    # Build summarization prompt
    if existing_summary:
        prompt = (
            f"Existing summary:\n{existing_summary}\n\n"
            "Extend the summary using the new conversation above."
        )
    else:
        prompt = "Summarize the conversation above."

    messages_for_summary = state["messages"] + [
        HumanMessage(content=prompt)
    ]

    response = llm.invoke(messages_for_summary)

    # Keep only last 2 messages verbatim
    messages_to_delete = state["messages"][:-2]

    return {
        "summary": response.content,
        "messages": [RemoveMessage(id=m.id) for m in messages_to_delete],
    }
```

- Either creates an initial summary (`"Summarize the conversation above."`) or extends `existing_summary` (`"Extend the summary using the new conversation above."`), then removes every message except the last `2` (`state["messages"][:-2]`) using `RemoveMessage(id=m.id)`.

#### Step 6: Define `chat_node`

```python
# Define chat node that prepends summary before invoking the LLM
def chat_node(state: ChatState):
    messages = []

    if state["summary"]:
        messages.append({
            "role": "system",
            "content": f"Conversation summary:\n{state['summary']}"
        })

    messages.extend(state["messages"])

    print(messages)

    response = llm.invoke(messages)
    return {"messages": [response]}
```

- When `state["summary"]` is non-empty, prepends `{"role": "system", "content": f"Conversation summary:\n{state['summary']}"}` ahead of `state["messages"]`, prints `messages`, and calls `llm.invoke(messages)`.

#### Step 7: Define `should_summarize` Conditional Router

```python
# Route to summarization when message count exceeds 6
def should_summarize(state: ChatState):
    return len(state["messages"]) > 6
```

- Acts as the conditional router after `chat_node`, returning `True` only when `len(state["messages"]) > 6`.

#### Step 8: Build the Graph With Conditional Summarization Routing

```python
# Build the graph with conditional summarization routing
builder = StateGraph(ChatState)

builder.add_node("chat", chat_node)
builder.add_node("summarize", summarize_conversation)

builder.add_edge(START, "chat")

builder.add_conditional_edges(
    "chat",
    should_summarize,
    {
        True: "summarize",
        False: "__end__",
    }
)

builder.add_edge("summarize", "__end__")
```

- Registers `chat` and `summarize`, attaches `should_summarize` after `chat` (`True -> "summarize"`, `False -> "__end__"`), and connects `summarize -> "__end__"`.

#### Step 9: Compile the Graph With an `InMemorySaver` Checkpointer

```python
# Compile the graph with an InMemorySaver checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

- Compiles the conditional summarization workflow with `InMemorySaver()`.

#### Step 10: Visualize the Compiled Graph

```python
# Visualize the compiled graph
graph
```

![Figure 20: Compiled Summarization Graph Topology (`__start__ -> chat -> summarize/__end__`)](images/05_short_term_memory_summarization_graph.png)
_Compiled conditional summarization graph (`__start__ -> chat`, branching via `False -> __end__` or `True -> summarize -> __end__`) rendered inside `05_short_term_memory_summarization.ipynb`._

## Testing Summarization Behavior in Practice

![Figure 21: Testing Summarization Behavior in Practice](images/testing_summarization_behavior_in_practice.png)

Observing the threshold-driven summarization workflow across turns:

- **Initial Conversations**: While total messages stay at or below the threshold (`6` messages), execution runs normally without triggering the Summary Node, leaving `summary` empty.
- **Threshold Trigger**: Once conversation length exceeds `6` messages (e.g., reaching `8` messages), the conditional edge routes execution into the Summary Node.
- **State Cleanup**: The older messages are compressed into `summary` and deleted from raw state, keeping only the `2` most recent messages for immediate context.
- **Outcome**: On subsequent turns, the LLM receives the updated `summary` alongside recent messages—preventing context overflow while preserving important earlier details.

### Code Walkthrough: Observing Threshold Trigger & State Cleanup (Steps 11–16)

#### Step 11: Configure Thread `t1` and `run_turn` Helper

```python
# Configure thread t1 and helper to invoke a conversation turn
config = {"configurable": {"thread_id": "t1"}}

def run_turn(text: str):
    out = graph.invoke({"messages": [HumanMessage(content=text)], "summary": ""}, config=config)
    return out
```

- Sends each user message on `thread_id="t1"` (`config`).
- **Note for Turn 5+**: In `run_turn`, `"summary": ""` initializes `summary` while it is empty during Turns 1–4. If you continue invoking turns _after_ Turn 4 has populated `summary`, omit `"summary": ""` on subsequent `graph.invoke(...)` calls (or initialize `summary` only on the first turn) so you do not overwrite the saved summary before `chat_node` runs.

#### Step 12: Define `show_state` Helper

```python
# Define helper to print current summary and message state
def show_state():
    snap = graph.get_state(config)
    vals = snap.values
    print("\n--- STATE ---")
    print("summary:", vals.get("summary", ""))
    print("num_messages:", len(vals.get("messages", [])))
    print("messages:")
    for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content[:80])
```

- Reads `graph.get_state(config)` after each turn to print the current `summary`, `num_messages`, and 80-character message previews.

#### Step 13: Turn 1 — Initial Query Below Summarization Threshold

```python
# Turn 1: Send initial query below summarization threshold
run_turn('Quantum Physics')
show_state()
```

- **Output**: `summary:` empty | `num_messages: 2` (`HumanMessage : Quantum Physics` + `AIMessage : **Quantum Physics** ...`).
- Since `2 <= 6`, `should_summarize` routes directly to `__end__`.

#### Step 14: Turn 2 — Continue Conversation Below Threshold

```python
# Turn 2: Continue conversation below summarization threshold
run_turn('How is Albert Einstien related?')
show_state()
```

- **Output**: `summary:` empty | `num_messages: 4` (2 `HumanMessage` + 2 `AIMessage`).
- Still `4 <= 6`, so no summarization runs yet.

#### Step 15: Turn 3 — Reach 6-Message Boundary Without Triggering Summarization

```python
# Turn 3: Reach 6-message limit without triggering summarization
run_turn('What are some of Einstien"s fampus work')
show_state()
```

- **Output**: `summary:` empty | `num_messages: 6` (3 turns stored verbatim).
- Because `should_summarize` checks strict `len(state["messages"]) > 6`, `6 > 6` is `False` and execution still routes to `__end__`.

#### Step 16: Turn 4 — Exceed 6 Messages to Trigger Summarization and Deletion

```python
# Turn 4: Exceed 6 messages to trigger summarization and message deletion
run_turn('Explain special theory of relativity')
show_state()
```

- **Output**:
  - `summary:` populated recap covering all 4 topics (`1. Quantum Physics`, `2. Albert Einstein's Relationship with Quantum Physics`, `3. Einstein's Famous Works`, `4. The Special Theory of Relativity`).
  - `num_messages: 2` (`HumanMessage : Explain special theory of relativity` + `AIMessage`).
- After `chat_node` responds, `messages` reaches `8` (`> 6`), routing to `summarize_conversation`, which generates `summary` and deletes the earliest `6` messages (`Turns 1–3`).

| Turn  | User Prompt                                 | `messages` After `chat` | `should_summarize` (`> 6`) | Resulting `num_messages` | Resulting `summary`          |
| :---: | :------------------------------------------ | :---------------------: | :------------------------: | :----------------------: | :--------------------------- |
| **1** | `'Quantum Physics'`                         |           `2`           |    `False` → `__end__`     |           `2`            | Empty                        |
| **2** | `'How is Albert Einstien related?'`         |           `4`           |    `False` → `__end__`     |           `4`            | Empty                        |
| **3** | `'What are some of Einstien"s fampus work'` |           `6`           |    `False` → `__end__`     |           `6`            | Empty                        |
| **4** | `'Explain special theory of relativity'`    |         **`8`**         |  **`True` → `summarize`**  |  **`2`** (Turn 4 only)   | Populated recap of Turns 1–4 |

## Final Thoughts and Key Takeaways

Implementing short-term memory in LLM-based systems with LangGraph brings together four core building blocks:

- **Memory Fundamentals**: LLMs are stateless and retain no intrinsic memory across calls; simulating conversation continuity requires a conversation buffer that passes history into each new invocation.
- **LangGraph Implementation**: Short-term memory is powered by checkpointers and unique `thread_id` values. While `InMemorySaver` is ideal for local development, RAM-backed storage is volatile and unsuitable for production.
- **Persistence**: Production systems rely on durable databases such as PostgreSQL (e.g., via Docker and `PostgresSaver`) so conversation state survives restarts and can always be reloaded.
- **Context Management**: To avoid context overflow when conversations grow long, combine three practical strategies:
  - **Trimming**: Keeping only the most recent `n` messages within a token budget.
  - **Deletion**: Explicitly removing outdated or already-summarized messages from state (`remove_message`).
  - **Summarization**: Compressing older turns into a running summary paired with recent messages to preserve context while saving tokens.
