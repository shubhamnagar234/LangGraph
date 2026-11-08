# Observability in LangGraph | LangSmith Integration with LangGraph

## Overview

- In the previous chapter, we built a multi-threaded chatbot using **LangGraph** and added persistent database storage powered by **SQLite** (`SqliteSaver`). That ensured that historical conversations were permanently saved to disk in `chatbot.db`, surviving app reloads and server restarts.
- However, as conversational applications scale to production, database storage alone is not enough. Developers need complete visibility into what is happening under the hood:
  - _How long did each step in our graph take to execute?_
  - _Did latency come from database checkpointing or the Large Language Model (LLM)?_
  - _How many prompt, completion, and reasoning tokens were consumed across a 10-turn conversation?_
  - _How can we group individual execution runs into unified conversation threads like ChatGPT?_
- In this tutorial, we integrate **LangSmith Observability** into our LangGraph SQLite chatbot.
- By configuring **LangSmith tracing** and passing **UUID v7 thread identifiers** via metadata, every conversational turn is automatically captured, grouped into threads, and displayed in the LangSmith dashboard with full token, cost, and latency analytics.

---

## Why Observability in LangGraph?

- **End-to-End Execution Waterfalls**: Visualizes the execution hierarchy across the entire graph (`START` → `chat_node` → `END`), isolating graph framework overhead from model inference time.
- **Thread-Level Conversation Tracking**: Instead of scattering multi-turn chats as isolated runs, LangSmith groups related turns into unified **Threads** via `metadata={"thread_id": ..., "session_id": ...}`.
- **Accurate Token & Cost Aggregation**: Automatically computes cumulative prompt tokens, completion tokens, reasoning tokens, and dollar costs across the entire lifespan of a conversation session.
- **State Checkpoint Auditability**: Allows engineers to drill into any historical conversation turn to inspect the exact prompt variables, system instructions, and accumulated message states.
- **Zero-Code Overhead for Core Calls**: Native integration allows LangChain and LangGraph runnables to intercept execution automatically via standardized environment variables (`LANGCHAIN_TRACING_V2=true`).

---

## Core Observability Concepts: Runs, Traces, and Threads

Understanding how LangSmith organizes telemetry is essential for structuring observable LangGraph applications:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        LangSmith Project                               │
│                                                                        │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │               Conversation Thread (thread_id / session_id)     │   │
│   │                                                                │   │
│   │   ┌────────────────────────────────────────────────────────┐   │   │
│   │   │ Trace: Turn 1 (chat_turn)                              │   │   │
│   │   │   ├── Node: chat_node                                  │   │   │
│   │   │   └── LLM: gemini-2.5-flash                            │   │   │
│   │   └────────────────────────────────────────────────────────┘   │   │
│   │                                                                │   │
│   │   ┌────────────────────────────────────────────────────────┐   │   │
│   │   │ Trace: Turn 2 (chat_turn)                              │   │   │
│   │   │   ├── Node: chat_node                                  │   │   │
│   │   │   └── LLM: gemini-2.5-flash (with accumulated history) │   │   │
│   │   └────────────────────────────────────────────────────────┘   │   │
│   └────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
```

1. **Run**: A single unit of work within an application (e.g., executing a node, invoking an LLM, or calling a tool).
2. **Trace**: A directed acyclic graph (DAG) of runs representing a single execution step or user prompt (e.g., an entire invocation of our compiled graph for one message turn).
3. **Thread**: A collection of traces that belong to the same multi-turn conversation session. Grouping is enabled by passing a consistent `thread_id` or `session_id` in the run's `metadata`.

### Why Use UUID v7 for Thread IDs?

LangSmith strongly recommends using **UUID v7** for thread identifiers:

- Standard UUID v4 strings are purely pseudo-random, meaning they have no natural temporal ordering.
- **UUID v7** embeds a 48-bit Unix timestamp in its most significant bits. This makes thread IDs **monotonically sortable by creation time**, ensuring threads appear in chronological order across databases and the LangSmith dashboard.
- The LangSmith Python SDK provides an optimized helper: `from langsmith import uuid7`.

---

## Project Architecture

### Plan of Action

- **Back-End (`langgraph_database_backend.py`)**:
  - Connect to a local SQLite database (`chatbot.db`) with `check_same_thread=False` to ensure thread safety across Streamlit's runtime.
  - Compile a stateful `StateGraph` storing conversational messages with `SqliteSaver`.
  - Pass `RunnableConfig` into `chat_node` and forward `config=config` into `llm.invoke` so child model runs inherit thread metadata.
  - Expose a `retrieve_all_threads()` function to extract all distinct thread IDs stored in SQLite checkpoints.
- **Front-End (`streamlit_frontend_database.py`)**:
  - On startup, call `retrieve_all_threads()` to populate the sidebar with all conversations stored in the database.
  - Generate sortable **UUID v7** identifiers using `from langsmith import uuid7`.
  - Pass dual-purpose runtime configurations: `configurable={"thread_id": ...}` for LangGraph state checkpointers, and `metadata={"thread_id": ..., "session_id": ...}` for LangSmith thread grouping.
  - Stream AI responses token-by-token using `chatbot.stream()` and Streamlit's `st.write_stream()`.
- **Observability Platform (LangSmith Cloud)**:
  - Capture telemetry automatically via environment variables (`LANGCHAIN_TRACING_V2=true`).
  - Group multi-turn chat sessions into structured threads under `chatbot-project`.

### Execution Steps:

- **Database Connection & Checkpointer**: Initialize SQLite and attach `SqliteSaver` to our LangGraph state graph.
- **Thread Extraction & Discovery**: Use `checkpointer.list(None)` to discover all unique conversation threads.
- **Session & Title Hydration**: Initialize `st.session_state` with threads and human-friendly titles fetched from SQLite.
- **Dual Metadata Configuration**: Pass `thread_id` and `session_id` in `CONFIG["metadata"]` to enable LangSmith thread grouping.
- **Sidebar UI & Thread Switching**: Render clickable buttons for each historical conversation and a "New Chat" creator.
- **Main Chat & Token Streaming**: Render message histories and stream responses in real-time while logging telemetry to LangSmith.

![LangGraph + SQLite Chatbot Architecture & Telemetry Dataflow](images/project_architecture_plan_of_action_observability_in_langgraph_1.png)
_Figure 1: High-level system architecture and telemetry dataflow between the User, Streamlit Frontend, LangGraph Backend with SQLite persistence, and LangSmith Cloud Observability._

![LangGraph + SQLite Chatbot Architecture with Plan of Action & Execution Steps](images/project_architecture_plan_of_action_observability_in_langgraph_2.png)
_Figure 2: Comprehensive system architecture diagram paired with the detailed Plan of Action and 6-stage Execution Steps workflow._

---

## Step-by-Step Guide

## 1. Building the Observable Backend (`langgraph_database_backend.py`)

### What We're Building

Our backend constructs a stateful conversational workflow using:

- **LLM**: Google Gemini (`gemini-2.5-flash`) via `langchain-google-genai` (with optional OpenAI support).
- **LangGraph**: Orchestrating the conversation graph (`START` → `chat_node` → `END`).
- **SQLite Checkpointer (`SqliteSaver`)**: Persisting checkpoint state into a local disk database (`chatbot.db`).
- **Child Run Config Propagation**: Using `RunnableConfig` in `chat_node` to propagate `thread_id` and `session_id` into the LLM call.
- **Thread Discovery (`retrieve_all_threads`)**: Querying the checkpointer to return all saved session threads.

![LangGraph with SQLite Chatbot Code Workflow](images/observability_in_langgraph_workflow.png)
_Figure 3: Conceptual LangGraph code workflow illustrating execution flow from `START` to `chat_node` and terminating at `END`._

### Understanding the Workflow: A Visual Breakdown

**START**

- The entry point where the user's message input, thread configuration (`thread_id`), and LangSmith metadata enter the graph.

**chat_node**

- Extracts the message history from the state.
- Accepts `config: RunnableConfig` and passes `config=config` to `llm.invoke(messages, config=config)`.
- The LLM generates the response while inheriting thread metadata for LangSmith tracking.
- Appends the assistant's reply back to the message state.

**END**

- Execution concludes, `SqliteSaver` commits the updated state snapshot to `chatbot.db`, and the complete trace is flushed to LangSmith.

---

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig
from dotenv import load_dotenv
from pathlib import Path
import sqlite3
```

- **Core LangGraph & LangChain**: Imports `StateGraph`, `START`, `END`, `BaseMessage`, and `add_messages`.
- **Database Persistence**: We import `sqlite3` and `SqliteSaver` from `langgraph.checkpoint.sqlite`.
- **Config & Metadata Propagation**: We import `RunnableConfig` from `langchain_core.runnables` to pass thread metadata to child model runs.
- **Environment Management**: `load_dotenv` and `Path` handle loading API keys and LangSmith settings reliably.

---

### 2: Configure Environment Variables

```python
# Load environment variables from the local directory
load_dotenv(Path(__file__).parent / ".env")
```

- Loads your `GOOGLE_API_KEY` (or `OPENAI_API_KEY`) and LangSmith configuration (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT`, `LANGCHAIN_API_KEY`) from the `.env` file into the runtime environment.
- Using `Path(__file__).parent / ".env"` guarantees that environment variables are discovered regardless of the terminal working directory.

---

### 3: Initialize the LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- We initialize `ChatGoogleGenerativeAI` configured with `gemini-2.5-flash`.
- An optional OpenAI `ChatOpenAI(model="gpt-4o-mini")` setup is provided for easy switching.
- Because `LANGCHAIN_TRACING_V2=true` is set in `.env`, the model automatically attaches callbacks to send tokens, latency, and cost telemetry to LangSmith.

---

### 4: Define the State (ChatState)

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

- **`ChatState`**: Holds the conversation messages.
- **`add_messages` Reducer**: Appends new human and AI messages to the existing list rather than overwriting previous history, maintaining the full conversational context across turns.

---

### 5: Define the Workflow Node (`chat_node`) with Config Propagation

```python
def chat_node(state: ChatState, config: RunnableConfig) -> ChatState:
    messages = state['messages']
    # Explicitly propagate config to ensure child LLM runs inherit thread metadata
    response = llm.invoke(messages, config=config)
    return {"messages": [response]}
```

- **Receives `RunnableConfig`**: LangGraph automatically injects the active runtime configuration (including parent trace IDs and custom metadata) into the second parameter.
- **Child Run Propagation**: By calling `llm.invoke(messages, config=config)`, the child LLM span explicitly inherits `thread_id` and `session_id`. This directly satisfies LangSmith's requirement that child spans contain thread metadata for accurate session-level token counting and cost aggregation.
- Returns a dictionary with the generated assistant `response` appended to the state.

---

### 6: Configure SQLite Database & Checkpointer

```python
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn=conn)
```

- **`sqlite3.connect`**: Connects to or creates the local `chatbot.db` database file on disk.
- **`check_same_thread=False`**: Critical for web frameworks like Streamlit where different user interactions or streaming loops execute across distinct worker threads.
- **`SqliteSaver(conn=conn)`**: Acts as our persistence engine, automatically serializing and saving state checkpoints into SQLite tables.

---

### 7: Build and Compile the Graph

```python
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
```

- **Node Registration**: Registers `chat_node` inside the state graph.
- **Edge Routing**: Routes execution from `START` → `chat_node` → `END`.
- **Compilation**: Compiles the graph with `checkpointer=checkpointer`, producing the executable `chatbot` runnable ready for invocation and streaming.

---

### 8: Retrieve Stored Threads (`retrieve_all_threads`)

```python
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)
```

- **`checkpointer.list(None)`**: Queries all checkpoint records saved in the SQLite database across all historical sessions.
- **Thread Extraction**: Pulls the unique `thread_id` from each checkpoint's configurable dictionary and returns them as a deduplicated list to populate the frontend sidebar on startup.

---

### 9: Workflow Graph Topology

```python
from IPython.display import Image
Image(chatbot.get_graph().draw_mermaid_png())
```

![LangGraph with SQLite Chatbot with Database Integration Graph](images/observability_in_langgraph_graph.png)
_Figure 4: Compiled StateGraph topology displaying nodes (`__start__`, `chat_node`, `__end__`) and persistent checkpoint routing._

---

## 2. Building the Observable Frontend (`streamlit_frontend_database.py`)

### What We're Building

The frontend provides a ChatGPT-like web interface powered by Streamlit:

- **UUID v7 Thread Generation**: Creates time-ordered conversation IDs recommended by LangSmith.
- **Session Setup & Database Thread Hydration**: Automatically loads all threads from SQLite on startup.
- **Dynamic Human-Friendly Chat Titles**: Replaces cryptic UUIDs with the first 25 characters of the user's initial prompt (`first_user_msg[:25]`).
- **Sidebar UI & Thread Switching**: Enables switching between active conversations while maintaining state isolation.
- **Dual Metadata Thread Tracking**: Passes `thread_id` to `configurable` (for LangGraph) and to `metadata` (for LangSmith thread grouping).
- **Token Streaming**: Streams assistant responses live using `chatbot.stream(..., stream_mode="messages")`.

---

### 1: Imports and UUID v7 Utility Functions

```python
import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage
from langsmith import uuid7

# **************************************** utility functions *************************


def generate_thread_id():
    # LangSmith recommends using UUID v7 for time-ordered thread tracking
    return str(uuid7())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(st.session_state["thread_id"])
    st.session_state["message_history"] = []
    st.session_state["chat_titles"][thread_id] = "New Chat"


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])
```

- **`from langsmith import uuid7`**: Imports LangSmith's official UUID v7 generator.
- **`generate_thread_id`**: Returns `str(uuid7())`. Because UUID v7 embeds a millisecond timestamp in its most significant bits, new chat threads are naturally time-ordered and chronologically sortable in LangSmith and databases.
- **`reset_chat`**: Generates a new UUID v7 thread, registers it in `chat_threads`, clears the active message display, and defaults its title to `"New Chat"`.
- **`add_thread`**: Appends the thread ID to our session thread list if not already present.
- **`load_conversation`**: Calls `chatbot.get_state()` with `str(thread_id)` to retrieve historical messages directly from SQLite.

---

### 2: Session Setup & Database Thread Hydration

```python
# **************************************** Session Setup ******************************
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

# Populate chat titles for threads loaded from SQLite database
for tid in st.session_state["chat_threads"]:
    if tid not in st.session_state["chat_titles"]:
        messages = load_conversation(tid)
        first_user_msg = next(
            (m.content for m in messages if isinstance(m, HumanMessage)), None
        )
        st.session_state["chat_titles"][tid] = (
            first_user_msg[:25] if first_user_msg else "New Chat"
        )

add_thread(st.session_state["thread_id"])

if st.session_state["thread_id"] not in st.session_state["chat_titles"]:
    st.session_state["chat_titles"][st.session_state["thread_id"]] = "New Chat"
```

- **Database Hydration**: `st.session_state["chat_threads"]` is populated directly by `retrieve_all_threads()`, loading all previously persisted conversations on startup.
- **Dynamic Title Generation**: For each thread loaded from the database, we fetch its messages via `load_conversation(tid)`, find the first `HumanMessage`, and take its first 25 characters (`first_user_msg[:25]`). If empty, it defaults to `"New Chat"`.
- **Session Continuity**: Ensures that refreshing the browser retains all past conversations while establishing an active thread ID ready for user input.

---

### 3: Sidebar UI & Thread Switching

```python
# **************************************** Sidebar UI *********************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    chat_title = st.session_state["chat_titles"].get(thread_id, "New Chat")
    if st.sidebar.button(chat_title, key=f"chat_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            temp_messages.append({"role": role, "content": msg.content})

        st.session_state["message_history"] = temp_messages
```

- **"New Chat" Button**: Clears the conversation area and generates a fresh UUID v7 thread.
- **Reverse Chronological List**: Renders conversation buttons in reverse order (`[::-1]`), placing the newest conversations at the top.
- **Readable Labels**: Buttons display `chat_title` (e.g., _"Hi"_, _"Give me the Roadmap for G"_) instead of raw UUIDs.
- **Thread Switching**: Clicking any conversation button retrieves its historical messages from SQLite and populates `st.session_state["message_history"]`, immediately rendering the selected conversation.

---

### 4: Main Chat UI, Metadata Configuration & Real-Time Token Streaming

```python
# **************************************** Main UI ************************************

# loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:

    # If chat only has default title → set first message as the title
    if (
        st.session_state["chat_titles"].get(st.session_state["thread_id"], "New Chat")
        == "New Chat"
    ):
        st.session_state["chat_titles"][st.session_state["thread_id"]] = user_input[:25]

    # first add the message to message_history
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # LangSmith thread grouping configuration:
    # Requires thread_id or session_id in metadata to track multi-turn conversations
    current_thread_id = str(st.session_state["thread_id"])
    CONFIG = {
        "configurable": {"thread_id": current_thread_id},
        "metadata": {
            "thread_id": current_thread_id,
            "session_id": current_thread_id,
        },
        "run_name": "chat_turn",
    }

    # assistant response with token streaming
    with st.chat_message("assistant"):

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage):
                    # yield only assistant tokens
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
```

- **Message Rendering**: Displays historical dialogue using `st.chat_message` with distinct icons for human and assistant messages.
- **First-Message Title Assignment**: When the user sends their first message in a new conversation, the title is automatically updated from `"New Chat"` to `user_input[:25]`.
- **Configuring LangSmith Thread Tracking (`CONFIG`)**:
  - `"configurable": {"thread_id": current_thread_id}`: Directs LangGraph's checkpointer to load and save states to that specific SQLite thread key.
  - `"metadata": {"thread_id": current_thread_id, "session_id": current_thread_id}`: Instructs LangSmith to group this trace under the specified conversation thread. Setting both `thread_id` and `session_id` guarantees compatibility with all LangSmith thread filters and online evaluators.
  - `"run_name": "chat_turn"`: Overrides the generic `"RunnableSequence"` label with a clear, readable identifier in the LangSmith run tree.
- **Token Streaming Filter (`ai_only_stream`)**: Iterates through `chatbot.stream(..., stream_mode="messages")`, filters out non-assistant stream chunks, and yields tokens to `st.write_stream()` for a real-time typewriter effect.
- **State Synchronization**: Once streaming finishes, the complete AI message is added to `st.session_state["message_history"]`.

---

## Testing & Application Walkthrough in LangSmith

### Group 1: Thread 1 — Initial Interaction & Tracing Setup

In our first test, the user initiates a conversation thread and sends a single greeting.

![Streamlit Thread 1 Turn 1](images/observability_in_langgraph_thread1_1.png)
_Figure 5: Streamlit chat interface launching Thread 1, executing the first interaction (`"Hi"`) with real-time assistant token streaming._

- **Step Progression & Context**: The user opens the Streamlit application and submits `"Hi"`. The frontend generates a unique UUID v7 identifier for Thread 1, invokes `chatbot.stream()`, and streams the assistant's reply (`"Hi there! How can I help you today?"`).

![LangSmith Projects Dashboard](images/observability_in_langgraph_thread1_2.png)
_Figure 6: LangSmith Projects dashboard registering `chatbot-project` and recording its first live execution trace._

- **Follow-up from Figure 5 to Figure 6**: Moving from the local UI to the LangSmith cloud dashboard, `chatbot-project` appears in the projects list, showing 1 logged trace recorded seconds after the user's initial interaction.

![LangSmith Traces View Turn 1](images/observability_in_langgraph_thread1_3.png)
_Figure 7: LangSmith project Traces tab logging the `chat_turn` root run with input (`human: Hi`), output (`ai: Hi there!...`), and execution latency of 1.74s._

- **Follow-up from Figure 6 to Figure 7**: Clicking into `chatbot-project` opens the Traces table. Our custom run name `chat_turn` appears with the input `human: Hi`, output `ai: Hi there! How can I hel...`, and an overall latency of 1.74s.

![LangSmith Threads Tab Thread 1](images/observability_in_langgraph_thread1_4.png)
_Figure 8: LangSmith Threads dashboard grouping the trace into a dedicated conversation thread (`473a56e4-...`) displaying turn count (`⇋ 1`) and P50 latency (1.74s)._

- **Follow-up from Figure 7 to Figure 8**: Switching from the Traces tab to the **Threads** tab confirms that passing `metadata={"thread_id": ...}` successfully grouped the trace into an active thread (`473a56e4-...`) showing 1 completed turn (`⇋ 1`) and a median latency of 1.74s.

![LangSmith Thread 1 Turn 1 Drilldown](images/observability_in_langgraph_thread1_5.png)
_Figure 9: LangSmith Thread Details view for Turn 1 dissecting execution latency (1.74s total, 1.65s in `chat_node`), token usage (34 tokens), and Gemini LLM parameters._

- **Follow-up from Figure 8 to Figure 9**: Clicking into the thread opens the Details panel. The left waterfall displays the hierarchical execution: root `chat_turn` (1.74s) → `chat_node` (1.65s) → `ChatGoogleGenerativeAI` (1.65s, consuming 34 tokens for <$0.0001).

---

### Group 2: Thread 1 — Multi-Turn Memory & State Accumulation

Next, the user continues Thread 1 with a follow-up prompt introducing themselves.

![Streamlit Thread 1 Turn 2](images/observability_in_langgraph_thread1_6.png)
_Figure 10: Streamlit chat interface continuing Thread 1 with a follow-up message (`"My name is Shubham"`), with the sidebar title dynamically updated to `"Hi"`._

- **Follow-up from Figure 9 to Figure 10**: Moving from Turn 1 analysis in LangSmith back to the live chat interface, the user enters `"My name is Shubham"`. The model responds with personalized recall (`"Nice to meet you, Shubham! How can I help you today?"`), and the sidebar automatically updates the thread title to `"Hi"` based on the first prompt.

![LangSmith Traces View Consecutive Runs](images/observability_in_langgraph_thread1_7.png)
_Figure 11: LangSmith Traces tab capturing both consecutive executions of `chat_turn` (Turn 1: 1.74s, Turn 2: 2.04s) within the project._

- **Follow-up from Figure 10 to Figure 11**: In the LangSmith Traces view, both executions of `chat_turn` are logged independently: Turn 1 (1.74s) and Turn 2 (2.04s), verifying that every individual user turn creates an auditable root trace.

![LangSmith Thread Waterfall Tree](images/observability_in_langgraph_thread1_8.png)
_Figure 12: LangSmith Thread waterfall tree displaying both conversation turns expanded, showing step tags (`graph:step:1`) and child LLM invocations._

- **Follow-up from Figure 11 to Figure 12**: Returning to the Thread view, both turns are now grouped under the single thread. The summary banner tallies cumulative session metrics: 2 turns (`⇋ 2`), 189 total tokens, and <$0.01 total cost. Expanding Turn 1 and Turn 2 displays their underlying `chat_node` and Gemini model runs.

![LangSmith Conversation State Accumulation](images/observability_in_langgraph_thread1_9.png)
_Figure 13: LangSmith Thread Turn 2 drilldown verifying full conversational context accumulation in LangGraph state across multiple turns._

- **Follow-up from Figure 12 to Figure 13**: Inspecting the Details panel for Turn 2 proves how LangGraph state checkpointing functions in production: the model received the accumulated history (`User: Hi` → `AI: Hi there!...` → `User: My name is Shubham`), allowing the LLM to recall conversational context.

---

### Group 3: Thread 2 — Thread Isolation & Concurrent Session Tracking

To test thread isolation, the user clicks "New Chat" and begins an independent topic.

![Streamlit Thread 2 New Chat](images/observability_in_langgraph_thread_1.png)
_Figure 14: Streamlit chat interface launching an independent second conversation (Thread 2) querying `"Give me the Roadmap for Generative AI"`._

- **Follow-up from Figure 13 to Figure 14**: Transitioning from Thread 1's state inspection, the user clicks "New Chat" to generate a fresh UUID v7 thread ID. The user asks `"Give me the Roadmap for Generative AI"`. The sidebar lists both active threads (`"Give me the Roadmap for G"` and `"Hi"`), maintaining isolated conversation histories in SQLite.

![LangSmith Multi-Thread Traces](images/observability_in_langgraph_thread2_2.png)
_Figure 15: LangSmith project Traces view aggregating execution traces across multiple concurrent conversation threads (3 total runs)._

- **Follow-up from Figure 14 to Figure 15**: In the LangSmith Traces table, all 3 runs across both threads appear together chronologically. The newest long-form generation (`"Give me the Roadmap..."`) completed in 21.52s, clearly distinct from the earlier short conversational turns (1.74s and 2.04s).

![LangSmith Multi-Thread Dashboard](images/observability_in_langgraph_thread2_3.png)
_Figure 16: LangSmith Threads dashboard displaying both distinct conversation threads (`01a1bc88-...` and `473a56e4-...`) tracked concurrently side-by-side._

- **Follow-up from Figure 15 to Figure 16**: Opening the **Threads** tab confirms perfect thread isolation:
  - **Thread 2** (`01a1bc88-...`): 1 turn (`⇋ 1`), First input: `"Give me the Roadmap for Generative AI"`, P50 Latency: 21.65s.
  - **Thread 1** (`473a56e4-...`): 2 turns (`⇋ 2`), First input: `"Hi"`, P50 Latency: 1.74s.
    Traces from different users or sessions never collide or corrupt each other's metrics.

![LangSmith Thread 2 Detailed Drilldown](images/observability_in_langgraph_thread2_4.png)
_Figure 17: Granular thread drilldown for Thread 2 showing comprehensive execution metrics (21.52s latency, 4.317K tokens, $0.0108 cost) for the detailed Generative AI roadmap._

- **Follow-up from Figure 16 to Figure 17**: Selecting Thread 2 in LangSmith displays the resource consumption for complex multi-phase responses: 4,317 tokens consumed, an execution duration of 21.52s, and an exact cost calculation of $0.0108.

---

## LangSmith Observability & SQLite Under the Hood

### 1. SQLite Database Persistence (`chatbot.db`)

When `SqliteSaver` is initialized, it automatically manages internal SQLite tables inside `chatbot.db`:

- **`checkpoints`**: Stores serialized snapshots of graph state for every thread and execution step.
- **`checkpoint_blobs`**: Stores larger payloads and serialized message objects.
- **`checkpoint_writes`**: Tracks pending writes and intermediate channel updates.

Because everything is committed to disk, restarting the Streamlit server or turning off your machine does not wipe out your conversations!

### 2. LangSmith Observability Engine

When `LANGCHAIN_TRACING_V2=true` is enabled, LangSmith intercepts every graph step and LLM invocation:

- **Trace Waterfall**: Captures start/end timestamps, measuring exact execution duration for graph routing versus model generation.
- **Thread Aggregation**: Associates traces sharing the same `thread_id` or `session_id` into a cohesive conversational trajectory.
- **Token & Cost Accounting**: Automatically parses model output metadata (`usage_metadata`), tabulating input prompt tokens, output completion tokens, reasoning tokens, and total dollar expenditure.
- **Trajectory vs Turns vs Details Views**:
  - **Trajectory view (`T`)**: High-level conversational chat bubbles.
  - **Turns view**: Per-turn input/output cards with token metrics.
  - **Details view (`D`)**: In-depth debugging layer showing raw JSON payloads, model hyperparameters, and child spans.

---

## Installation & Running the Application

### 1. Install Required Packages

Ensure all dependencies, including `langgraph-checkpoint-sqlite` and `langsmith`, are installed:

```bash
pip install langgraph langgraph-checkpoint-sqlite langchain-google-genai streamlit python-dotenv langsmith
```

### 2. Configure Your Environment Variables

Create a `.env` file in the root of `16_Observability_in_LangGraph`:

```env
# Google Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# LangSmith Tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=chatbot-project
```

### 3. Run the Streamlit Application

Launch the Streamlit app from your terminal:

```bash
streamlit run .\streamlit_frontend_database.py
```

---

## Conclusion

- In this tutorial, we upgraded our persistent SQLite chatbot with **enterprise-grade observability powered by LangSmith**.
- By leveraging **UUID v7** identifiers via `from langsmith import uuid7`, conversation threads are naturally time-ordered and chronologically sorted.
- Configuring `CONFIG["metadata"]` with `thread_id` and `session_id` allows LangSmith to seamlessly group multiple turns into unified **Threads**, providing conversation-level token usage, cost accounting, and latency percentiles.
- Propagating `RunnableConfig` into `chat_node` guarantees that child LLM calls inherit thread metadata, ensuring complete auditability across complex conversational graphs.
