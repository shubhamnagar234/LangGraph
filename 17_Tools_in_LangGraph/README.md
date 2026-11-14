# Tools in LangGraph | Agentic AI with ToolNode & tools_condition

## Overview

In the previous chapters, we built a persistent, multi-threaded chatbot using **LangGraph** and **SQLite** (`SqliteSaver`), complete with **LangSmith Observability** for token and latency analytics. While that chatbot could recall historical dialogue and stream tokens seamlessly, its capabilities were strictly confined to the knowledge stored inside the model's weights. It could not browse the live web, fetch current stock prices, or calculate arithmetic without hallucination risk.

In this tutorial, we evolve our chatbot from a passive conversational agent into an **Agentic AI** capable of performing real-world actions using **Tools in LangGraph**.

By leveraging LangGraph's prebuilt **`ToolNode`** and **`tools_condition`**, the chatbot gains the ability to:

- **Autonomously Recognize Tool Calling Intent**: Distinguish between normal dialogue (e.g., _"Hello! How are you?"_) and requests requiring external execution (e.g., _"What is 1234 _ 6789?"_ or _"What is the stock price of Apple?"\*).
- **Execute Multiple Specialized Tools**: Call web search via **DuckDuckGo**, run mathematical computations through a **Custom Calculator**, and query real-time financial market data via **Alpha Vantage**.
- **Perform Multi-Step ReAct Reasoning**: Connect tool outputs back into the LLM in an iterative execution loop (`chat_node` → `tools_condition` → `ToolNode` → `chat_node`), allowing the model to use tool responses to inform follow-up actions or synthesize polished answers.
- **Provide Transparent Frontend UX**: Display live, non-intrusive status indicators in **Streamlit** (`st.status()`) informing users exactly which tool is running, while filtering out raw internal payloads and streaming only clean assistant tokens.

---

## Key Capabilities: Moving from Conversational Bot to Agentic AI

- **Beyond Chatting**: While the agent handles standard conversation effortlessly, it autonomously detects when a user query requires invoking an external API or custom Python function.
- **Implemented Tool Integrations**:
  - **Custom Calculator**: Performs arithmetic operations (`add`, `sub`, `mul`, `div`) with precision, eliminating LLM mathematical hallucination.
  - **Internet Search**: Uses DuckDuckGo (`DuckDuckGoSearchRun` with `DuckDuckGoSearchAPIWrapper`) to retrieve real-time news, current events, and live web information.
  - **Stock Price Tool**: Retrieves live market quotes (open, high, low, price, volume) for ticker symbols (`AAPL`, `GOOGL`, `TSLA`) via the Alpha Vantage API.
- **Multi-Step Execution (Chaining)**: Supports autonomous ReAct loops—e.g., searching the web for a company's parent firm (discovering Google is owned by Alphabet Inc.) and subsequently invoking the stock tool to retrieve Alphabet's ticker quote (`GOOGL`).
- **Resilient Error Handling**: Built with `handle_tool_errors=True` on `ToolNode` so that external network drops, DNS errors, or invalid symbols never crash the runtime; instead, errors are captured as tool feedback for the LLM to explain.
- **Dynamic Thread Renaming & Database Persistence**: Checkpoints conversational states in SQLite (`chatbot.db`) and automatically titles conversations using the first 25 characters of the user's initial prompt.

---

## Core Architectural Components: `ToolNode` & `tools_condition`

Enabling agentic tool calling in LangGraph requires two primary pre-built architectural components:

### 1. `ToolNode`

In LangGraph, `ToolNode` (`from langgraph.prebuilt import ToolNode`) is a specialized, ready-made node that serves as the bridge between your graph and external tools (Python functions, APIs, or LangChain tools).

- **Comparison to Standard Nodes**: In a custom LangGraph node, you write a function taking state and returning state. A `ToolNode` is a prebuilt executor designed specifically to accept a registered list of tools (`tools = [search_tool, get_stock_price, calculator]`).
- **Primary Responsibilities**:
  - **Listening**: Actively monitors state for tool call requests (`tool_calls`) emitted by the Large Language Model.
  - **Execution**: When a tool call is identified, `ToolNode` routes the call with its extracted arguments to the corresponding tool function.
  - **State Integration**: Captures the raw output from the executed tool, wraps it into a `ToolMessage`, and injects it back into the graph's message channel.
  - **Error Interception**: When initialized with `handle_tool_errors=True`, any tool-level exception is trapped and converted into a descriptive error message rather than crashing the application.

### 2. `tools_condition`

In LangGraph, `tools_condition` (`from langgraph.prebuilt import tools_condition`) is a pre-built conditional edge function that acts as the intelligent routing controller.

- **Decision-Making Role**: Inspects the latest `AIMessage` produced by `chat_node` to determine the workflow's next path:
  - _"Did the LLM request an external tool call, or did it generate a conversational text response?"_
- **Routing Logic**:
  - **Route to Tools (`"tools"`)**: If the model generated one or more `tool_calls`, `tools_condition` routes execution flow directly to `ToolNode`.
  - **Route to Termination (`END`)**: If no tool calls were requested, execution routes to `END` to conclude the turn and return the final answer to the user.

---

## Looping Architecture & Multi-Step Reasoning (ReAct Pattern)

Connecting the output of `ToolNode` back to the LLM forms an iterative **ReAct (Reason + Act)** execution loop:

```
          ┌────────────────────────────────────────┐
          │                                        │
          ▼                                        │
     [chat_node] ────► (tools_condition)           │
          │                   │                    │
          │ (No tool call)    │ (Tool call)        │
          ▼                   ▼                    │
        [END]             [ToolNode] ──────────────┘
```

This looping architecture unlocks **autonomous multi-step reasoning**:

1. **User Prompt**: The user asks a question (e.g., _"What is the product of 1234 and 6789?"_).
2. **LLM Evaluation**: `chat_node` invokes the model. The model determines that exact calculation requires an external tool and generates a structured tool call: `calculator(first_num=1234, second_num=6789, operation="mul")`.
3. **Conditional Routing**: `tools_condition` detects the tool call and routes execution to `ToolNode`.
4. **Tool Execution**: `ToolNode` executes the Python function, obtaining `8377626`, and appends a `ToolMessage` to the state.
5. **Looping Back**: The graph routes back to `chat_node`. The LLM receives the calculation result in its prompt context and formulates a natural language answer: _"The product of 1234 and 6789 is 8,377,626."_
6. **Completion**: Since the second LLM generation contains no further tool calls, `tools_condition` directs the graph to `END`.

---

## Project Architecture

### Plan of Action

- **Back-End (`langgraph_tool_backend.py`)**:
  - Connect to a local SQLite database (`chatbot.db`) with `check_same_thread=False` to ensure thread safety across Streamlit's runtime.
  - Implement three production-ready tools: DuckDuckGo Search (with explicit `us-en` region configuration), an arithmetic Calculator, and Alpha Vantage live stock price retrieval.
  - Bind the tool schemas to Google Gemini (`gemini-2.5-flash`) via `llm.bind_tools(tools)`.
  - Instantiate `ToolNode(tools, handle_tool_errors=True)` to execute tool calls safely without unhandled exception crashes.
  - Construct a cyclic `StateGraph` looping `tools` back into `chat_node`.
  - Expose `retrieve_all_threads()` to populate the sidebar with historical conversations.
- **Front-End (`streamlit_frontend_tool.py`)**:
  - On launch, retrieve historical threads from SQLite and dynamically derive titles (`first_user_msg[:25]`).
  - Pass runtime configurations (`configurable={"thread_id": ...}`) and LangSmith metadata (`metadata={"thread_id": ...}`).
  - Stream LLM tokens in real time via `chatbot.stream(..., stream_mode="messages")`.
  - Render an interactive `st.status()` container whenever a `ToolMessage` appears in the stream, indicating active execution (e.g., `🔧 Using calculator …` → `✅ Tool finished`).
  - Filter out raw internal `ToolMessage` objects and empty tool-call payloads, displaying only final user and assistant messages.
- **Observability Platform (LangSmith Cloud)**:
  - Automatically log telemetry under the project name `LangGraph Tool`.
  - Capture the complete multi-turn run tree, showing LLM calls, tool inputs/outputs, latencies, and token consumption.

### Execution Steps:

1. **Environment Configuration**: Load API keys (`GOOGLE_API_KEY`, `ALPHA_VANTAGE_API_KEY`, and `LANGCHAIN_*`) securely from local `.env`.
2. **Tool Definition & Binding**: Wrap tools using `@tool` and register them with `llm.bind_tools()`.
3. **Graph Assembly**: Connect `chat_node` to `ToolNode` conditionally via `tools_condition` and cycle back.
4. **Database Checkpointing**: Attach `SqliteSaver` to serialize state across conversation turns.
5. **Interactive UI with Status Containers**: Implement dynamic chat renaming and live tool status widgets in Streamlit.
6. **Telemetry Verification**: Inspect traces and execution waterfalls in LangSmith.

![Tools in LangGraph Architecture & Plan of Action](images/project_architecture_plan_of_action_tools_in_langgraph.png)
_Figure 1: End-to-end architecture and plan of action showing the dataflow between the User, Streamlit Frontend, LangGraph Backend with cyclic ToolNode execution, and LangSmith Observability._

---

## Step-by-Step Guide

## 1. Building the Agentic Backend (`langgraph_tool_backend.py`)

### What We're Building

The backend establishes an agentic workflow using:

- **LLM**: Google Gemini (`gemini-2.5-flash`) bound with tool schemas.
- **Tools**: DuckDuckGo search, custom calculator, and Alpha Vantage stock quotes.
- **ToolNode**: Prebuilt execution node with `handle_tool_errors=True`.
- **tools_condition**: Routing conditional edge directing between tool execution and graph exit.
- **SqliteSaver**: SQLite checkpointer persisting conversation state into `chatbot.db`.

---

### 1: Imports & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities.duckduckgo_search import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import tool
from dotenv import load_dotenv
from pathlib import Path
import os
import sqlite3
import requests
```

- **LangGraph Core & Prebuilt**: Imports `StateGraph`, `START`, `END`, `add_messages`, alongside `ToolNode` and `tools_condition`.
- **Tool Utilities**: Imports `tool` decorator, `DuckDuckGoSearchRun`, and `DuckDuckGoSearchAPIWrapper`.
- **Persistence & Requests**: Imports `SqliteSaver`, `sqlite3`, and `requests` for Alpha Vantage API calls.

---

### 2: Configure Environment Variables & Project Telemetry

```python
os.environ["LANGSMITH_PROJECT"] = "LangGraph Tool"

# Load environment variables
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()  # Fallback to parent/working directory .env if present
```

- **Project Naming**: Sets `LANGSMITH_PROJECT="LangGraph Tool"` to organize telemetry traces in LangSmith.
- **Robust Path Resolution**: Resolves `.env` relative to the file location, ensuring API keys load regardless of the working directory.

---

### 3: Initialize the Large Language Model (LLM)

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes Google Gemini `gemini-2.5-flash`, which natively supports tool schema binding and function calling.

---

### 4: Define External Tools (DuckDuckGo, Calculator, Alpha Vantage)

```python
# 1. DuckDuckGo Web Search Tool
search_wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=search_wrapper, handle_tool_error=True)


# 2. Custom Calculator Tool
@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


# 3. Alpha Vantage Stock Price Tool
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    try:
        api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "POGTOQA5IH5IO6FY")
        url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
        r = requests.get(url, timeout=10)
        return r.json()
    except Exception as e:
        return {"error": f"Failed to retrieve stock quote for {symbol}: {str(e)}"}
```

- **DuckDuckGo Search**: Passing `region="us-en"` into `DuckDuckGoSearchAPIWrapper` ensures Wikipedia lookups resolve through `en.wikipedia.org` instead of failing on invalid DNS subdomains. `handle_tool_error=True` ensures internal errors return cleanly as strings.
- **Calculator**: Decorated with `@tool`. Type annotations (`float`, `str`) and docstrings are parsed into the JSON schema that tells the LLM how to invoke it.
- **Stock Price Tool**: Calls Alpha Vantage's `GLOBAL_QUOTE` endpoint with a timeout and safe error capture.

---

### 5: Bind Tools to the LLM (Schema Binding)

```python
tools = [search_tool, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)
```

- Converts tool functions and wrappers into OpenAI/Gemini compatible function-calling schemas and binds them to the model instance via `llm.bind_tools()`.

---

### 6: Define the Graph State (ChatState)

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

- Uses `Annotated` with `add_messages` to ensure conversational history, tool call requests, and tool response messages append sequentially rather than overwriting previous entries.

---

### 7: Define the Chat Node (chat_node)

```python
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}
```

- Passes accumulated message history into `llm_with_tools`.
- Returns either an `AIMessage` containing conversational text or an `AIMessage` with attached `tool_calls`.

---

### 8: Initialize ToolNode with Resilient Error Handling

```python
tool_node = ToolNode(tools, handle_tool_errors=True)
```

- Passes the registered tool list to `ToolNode`.
- Setting `handle_tool_errors=True` ensures that any unexpected network or API exception is caught and delivered to the LLM as a `ToolMessage` rather than crashing the execution loop.

---

### 9: Configure SQLite Database Persistence (SqliteSaver)

```python
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
```

- Initializes `chatbot.db` with `check_same_thread=False`, allowing safe cross-thread database operations under Streamlit.

---

### 10: Build and Compile the Cyclic Graph

```python
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)
```

- **Node Registration**: Adds `chat_node` and `tools` (`ToolNode`).
- **Entry Edge**: Directs `START` to `chat_node`.
- **Conditional Routing**: `tools_condition` routes from `chat_node` to `"tools"` if tool calls exist, or to `END` if answered.
- **Cyclic Loop Edge**: Routes from `"tools"` back to `"chat_node"`, completing the ReAct loop.
- **Compilation**: Attaches `checkpointer=checkpointer` to persist state across turns.

---

### 11: Retrieve Saved Conversation Threads (retrieve_all_threads)

```python
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
```

- Queries the SQLite checkpointer to extract all distinct conversation thread IDs.

---

### 12: Workflow Graph Topology

```python
from IPython.display import Image
Image(chatbot.get_graph().draw_mermaid_png())
```

![Tools in LangGraph Compiled StateGraph Topology](images/tools_in_langgraph_graph.png)
_Figure 2: Compiled StateGraph topology illustrating the entry point `__start__` leading to `chat_node`, conditional edge routing via `tools_condition` to `__end__` or `tools`, and the cyclic edge returning from `tools` back to `chat_node`._

---

## 2. Building the Interactive Frontend (`streamlit_frontend_tool.py`)

### What We're Building

The frontend provides an interactive, ChatGPT-like interface featuring:

- **UUID Thread Management**: Generates unique session IDs and tracks conversations.
- **Dynamic Thread Renaming**: Scans SQLite messages on startup to hydrate meaningful titles (`user_input[:25]`).
- **Live Tool Status Indicators**: Uses `st.status()` to visually inform users when a tool is running.
- **Assistant Token Streaming**: Streams `AIMessage` tokens live while filtering out raw `ToolMessage` payloads.

---

### 1: Imports and UUID Utility Functions

```python
import streamlit as st
from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid


def generate_thread_id():
    return uuid.uuid4()


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["chat_titles"][thread_id] = "New Chat"


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    return state.values.get("messages", [])
```

- Provides helper routines to generate thread IDs, reset conversations, register new threads, and retrieve past message states.

---

### 2: Session Setup & Dynamic Title Hydration

```python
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

- Reads stored threads from SQLite and derives a human-readable title from the first `HumanMessage`.
- Initializes active thread state with fallback `"New Chat"`.

---

### 3: Sidebar UI & Thread Switching with Dynamic Titles

```python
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
                temp_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage) and msg.content:
                temp_messages.append({"role": "assistant", "content": msg.content})
        st.session_state["message_history"] = temp_messages
```

- Displays clickable buttons for each saved chat using its derived title.
- When clicked, loads historical messages, cleanly filtering out internal `ToolMessage` payloads and displaying only user prompts and assistant replies.

---

### 4: Main Chat UI, Real-Time Token Streaming & Live Tool Status Indicators

```python
# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # If chat only has default title -> set first message as the title
    if (
        st.session_state["chat_titles"].get(st.session_state["thread_id"], "New Chat")
        == "New Chat"
    ):
        st.session_state["chat_titles"][st.session_state["thread_id"]] = user_input[:25]

    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    current_thread_id = str(st.session_state["thread_id"])
    CONFIG = {
        "configurable": {"thread_id": current_thread_id},
        "metadata": {"thread_id": current_thread_id},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant message
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
```

- **Dynamic Chat Renaming**: Sets `chat_titles` to `user_input[:25]` on the first turn.
- **Status Container (`st.status`)**: Detects `ToolMessage` chunks and dynamically creates/updates the status box (e.g., `🔧 Using calculator …`). When generation completes, updates state to `"complete"` (`✅ Tool finished`).
- **Token Filtering**: Yields tokens only when `isinstance(message_chunk, AIMessage)` is true, ensuring seamless typewriter streaming without exposing JSON payloads.

---

## Testing & Application Walkthrough in LangSmith

The following test walkthrough validates our multi-tool architecture across mathematical calculations, stock price retrieval, dynamic sidebar chat titles, and cloud observability in LangSmith.

---

### Group 1: Mathematical Calculation via Custom Calculator Tool

In our first test, the user asks the chatbot to calculate a large numerical product.

![Calculator Tool In Progress](images/tools_in_langgraph_1.png)
_Figure 3: Streamlit chat interface executing the user query `"What is the product of 1234 and 6789?"`, showing the live animated status container `🔧 Using calculator …` while generating the assistant response._

- **Step Progression & Context**: The user submits `"What is the product of 1234 and 6789?"`. The model identifies that arithmetic is required, generates a tool call for `calculator`, and Streamlit displays the interactive status container `🔧 Using calculator …` while computing the result.

![Calculator Tool Completed](images/tools_in_langgraph_2.png)
_Figure 4: Streamlit chat interface after tool completion, displaying the finalized status container `✔ Tool finished` and the calculated output (`"The product of 1234 and 6789 is 8,377,626."`)._

- **Follow-up from Figure 3 to Figure 4**: Once `ToolNode` executes the calculation and passes `8,377,626.0` back to `chat_node`, the status widget collapses to `✔ Tool finished`, and the model streams the final answer directly below it.

![LangSmith Projects Dashboard](images/tools_in_langgraph_3.png)
_Figure 5: LangSmith Projects dashboard registering the `LangGraph Tool` project, recording live execution traces from the chatbot._

- **Follow-up from Figure 4 to Figure 5**: Navigating to the LangSmith cloud dashboard, the dedicated `LangGraph Tool` project appears in the project list, showing active recorded traces seconds after running the calculation.

![LangSmith Traces View](images/tools_in_langgraph_4.png)
_Figure 6: LangSmith project Traces tab recording root runs (`chat_turn`), inputs, outputs, execution latencies (4.66s to 4.84s), and captured exception states._

- **Follow-up from Figure 5 to Figure 6**: Clicking into `LangGraph Tool` reveals the Traces table. All conversational runs are logged with their root name `chat_turn`, alongside latency metrics and input/output summaries. Notice how earlier unhandled errors (`DDGSException`) are fully auditable, confirming the necessity of `handle_tool_errors=True`.

![LangSmith Thread View Turn 1 Calculator](images/tools_in_langgraph_5.png)
_Figure 7: LangSmith Thread detail view for Turn 1, showing the waterfall execution tree: `chat_node` (2.14s) -> `tools` [calculator] (0.01s) -> `chat_node` (2.21s), consuming 637 tokens (\$0.0005)._

- **Follow-up from Figure 6 to Figure 7**: Selecting the calculator trace opens the granular Thread view. The waterfall tree clearly proves the cyclic ReAct pattern: `chat_node` generates the tool call, `tools` executes `calculator(operation="mul", first_num=1234, second_num=6789)`, and `chat_node` loops back to format the final textual reply.

---

### Group 2: Live Stock Price Retrieval & Multi-Turn Conversation Memory

In our second test, the user initiates queries for real-time stock prices across consecutive turns.

![Stock Price Tool In Progress](images/tools_in_langgraph_6.png)
_Figure 8: Streamlit chat interface showing multi-turn financial dialogue; Turn 1 returned Google's stock quote (`$295.77`), while Turn 2 executes Apple's stock query with the active status widget `🔧 Using get_stock_price …`._

- **Follow-up from Figure 7 to Figure 8**: Transitioning from the mathematical calculation trace in LangSmith back to the live chat interface, the user initiates an external financial query. Turn 1 asked `"What is the stock price of google?"` (fetching Google's quote). In Turn 2, the user asks `"What is the stock price of Apple?"`, triggering `get_stock_price` while displaying the live status indicator `🔧 Using get_stock_price …`. The sidebar displays dynamically generated chat titles (`"What is the stock price o"` and `"What is the product of 12"`).

![Stock Price Tool Completed](images/tools_in_langgraph_7.png)
_Figure 9: Streamlit chat interface after completing Turn 2, displaying the collapsed status `✔ Tool finished` and the live price of Apple (`$356.27`), with persisted conversation titles in the sidebar._

- **Follow-up from Figure 8 to Figure 9**: Alpha Vantage returns the global quote for `AAPL`, the status container updates to `✔ Tool finished`, and the assistant streams: _"The stock price of Apple (AAPL) is \$356.27."_ Both conversation sessions remain accessible in the sidebar for instant resumption.

![LangSmith Thread Turn 1 Stock Drilldown](images/tools_in_langgraph_8.png)
_Figure 10: LangSmith Thread detail view for Turn 1 of the stock conversation, displaying the complete execution hierarchy: `chat_node` (1.70s) -> `get_stock_price` (1.70s) -> `chat_node` (1.32s) with Alpha Vantage JSON quote data._

- **Follow-up from Figure 9 to Figure 10**: In LangSmith, inspecting Turn 1 reveals how `get_stock_price` was invoked with `symbol: GOOGL`, returning the raw Alpha Vantage JSON payload containing open, high, low, and current price data that `chat_node` synthesized into a concise answer.

![LangSmith Thread Turn 2 Stock Drilldown](images/tools_in_langgraph_9.png)
_Figure 11: LangSmith Thread detail view for Turn 2 (`AAPL`), displaying conversational state accumulation across turns, total thread duration (4.64s P50), and token usage aggregation (1.963K tokens, <\$0.01 cost)._

- **Follow-up from Figure 10 to Figure 11**: Selecting Turn 2 in LangSmith proves full conversational state accumulation: the prompt input includes the prior Google stock discussion, maintaining multi-turn context while consuming 1,215 tokens in 4.66 seconds for an overall session cost under \$0.01.

---

## LangGraph Tool Calling Under the Hood

### 1. Tool Schema Binding (`bind_tools`)

When tools are bound using `llm.bind_tools(tools)`:

1. LangChain inspects each tool's name, type annotations, and docstrings.
2. It generates a standard JSON function-calling schema:
   ```json
   {
     "name": "calculator",
     "description": "Perform a basic arithmetic operation on two numbers.",
     "parameters": {
       "type": "object",
       "properties": {
         "first_num": { "type": "number" },
         "second_num": { "type": "number" },
         "operation": { "type": "string", "enum": ["add", "sub", "mul", "div"] }
       },
       "required": ["first_num", "second_num", "operation"]
     }
   }
   ```
3. During `chat_node` execution, this schema is supplied to Gemini. The model generates structured `tool_calls` arguments instead of plain text whenever external execution is required.

### 2. Execution Flow with `ToolNode` and `tools_condition`

```
User Query: "What is the product of 1234 and 6789?"
  │
  ▼
[START]
  │
  ▼
[chat_node] ──> Model produces AIMessage(tool_calls=[{"name": "calculator", "args": {...}}])
  │
  ▼
(tools_condition) ──> Detects tool_calls != [] ──> Routes to "tools"
  │
  ▼
[ToolNode] ──> Executes calculator(first_num=1234, second_num=6789, operation="mul")
  │            Returns ToolMessage(content='{"result": 8377626.0}', name="calculator")
  │
  ▼
[chat_node] ──> Model receives ToolMessage in context
  │            Produces AIMessage(content="The product of 1234 and 6789 is 8,377,626.")
  │
  ▼
(tools_condition) ──> Detects tool_calls == [] ──> Routes to END
  │
  ▼
[END] ──> Final State committed to SQLite & displayed to User
```

### 3. Production Resiliency: `handle_tool_errors=True`

In default configurations, if a tool raises an unhandled exception (e.g., DNS failure, Alpha Vantage rate limit, or invalid ticker), `ToolNode` re-raises the error, immediately crashing Streamlit.

By configuring `handle_tool_errors=True`:

- `ToolNode` catches all exceptions during execution.
- It converts the traceback into an informative `ToolMessage(content="Error: ...")`.
- The graph transitions smoothly back to `chat_node`, allowing the model to gracefully inform the user of the issue rather than crashing the application.

---

## Installation & Running the Application

### 1. Install Required Packages

Ensure all dependencies, including `langchain-community`, `duckduckgo-search`, `requests`, and `langgraph-checkpoint-sqlite`, are installed:

```bash
pip install langgraph langgraph-checkpoint-sqlite langchain-core langchain-community langchain-google-genai duckduckgo-search requests streamlit python-dotenv langsmith
```

### 2. Configure Your Environment Variables

Create a `.env` file in the root of `17_Tools_in_LangGraph`:

```env
# Google Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# Alpha Vantage Stock API Key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key_here

# LangSmith Observability & Tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=LangGraph Tool
```

### 3. Run the Streamlit Application

Launch the Streamlit web application from your terminal:

```bash
streamlit run .\streamlit_frontend_tool.py
```

---

## Common Pitfalls & Troubleshooting

### 1. `wt.wikipedia.org` DNS Lookup Failure in DuckDuckGo

- **Symptom**: `ddgs.exceptions.DDGSException: DNSError: DNS error: no records found for Query { name: Name("wt.wikipedia.org.") }`.
- **Cause**: Initializing `DuckDuckGoSearchRun(region="us-en")` ignores `region` at the tool level and defaults to `region="wt-wt"`. The underlying `ddgs` library parses the language code as `"wt"` and queries `https://wt.wikipedia.org`, which does not exist on DNS.
- **Fix**: Configure `DuckDuckGoSearchAPIWrapper` explicitly and pass it into `DuckDuckGoSearchRun`:

```python
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities.duckduckgo_search import DuckDuckGoSearchAPIWrapper

search_wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=search_wrapper, handle_tool_error=True)
```

### 2. Streamlit Crash on Tool Exception

- **Symptom**: The entire Streamlit server crashes whenever an external tool hits a network timeout or invalid query.
- **Cause**: By default, LangGraph's `ToolNode` re-raises all tool exceptions (`raise e`), abruptly terminating the execution loop.
- **Fix**: Initialize `ToolNode` with `handle_tool_errors=True`:

```python
tool_node = ToolNode(tools, handle_tool_errors=True)
```

Any failure is caught and injected back into the graph as a `ToolMessage`, allowing the LLM to explain the issue gracefully to the user.

### 3. Google ADC `DefaultCredentialsError`

- **Symptom**: `DefaultCredentialsError: Your default credentials were not found.`
- **Cause**: `load_dotenv()` without arguments defaults to `os.getcwd()`. When launched from subfolders, it may fail to find `.env`, leaving `GOOGLE_API_KEY` unset.
- **Fix**: Load `.env` relative to the script's directory:

```python
from pathlib import Path
from dotenv import load_dotenv

_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()  # Fallback to parent/root .env
```

### 4. Jupyter Notebook `ModuleNotFoundError: No module named 'langchain_community'`

- **Symptom**: Cell 1 of `tools_in_langgraph.ipynb` fails with `ModuleNotFoundError`.
- **Cause**: The notebook editor defaulted to an inactive or empty workspace virtual environment (`.venv`) rather than the Python environment where packages were installed.
- **Fix**: In the top-right corner of the notebook editor in VS Code / IDE, click on the **Kernel** selector $\rightarrow$ choose **"Select Another Kernel..."** $\rightarrow$ select the global Python environment (e.g., Python 3.14).

---

## Conclusion

- In this tutorial, we transitioned our persistent chatbot from a passive text generator into an **Agentic AI** capable of executing real-world tools using LangGraph.
- By binding schemas via `llm.bind_tools()`, leveraging `ToolNode` with resilient error handling (`handle_tool_errors=True`), and orchestrating conditional edges with `tools_condition`, our agent can perform mathematical operations, query live web data, and retrieve stock quotes autonomously.
- Our Streamlit frontend keeps the user experience polished by displaying real-time `st.status()` execution indicators while streaming clean assistant tokens.
- All multi-turn interactions, tool calls, latencies, and token costs are tracked and visualized in **LangSmith** under `LangGraph Tool`.
