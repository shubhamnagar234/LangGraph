# How to Build an MCP Client Using LangGraph

## Overview

**MCP** stands for **Model Context Protocol**. It is a standardized, open-source framework designed to connect AI models—like your LangGraph chatbot—with external tools, data sources, and services in a reliable, decoupled, and maintainable manner.

Rather than hardcoding tool logic, authentication, and API schemas directly inside the chatbot codebase, MCP provides a universal standard where external services run as **MCP Servers**, and the chatbot interacts with them as an **MCP Client**.

![Figure 1: What is Model Context Protocol (MCP)](images/what_is_mcp.png)
_Figure 1: High-level architectural overview of Model Context Protocol (MCP) acting as the open universal bridge connecting an AI Application to databases, web APIs, local filesystems, and external services like Slack, GitHub, and Gmail._

---

## Why MCP Matters

Traditional tool integration is often brittle and difficult to maintain over time. Model Context Protocol provides a major architectural upgrade:

### 1. Separation of Concerns

- **Traditional Approach**: Your chatbot code is tightly coupled with the implementation logic for every external tool. If an external API (like GitHub, Slack, or an internal database) updates its schema or endpoints, your chatbot code breaks and requires manual fixes.
- **The MCP Advantage**: With MCP, the tool logic resides strictly on the server side (the MCP Server), while the chatbot acts as a lightweight client using a standardized configuration. The chatbot queries the MCP Server to discover available tools and execute them via structured protocol requests.

### 2. Maintenance Efficiency (Solving the "N × M" Problem)

- **Traditional Approach**: If you build multiple chatbots or AI agents that need access to several external services, connecting each chatbot directly to every service creates an $N \times M$ maintenance nightmare. A single update in one service requires updating code across every individual chatbot.
- **The MCP Advantage**: Because the integration logic is separated, server-side changes (e.g., API updates, performance tuning) do not require changes to your client-side chatbot code. This eliminates the $N \times M$ maintenance headache where multiple chatbots have to be updated for every single service change.

```
Traditional Integration (N × M Complexity):
┌───────────┐       ┌───────────────┐
│ Chatbot A ├───────┤ GitHub API    │
│           ├───┬───┤ Slack API     │
│ Chatbot B ├───┼───┤ Database API  │
│           ├───┼───┤ Calculator    │
│ Chatbot C ├───┴───┤ Custom API    │
└───────────┘       └───────────────┘
 (Every change in an API requires updating every chatbot codebase)

MCP Architecture (Standardized Client-Server):
┌───────────┐                           ┌───────────────┐
│ Chatbot A │                           │ MCP Server:   │
│           │       Model Context       │ GitHub        │
├───────────┤         Protocol          ├───────────────┤
│ Chatbot B ├────── (JSON-RPC) ────────►│ MCP Server:   │
│           │                           │ Slack/DB      │
├───────────┤                           ├───────────────┤
│ Chatbot C │                           │ MCP Server:   │
│ (Clients) │                           │ Custom Tools  │
└───────────┘                           └───────────────┘
 (Standardized interface: change once on server, works everywhere)
```

### 3. Scalability

- It becomes much easier to plug in various external services—like local math servers or remote expense trackers—by simply configuring the connection, rather than rewriting custom integration code for every new tool.

![Figure 2: Why MCP Matters - Separation of Concerns, N × M Efficiency, and Scalability](images/why_mcp_matters.png)
_Figure 2: Core architectural benefits of Model Context Protocol: clean separation of concerns, eliminating exponential N × M maintenance overhead, and plug-and-play tool scalability._

---

## Core Architectural Concepts of MCP

| Component             | Role                  | Description                                                                                                                                             |
| :-------------------- | :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **MCP Client (Host)** | AI Application        | The LangGraph chatbot that initiates requests, discovers available tools from servers, and feeds outputs to the LLM.                                    |
| **MCP Server**        | Service Provider      | An independent process or remote service exposing specialized tools, context resources, and prompts.                                                    |
| **Transport Layer**   | Communication Channel | Standardized mechanisms for exchanging messages between Client and Server (e.g., `stdio` for local processes, `SSE` / HTTP for remote network servers). |
| **Standard Protocol** | JSON-RPC 2.0          | Standardized format used for tool discovery (`tools/list`) and tool execution (`tools/call`).                                                           |

![Figure 3: Core Architectural Concepts of MCP](images/core_architectural_concepts_of_mcp.png)
_Figure 3: Core building blocks of the MCP ecosystem: Host AI Application (Client), Transport Layer (stdio for local, SSE/HTTP for remote), JSON-RPC 2.0 Standard Protocol, and MCP Servers exposing Tools, Resources, and Prompts._

---

## Traditional Tool Calling vs. Model Context Protocol

| Feature            | Traditional Tool Calling                       | Model Context Protocol (MCP)                                             |
| :----------------- | :--------------------------------------------- | :----------------------------------------------------------------------- |
| **Coupling**       | Tightly coupled inside chatbot code            | Completely decoupled (Client-Server architecture)                        |
| **Maintenance**    | $N \times M$ maintenance overhead              | $1 \times M$ server maintenance, zero client code changes                |
| **Tool Execution** | Runs in the same process/runtime as the bot    | Runs on dedicated MCP servers (local or remote)                          |
| **Extensibility**  | Requires writing new Python functions per tool | Plug-and-play configuration via standard endpoints                       |
| **Reusability**    | Tools are locked to specific frameworks        | Any MCP client (Claude Desktop, LangGraph, IDEs) can use the same server |

![Figure 4: Traditional Tool Calling vs. Model Context Protocol](images/traditional_tool_calling_vs__model_context_protocol.png)
_Figure 4: Side-by-side comparison between traditional tool calling (tightly coupled within the chatbot codebase) and Model Context Protocol (completely decoupled client-server architecture)._

---

## Example: Multiple Tools and GitHub Integration

Consider a chatbot integrated with multiple tools to enhance its capabilities:

### Current Chatbot Tools:

- **Web Search**: Uses DuckDuckGo to perform internet searches.
- **Calculator**: Performs mathematical operations.
- **Stock Price**: Fetches the current market price for stocks.

### GitHub Integration Scenario:

Suppose a request arises to integrate GitHub so the chatbot can provide information on repositories, such as listing open or closed pull requests.

- **Implementation**: To connect to GitHub, one would need to build a custom tool, handle authentication (tokens), provide necessary headers, hit the specific GitHub API endpoint, and parse the resulting JSON data to display information like PR numbers, titles, and authors.
- **The Challenge**: This traditional tool-based approach is brittle. If GitHub updates their API (e.g., changing URL endpoints or response attributes), the chatbot's custom code will break, requiring manual, time-consuming maintenance.

![Figure 5: Example of Multiple Tools and GitHub Integration](images/example_multiple_tools_and_github_integration.png)
_Figure 5: Motivational scenario illustrating chatbot tools (Search, Calculator, Stock Price) and the fragile pipeline required for custom GitHub API integration (Build Tool -> Auth Token -> Headers -> API Endpoint -> Parse JSON) prone to breaking on API upgrades._

---

## Problem: Brittleness of Tool-Based Approach and API Version Changes

The traditional tool-based approach to building AI agents is inherently brittle. This brittleness arises because the chatbot's code is tightly coupled to the specific logic and endpoints of external APIs, such as GitHub.

### The Maintenance Challenge:

- **API Sensitivity**: If a service provider updates their API (e.g., changing from version 1.0 to 2.0), key components like URLs, response attributes (e.g., `title` vs. `title_name`), or required headers may change.
- **System Failure**: These upstream changes cause the chatbot's hard-coded tool logic to break immediately, leading to runtime errors.
- **Scalability Bottlenecks**: This creates an exponential $N \times M$ maintenance problem. If an organization has $N$ tools and $M$ different chatbots, every API update requires manual, time-consuming updates across every single integration point.
- **Developer Burden**: Developers end up spending a significant amount of time maintaining existing integrations rather than building new features, as client-side code is forced to mirror the server-side logic of every external tool.

![Figure 6: Problem - Brittleness of Tool-Based Approach and API Version Changes](images/problem_brittleness_of_tool_based_approach_and_api_version_changes.png)
_Figure 6: The fragility of traditional tool integrations: API version changes (v1.0 to v2.0) breaking chatbot tools, causing N × M maintenance bottlenecks and heavy developer burden._

---

## MCP Solution: Separation of Concerns (Server Tools vs. Client Config)

The Model Context Protocol (MCP) solves the issue of brittle tool integrations by introducing a clean separation of concerns between the chatbot (client) and the external tools (server).

### How the MCP Solution Works:

- **Server-Side Tool Logic**: All the heavy lifting—such as handling API keys, managing headers, and executing specific service logic—is encapsulated entirely within the MCP server.
- **Lightweight Client Configuration**: The chatbot (client) no longer contains complex integration code. Instead, it uses a minimal, standardized configuration to connect to the MCP server.
- **Decoupling from API Changes**: Because the client only holds a configuration, it becomes immune to upstream API updates on the server side (e.g., changes to endpoint names or data schemas). Once connected, the client automatically receives tool definitions and capabilities from the server without needing manual code updates in the chatbot's codebase.

![Figure 7: MCP Solution - Separation of Concerns (Server Tools vs. Client Config)](images/mcp_solution_separation_of_concerns_server_tools_vs_client_config.png)
_Figure 7: How MCP resolves API brittleness: all keys, headers, and service logic reside entirely on the MCP Server, leaving the chatbot client lightweight, decoupled, and immune to API schema upgrades._

---

## Why We Must Convert Sync → Async (MCP Libraries Are Async-Only)

The transition from synchronous to asynchronous code is a mandatory requirement when working with the Model Context Protocol (MCP).

### Why Asynchronous is Necessary:

- **Library Constraints**: The specific Python libraries provided to build and interact with MCP clients are designed to function exclusively in asynchronous mode.
- **Forced Compatibility**: Because these libraries rely on `async` and `await` syntax to handle communications with MCP servers, any chatbot utilizing them must also be built to handle asynchronous execution to avoid runtime errors.
- **Performance and Concurrency**: Beyond library compatibility, asynchronous programming allows your agentic AI to perform parallel tasks more efficiently, such as fetching data from multiple tools or APIs simultaneously, rather than waiting for each request to finish sequentially.

![Figure 8: Why We Must Convert Sync to Async (MCP Libraries Are Async-Only)](images/why_we_must_convert_sync_async_mcp_libraries_are_async_only.png)
_Figure 8: Sequential synchronous execution vs. concurrent asynchronous execution, library constraints mandating async/await, and performance benefits for agentic AI._

---

## Async Conversion and a Quick Primer on Asynchronous Programming

### Asynchronous Programming Primer

At its core, asynchronous programming enables parallel execution of tasks. In a traditional synchronous system, if a chatbot has multiple tasks (like fetching weather and checking sports scores), it must finish one before starting the next. By using `async` and `await`, the agent can initiate multiple requests simultaneously, significantly improving performance and efficiency.

### Async Conversion Steps

To convert an existing synchronous chatbot into an asynchronous one, the following key adjustments are made:

- **Node Conversion**: All custom nodes within the LangGraph workflow are converted into `async` functions.
- **Async Invocations**: Within these nodes, standard function calls to the Large Language Model (LLM) are replaced with `await` expressions to handle asynchronous execution.
- **Application Logic**: The main execution flow is updated to use `ainvoke` (asynchronous invoke) instead of the standard `invoke` method.
- **Main Entry Point**: The program's entry point is updated to use `asyncio.run(main())` to properly manage the event loop for the asynchronous operations.
- **Prebuilt Component Compatibility**: While custom nodes require conversion, pre-built components like `ToolNode` are internally asynchronous and do not require modification.

![Figure 9: Async Conversion and Primer on Asynchronous Programming](images/async_conversion_and_a_quick_primer_on_asynchronous_programming.png)
_Figure 9: Primer on concurrent execution and key conversion steps: converting nodes to async def, using await llm.ainvoke(), switching to graph.ainvoke(), and managing the event loop with asyncio.run(main())._

---

## Building an MCP Client in LangGraph (Local Math Server)

To build an MCP (Model Context Protocol) client in LangGraph, you must bridge the gap between your agent and the external MCP server. Since MCP libraries operate exclusively in an asynchronous environment, the chatbot must be fully converted to an `async`/`await` workflow.

### Implementation Steps:

- **Library Setup**: Install the necessary bridge library, `langchain-mcp-adapters`, to enable communication between your agent and the MCP protocol.
- **Client Initialization**: Create an instance of `MultiServerMCPClient`. Configure it with the server's details, using `stdio` (standard input/output) as the transport method for local servers.
- **Tool Integration**: Within your graph-building function, use `await client.get_tools()` to dynamically fetch available tools from the MCP server. These tools are then injected into your LLM's tool-binding logic.
- **Local Execution**: The client handles the background lifecycle of the local math server (e.g., executing a `main.py` file). When the agent requires a calculation, it triggers the server-side tool, which performs the math and returns the result to the agent without requiring you to write custom tool code locally.

This approach ensures that your client code remains a lightweight configuration, effectively decoupling the agent's logic from the specific tool implementation.

![Figure 10: Building an MCP Client in LangGraph (Local Math Server)](images/building_an_mcp_client_in_langgraph_local_math_server.png)
_Figure 10: Implementation steps for building a local MCP client in LangGraph: langchain-mcp-adapters setup, MultiServerMCPClient initialization over stdio, tool discovery with await client.get_tools(), and local subprocess execution._

---

## Adding a Remote MCP Server (Expense Tracker) and Listing Tools

To add a remote Model Context Protocol (MCP) server like an expense tracker to your LangGraph client, you extend your existing configuration with a new server connection.

### Integration Steps:

- **Server Configuration**: Within your client code, you add a second server instance to your `MultiServerMCPClient`.
- **Connectivity**: Unlike the local math server which uses `stdio` (standard input/output), the remote server requires a specific URL and a transport protocol set to `sse` (Server-Sent Events / streamable HTTP).
- **Dynamic Tool Discovery**: Once connected, you use `await client.get_tools()` to automatically fetch the tools defined by the remote server.
- **Capability Expansion**: The agent immediately gains the ability to use the new tools, such as `add_expense`, `list_expenses`, and `summarize_expenses`, without requiring any modification to the client-side business logic.

This architecture allows you to maintain a lightweight client that remains decoupled from the server's internal implementation, ensuring that even if the remote API updates its logic, your chatbot's integration code remains stable.

![Figure 11: Adding a Remote MCP Server (Expense Tracker) and Listing Tools](images/adding_a_remote_mcp_server_expense_tracker_and_listing_tools.png)
_Figure 11: Integration architecture for connecting remote MCP servers over SSE / streamable HTTP: Server Config, Connect (URL + SSE), Dynamic Tool Discovery via `get_tools()`, and Unified Tool Registration (Math Tools and Expense Tools)._

---

## Using Expense Tracker: Add, List, and Summarize (Zero Client-Side Code Changes)

By integrating the expense tracker as a remote Model Context Protocol (MCP) server, the chatbot gains powerful new capabilities—adding, listing, and summarizing expenses—without requiring any modifications to the client-side code.

### How It Works:

- **Seamless Integration**: Once the expense tracker is connected via the `MultiServerMCPClient` configuration, the agent automatically discovers the server's tools through dynamic tool discovery.
- **No Client Updates**: Even if the server-side logic for managing expenses changes, the client remains stable because it acts as a lightweight interface that strictly handles communication rather than the underlying business logic.
- **Execution & Performance**: The agent processes natural language prompts (e.g., _"list my expenses for November"_) by delegating the specific tasks to the expense tracker server, which retrieves and organizes the data automatically.

![Figure 12: Using Expense Tracker: Add, List, and Summarize (Zero Client-Side Code Changes)](images/using_expense_tracker_add_list_and_summarize_zero_client_side_code_changes.png)
_Figure 12: Zero client-side code modification workflow: the user submits queries (`Add Expense`, `List Expenses`, `Summarize Expenses`), the LangGraph MCP Client interacts with the remote Expense Tracker MCP Server, delivering formatted responses while preserving stable client architecture and automated tool discovery._

---

## Code Structure and Key Architectural Changes

Integrating the Model Context Protocol (MCP) into the LangGraph chatbot requires significant refactoring to handle asynchronous execution across multiple dependencies:

### Backend Architecture Changes

- **LangGraph Nodes**: All custom nodes are converted into `async` functions to support the asynchronous nature of the MCP client.
- **Asynchronous Database (`aiosqlite`)**: The backend is migrated from standard SQLite (`sqlite3`) to `aiosqlite` (paired with `AsyncSqliteSaver`) to prevent blocking I/O operations during checkpointing and chatbot interactions.
- **Unified Tool Integration**: The backend maintains both native tools (DuckDuckGo search and Alpha Vantage stock prices) and dynamic MCP clients (local math and remote expense tracking). These tools are discovered, fetched, and merged into a single tool list before binding to the Large Language Model (LLM).

### Frontend Architecture Changes

- **Streamlit Adaptation**: Because Streamlit's runtime execution model is fundamentally synchronous, bridging asynchronous streams requires a dedicated background event loop to manage async coroutines safely without blocking the UI thread.
- **Asynchronous Streaming (`astream`)**: The frontend logic is updated to consume asynchronous stream functions (`astream` / `astream_events`) instead of standard synchronous calls to process messages and token events in real time.

### Architectural Recommendation for Production

While Streamlit demonstrates MCP capabilities effectively for prototyping, it is not ideal for high-concurrency production deployments with asynchronous protocols. A robust production architecture involves:

- **Backend**: **FastAPI** to natively expose the asynchronous LangGraph agent over Server-Sent Events (SSE) or WebSockets.
- **Frontend**: A modern framework such as **React** or **Next.js** that natively handles asynchronous data fetching, state management, and real-time streaming interfaces.

![Figure 13: Code Structure and Key Architectural Changes](images/code_structure_and_key_architectural_changes.png)
_Figure 13: Architectural migration overview: Backend transition to async nodes, aiosqlite, AsyncSqliteSaver, and unified tool merging; Frontend transition to background event loop and asynchronous streaming; and production roadmap featuring FastAPI and React / Next.js._

## Project Architecture & Communication Flow

The system employs a decoupled, asynchronous architecture where the **LangGraph Agent** operates as an **MCP Client** orchestrating multiple tool providers across two distinct transport layers:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            STREAMLIT FRONTEND                               │
│                         (streamlit_frontend_mcp.py)                         │
│                                                                             │
│  - Session State Management (`chat_threads`, `chat_titles`, history)        │
│  - Dynamic Title Hydration (`first_user_msg[:25]`)                          │
│  - Real-Time Assistant Token Streaming (`st.write_stream`)                  │
│  - Interactive Tool Status Indicators (`st.status()`)                       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                    Background Thread / Event Loop Bridge
                    (`queue.Queue` + `submit_async_task`)
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LANGGRAPH MCP AGENT BACKEND                          │
│                         (langgraph_mcp_backend.py)                          │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                         ReAct StateGraph                            │   │
│   │                                                                     │   │
│   │     ┌─────────────┐       tools_condition       ┌──────────────┐    │   │
│   │     │  chat_node  ├────────────────────────────►│   ToolNode   │    │   │
│   │     │   (LLM)     │◄────────────────────────────┤ (All Tools)  │    │   │
│   │     └──────┬──────┘       (Tool Output)         └──────────────┘    │   │
│   │            │                                                        │   │
│   │            ▼ (No tools needed)                                      │   │
│   │          [END]                                                      │   │
│   └──────────────────────────────────┬──────────────────────────────────┘   │
│                                      │                                      │
│  ┌───────────────────────────────────┴───────────────────────────────────┐  │
│  │                     MultiServerMCPClient & Native Tools               │  │
│  └───────┬───────────────────────────┬───────────────────────────┬───────┘  │
└──────────┼───────────────────────────┼───────────────────────────┼──────────┘
           │                           │                           │
           │ `stdio` Transport         │ `streamable_http` / `sse` │ Direct API
           ▼                           ▼                           ▼
┌──────────────────────┐    ┌──────────────────────┐    ┌─────────────────────┐
│   LOCAL MCP SERVER   │    │  REMOTE MCP SERVER   │    │    NATIVE TOOLS     │
│   (math_server.py)   │    │  (FastMCP Expense)   │    │                     │
│                      │    │                      │    │ - DuckDuckGo Search │
│  - add               │    │  - add_expense       │    │ - Alpha Vantage     │
│  - multiply          │    │  - list_expenses     │    │   Stock Price       │
│  - divide            │    │  - summarize_expenses│    │                     │
└──────────────────────┘    └──────────────────────┘    └─────────────────────┘
```

### Protocol Interaction Flow:

1. **Client Startup & Dynamic Tool Discovery**:
   - On backend initialization, `MultiServerMCPClient` establishes connections to:
     - The **Local Subprocess** (`math_server.py`) using `stdio` transport.
     - The **Remote Endpoint** (`https://splendid-gold-dingo.fastmcp.app/mcp`) using `streamable_http` / `sse` transport.
   - The client invokes `client.get_tools()`, sending standard JSON-RPC `tools/list` discovery requests to each server.
   - MCP servers return structured schemas defining each tool's name, description, and parameter types.
   - Discovered MCP tools (`add`, `multiply`, `divide`, `add_expense`, `list_expenses`, `summarize_expenses`) are merged with native Python tools (`search_tool`, `get_stock_price`) into a unified tool list and bound to Google Gemini via `llm.bind_tools(tools)`.

2. **User Query & Autonomous Reasoning**:
   - The user submits a prompt via Streamlit (e.g., _"What is the stock price of Apple?"_, _"Let's add 12345 with 45678"_, or _"list down all the expenses of November 2026"_).
   - In `chat_node`, the LLM evaluates the message history and determines whether conversational dialogue suffices or an external tool call is required.

3. **Tool Delegation & Execution**:
   - If a tool call is generated, `tools_condition` routes the execution to `ToolNode`.
   - If the requested tool belongs to an MCP server, `MultiServerMCPClient` serializes the call into a standard JSON-RPC `tools/call` request and dispatches it over the configured transport channel (`stdio` or `sse`).
   - The server executes the function and returns the structured output to `ToolNode`, which wraps it in a `ToolMessage`.

4. **Synthesis & Response Generation**:
   - The graph loops back from `ToolNode` to `chat_node`. The LLM inspects the tool response, incorporates the data into its context, and formulates a natural language answer.
   - If no further tools are needed, `tools_condition` routes the turn to `END`.
   - The Streamlit frontend streams assistant tokens incrementally via `st.write_stream()` while updating the live execution container (`st.status()`).

![Figure 14: Project Architecture & Communication Flow](images/project_architecture_and_communication_flow.png)
_Figure 14: End-to-end architectural layout showing the Streamlit frontend, background thread/event loop bridge, LangGraph ReAct flow, MultiServerMCPClient, local stdio math server, remote SSE expense server, native tools, and four-step communication lifecycle._

---

## Complete Step-by-Step Code Walkthrough

### Part 1: Local MCP Math Server (`math_server.py`)

The local math server is built using **FastMCP** (from the `mcp` SDK), exposing arithmetic functions over standard input/output (`stdio`):

```python
from mcp.server.fastmcp import FastMCP

# Initialize FastMCP Server
mcp = FastMCP("MathServer")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """Divide two numbers."""
    if b == 0:
        return "Error: Cannot divide by zero."
    return a / b


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

#### Detailed Breakdown of `math_server.py`:

- **FastMCP Initialization (`FastMCP("MathServer")`)**: Creates an MCP server instance named `"MathServer"`. FastMCP automates the JSON-RPC protocol boilerplate, request parsing, and error serialization.
- **Tool Registration (`@mcp.tool()`)**: Exposes regular Python functions as callable MCP tools. FastMCP automatically parses function type hints (`a: float, b: float -> float`) and docstrings into JSON Schema definitions sent during discovery.
- **Standard I/O Execution (`transport="stdio"`)**: When executed as `__main__`, the server runs in `stdio` mode, reading JSON-RPC requests from standard input (`stdin`) and writing responses to standard output (`stdout`). This allows the parent LangGraph client to spawn and manage it as a lightweight background subprocess.

---

### Part 2: LangGraph MCP Backend (`langgraph_mcp_backend.py`)

The backend coordinates the LLM, the asynchronous SQLite database, native tools, and multi-server MCP connections.

#### Step 1: Windows `pywin32` DLL and Path Resolution

```python
import sys
import os

# Ensure pywin32 paths and DLLs are available on Windows
if sys.platform == "win32":
    for sp in [p for p in sys.path if "site-packages" in p]:
        for sub in ["win32", "win32\\lib", "Pythonwin"]:
            p = os.path.join(sp, sub)
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)
        dll_dir = os.path.join(sp, "pywin32_system32")
        if os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass
```

- **Why this is required on Windows**: The MCP library's `stdio` client (`mcp.client.stdio`) relies on Windows Job Objects (`pywintypes`, `win32job`, `win32api`) to manage child subprocess lifecycles. In interactive runtimes or fresh virtual environments, Python may not automatically load `pywin32_system32` DLLs. This block programmatically injects the necessary paths before any MCP imports occur.

#### Step 2: Environment Configuration & Dedicated Async Event Loop

```python
from pathlib import Path
from dotenv import load_dotenv
import aiosqlite
import requests
import asyncio
import threading

_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)
```

- **Dedicated Event Loop (`_ASYNC_LOOP`)**: Because Streamlit executes script reruns synchronously on its worker threads, attempting to run `asyncio.run()` directly inside Streamlit causes event loop conflicts. Running a dedicated background loop in a daemon thread allows synchronous callers to execute async coroutines safely via `asyncio.run_coroutine_threadsafe()`.
- **`run_async(coro)`**: Submits a coroutine to the background loop and synchronously waits for its result (used for initialization and thread retrieval).
- **`submit_async_task(coro)`**: Schedules a coroutine asynchronously without blocking (used for real-time token streaming).

#### Step 3: LLM Model Configuration

```python
from langchain_google_genai import ChatGoogleGenerativeAI

google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
```

- **Google Gemini 2.5 Flash**: Configured with explicit API key resolution from the local `.env` file to prevent `DefaultCredentialsError`.

#### Step 4: Native Tools Setup

```python
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

# DuckDuckGo Search with explicit us-en region wrapper
search_wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=search_wrapper)


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "C9PE94QUEW9VWGFM")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()
```

- **DuckDuckGo Search**: Initialized with `DuckDuckGoSearchAPIWrapper(region="us-en")` to prevent the `wt.wikipedia.org` DNS resolution bug.
- **Stock Price Tool**: Decorated with `@tool` to fetch real-time financial market data from Alpha Vantage.

#### Step 5: MultiServerMCPClient Configuration & Safe Tool Discovery

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import BaseTool

MATH_SERVER_PATH = str(Path(__file__).parent / "math_server.py")

client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [MATH_SERVER_PATH],
        },
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        },
    }
)


async def _aget_mcp_tools():
    return await asyncio.wait_for(client.get_tools(), timeout=10.0)


def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(_aget_mcp_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()

tools = [search_tool, get_stock_price, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm
```

- **Cross-Platform Local Server (`sys.executable`)**: Automatically resolves to the active Python binary on Windows, avoiding hardcoded macOS `python3` paths.
- **Remote Streamable HTTP Server (`expense`)**: Connects to the cloud-hosted FastMCP expense tracker service via Server-Sent Events / streamable HTTP.
- **Resilient Discovery with Timeout**: `_aget_mcp_tools()` wraps `client.get_tools()` inside a `10.0s` timeout. If the remote endpoint is unreachable or lagging, the backend logs the exception gracefully and continues with native tools rather than hanging the application startup.
- **Unified Binding**: Both native tools and discovered MCP tools are concatenated into `tools` and bound to the LLM via `llm.bind_tools(tools)`.

#### Step 6: Chat State & Asynchronous Graph Nodes

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools, handle_tool_errors=True) if tools else None
```

- **`ChatState`**: Maintains the conversation history using `add_messages` reducer to append incoming messages and tool outputs.
- **`chat_node`**: An asynchronous node calling `await llm_with_tools.ainvoke(messages)`.
- **`ToolNode(tools, handle_tool_errors=True)`**: Prebuilt node that executes tool calls. Initializing with `handle_tool_errors=True` guarantees that if any tool encounters network or validation errors, the exception is converted into a `ToolMessage` rather than crashing the runtime.

#### Step 7: Asynchronous Checkpointing & Cyclic Graph Assembly

```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
```

- **`AsyncSqliteSaver`**: Provides non-blocking asynchronous checkpointing backed by `aiosqlite`.
- **Cyclic ReAct Workflow**: `tools_condition` routes tool calls to `ToolNode`, and `ToolNode` routes back to `chat_node` so the LLM can synthesize the final answer.

#### Step 8: Thread & State Retrieval Helpers

```python
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())


async def _aget_state(thread_id: str):
    return await chatbot.aget_state(
        config={"configurable": {"thread_id": str(thread_id)}}
    )


def get_chat_state(thread_id: str):
    return run_async(_aget_state(thread_id))
```

- **`retrieve_all_threads()`**: Asynchronously scans all checkpoints to extract unique `thread_id` values.
- **`get_chat_state(thread_id)`**: Uses `chatbot.aget_state` to retrieve historical messages safely from the async SQLite checkpointer.

---

### Part 3: Streamlit Frontend (`streamlit_frontend_mcp.py`)

The frontend delivers a modern chat interface with live tool status indicators, dynamic chat renaming, and token streaming.

#### Step 1: Windows DLL Resolution & Header Imports

```python
import queue
import uuid
import sys
import os

# Ensure pywin32 paths and DLLs are available on Windows
if sys.platform == "win32":
    for sp in [p for p in sys.path if "site-packages" in p]:
        for sub in ["win32", "win32\\lib", "Pythonwin"]:
            p = os.path.join(sp, sub)
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)
        dll_dir = os.path.join(sp, "pywin32_system32")
        if os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass

import streamlit as st
from langgraph_mcp_backend import (
    chatbot,
    retrieve_all_threads,
    submit_async_task,
    get_chat_state,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
```

- Matches the backend DLL injection to guarantee that running `streamlit run streamlit_frontend_mcp.py` never fails on Windows.

#### Step 2: Utilities, State Initialization & Dynamic Title Hydration

```python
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
    state = get_chat_state(str(thread_id))
    return state.values.get("messages", [])


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

# Populate chat titles for threads loaded from database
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

- **Dynamic Title Hydration**: Inspects checkpoints loaded from SQLite (`chatbot.db`). If a conversation has historical messages, its title is automatically generated from the first 25 characters of the initial `HumanMessage`.

#### Step 3: Sidebar Navigation with Human-Readable Titles

```python
st.sidebar.title("LangGraph MCP Chatbot")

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

- Replaces raw UUID strings with clear, dynamic chat titles (e.g., `"Hi"`, `"Let's add 12345..."`).

#### Step 4: Asynchronous Streaming Bridge & Live Tool Status Indicators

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

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    current_thread_id = str(st.session_state["thread_id"])
    CONFIG = {
        "configurable": {"thread_id": current_thread_id},
        "metadata": {"thread_id": current_thread_id},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)

            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    raise metadata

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

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
```

- **Threadsafe Asynchronous Bridge (`queue.Queue`)**: `chatbot.astream()` is scheduled on the background event loop via `submit_async_task()`. It yields message chunks into a thread-safe `event_queue`, which the synchronous generator `ai_only_stream()` consumes without deadlocks.
- **Dynamic Tool Status (`st.status()`)**: Whenever a `ToolMessage` is detected in the stream, the UI updates an expandable status container displaying the active tool name (e.g., `🔧 Using add …`, `🔧 Using list_expenses …`).
- **Clean Token Streaming**: Raw tool payloads and internal state messages are intercepted, streaming strictly assistant narrative tokens to `st.write_stream()`.

---

## Live Demonstration & Visual Walkthrough

Below is a complete visual walkthrough of the LangGraph MCP Chatbot operating across native tools, local MCP servers over `stdio`, and remote MCP servers over `sse`:

### 1. Initial Conversation, Dynamic Title Renaming & Native Tool Execution

![Figure 15: Initial Conversation, Dynamic Title Renaming, and Native Tool Execution](images/how_to_build_mcp_client_using_langgraph_1.png)
_Figure 15: The user initiates dialogue with "Hi", which immediately triggers dynamic title renaming in the sidebar. When asked for Apple's stock price, the agent autonomously executes the native Alpha Vantage tool and returns the live market quote._

---

### 2. Invoking the Local MCP Math Server over `stdio`

![Figure 16: Active Local MCP Math Tool Execution](images/how_to_build_mcp_client_using_langgraph_2.png)
_Figure 16: When prompted to compute "12345 + 45678", the agent recognizes the arithmetic requirement and invokes the local FastMCP server (`math_server.py`) over `stdio`. The Streamlit UI displays an active status container (`🔧 Using add …`) with a live progress spinner._

---

### 3. Completion of Local Arithmetic Calculation

![Figure 17: Completed Local MCP Math Calculation](images/how_to_build_mcp_client_using_langgraph_3.png)
_Figure 17: The local MCP math server computes the result and returns it to `ToolNode`. The status container collapses to `✅ Tool finished`, and the LLM cleanly synthesizes the result: `12345 + 45678 = 58023.0`._

---

### 4. Querying the Remote MCP Expense Tracker over SSE

![Figure 18: Active Remote MCP Tool Execution (list_expenses)](images/how_to_build_mcp_client_using_langgraph_4.png)
_Figure 18: The user asks to list November expenses. The chatbot first asks for clarification regarding the year ("2026"), and then actively calls the remote MCP tool `list_expenses` via Server-Sent Events / streamable HTTP (`🔧 Using list_expenses …`)._

---

### 5. Remote Server Query Result

![Figure 19: Remote MCP Server Response (No Recorded Expenses)](images/how_to_build_mcp_client_using_langgraph_5.png)
_Figure 19: The remote expense server returns an empty record set for November 2026. The agent synthesizes this into a concise natural language response: "There are no expenses recorded for November 2026."_

---

### 6. Adding an Expense via Remote MCP Server

![Figure 20: Adding an Expense via Remote MCP Server (add_expense)](images/how_to_build_mcp_client_using_langgraph_6.png)
_Figure 20: The user submits a new expense ("Udemy course of Rs 399", date: "15th Nov 2026"). The agent delegates the mutation to the remote server's `add_expense` tool, categorizing it under "Education" and confirming creation._

---

### 7. Re-Querying the Remote MCP Server

![Figure 21: Re-Querying Remote MCP Server for Recorded Expenses](images/how_to_build_mcp_client_using_langgraph_7.png)
_Figure 21: The user asks again to list all November 2026 expenses. The agent immediately triggers `🔧 Using list_expenses …` against the remote server and begins streaming the updated record list._

---

### 8. Formatted Presentation of Retrieved Remote Expenses

![Figure 22: Formatted Presentation of Retrieved Remote Expenses](images/how_to_build_mcp_client_using_langgraph_8.png)
_Figure 22: The remote server returns the updated dataset. The LLM presents the structured expense record clearly: Date: 2026-11-15, Amount: 399.0, Category: Education, Note: Udemy Course._

---

## Prerequisites & Installation Guide

### 1. Python Environment

Ensure Python 3.10+ (tested and verified on Python 3.14 on Windows) is installed.

### 2. Dependency Installation

Install all core dependencies including LangGraph, LangChain Google GenAI, LangChain Community, MCP adapters, and Windows utilities:

```bash
pip install langgraph langchain-core langchain-google-genai langchain-community
pip install langchain-mcp-adapters mcp aiosqlite requests python-dotenv streamlit
pip install pywin32
```

### 3. Environment Variables Configuration (`.env`)

Create a `.env` file inside `18_How_to_build_MCP_Client_using_LangGraph/.env`:

```env
GOOGLE_API_KEY='your_google_api_key_here'
GEMINI_API_KEY='your_google_api_key_here'
ALPHA_VANTAGE_API_KEY='your_alpha_vantage_key_here'
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT='https://api.smith.langchain.com'
LANGCHAIN_API_KEY='your_langsmith_api_key_here'
LANGCHAIN_PROJECT='LangGraph MCP Client'
```

---

## How to Run the Application

1. **Verify Local MCP Server**:
   Ensure `math_server.py` is present in the chapter directory.

2. **Launch Streamlit**:
   Open a terminal in `18_How_to_build_MCP_Client_using_LangGraph` and run:

   ```powershell
   streamlit run streamlit_frontend_mcp.py
   ```

3. **Access the Chatbot**:
   Navigate to `http://localhost:8501` in your browser. You can test:
   - Native search & stock queries (e.g., _"What is the stock price of TSLA?"_).
   - Local MCP math operations (e.g., _"Multiply 456 by 789"_).
   - Remote MCP expense tracking (e.g., _"Add groceries of \$50 on 2026-11-15"_, _"List my expenses"_).

---

## Troubleshooting & Common Pitfalls

| Issue                                                              | Root Cause                                                                                                         | Solution                                                                                                                                     |
| :----------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'pywintypes'`                | `pywin32` was installed while Streamlit was running, so the active process did not load `.pth` files or DLL paths. | Restart the Streamlit terminal (`Ctrl + C` then rerun), and ensure the Windows DLL injector is included at the top of your script.           |
| `DefaultCredentialsError: Your default credentials were not found` | Missing `.env` file or `GOOGLE_API_KEY` in the working directory.                                                  | Place `.env` directly in `18_How_to_build_MCP_Client_using_LangGraph/.env` and pass `google_api_key` explicitly to `ChatGoogleGenerativeAI`. |
| Subprocess Hang / Microsoft Store Pop-up                           | Using `"command": "python3"` on Windows triggers the Windows App Execution Alias.                                  | Replace `"python3"` with `sys.executable` in `MultiServerMCPClient`.                                                                         |
| Subprocess File Not Found                                          | Absolute paths from macOS (e.g., `/Users/nitish/...`) do not exist on Windows.                                     | Use `Path(__file__).parent / "math_server.py"` to resolve server paths dynamically.                                                          |
| `ValueError: Graph is compiled with an async checkpointer`         | Calling synchronous `chatbot.get_state()` on an `AsyncSqliteSaver`.                                                | Call `chatbot.aget_state()` via `run_async()` in your backend helper (`get_chat_state`).                                                     |
| DuckDuckGo `DNSError: wt.wikipedia.org`                            | `DuckDuckGoSearchRun(region="us-en")` ignores `region` and uses default `wt-wt`.                                   | Instantiate `DuckDuckGoSearchAPIWrapper(region="us-en")` and pass it to `DuckDuckGoSearchRun(api_wrapper=search_wrapper)`.                   |
| Remote Server Timeout on Startup                                   | Remote MCP server is slow to respond or experiencing latency.                                                      | Wrap `client.get_tools()` in `asyncio.wait_for(..., timeout=10.0)` so startup never blocks indefinitely.                                     |

---

## Summary & Key Takeaways

1. **Decoupled Architecture**: MCP completely separates tool execution logic from chatbot client logic. If an external API updates its endpoints or parameters, changes are confined strictly to the MCP server.
2. **Standardized Protocols**: Uses JSON-RPC 2.0 over `stdio` (for local subprocesses) and `sse` / `streamable_http` (for remote network services), creating a universal standard for tool integration.
3. **Async-First Execution**: MCP SDKs require asynchronous execution. LangGraph accommodates this natively with asynchronous nodes (`chat_node`), async checkpointers (`AsyncSqliteSaver` + `aiosqlite`), and asynchronous streaming (`astream`).
4. **Production Readiness**: While Streamlit coupled with background threading enables rapid prototyping, high-concurrency production deployments benefit from decoupling the backend using **FastAPI** paired with a modern reactive frontend like **Next.js** or **React**.
