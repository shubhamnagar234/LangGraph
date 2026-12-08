# 🕸️🦜 LangGraph & Agentic AI: From First Principles to Stateful Multi-Agent Systems & Advanced RAG

An end-to-end, production-oriented masterclass repository covering **Agentic AI Engineering** with **LangGraph**, **LangChain**, **LangSmith**, **Model Context Protocol (MCP)**, **Human-in-the-Loop (HITL)** workflows, **Short-Term & Long-Term Memory**, **Autonomous Planning Agents**, **Corrective RAG (CRAG)**, and **Self-Reflective RAG (Self-RAG)** across **Google Gemini**, **OpenAI**, and **local HuggingFace embeddings**.

Progressing from core Agentic AI theory and graph execution primitives (`StateGraph`, nodes, edges, reducers, and persistence) to full-stack Streamlit applications backed by SQLite, PostgreSQL + Docker, Tavily web research, and self-correcting RAG architectures.

---

## 📌 Table of Contents

- [Architectural Overview](#-architectural-overview)
- [Repository Structure](#-repository-structure)
- [28-Module Comprehensive Deep Dive](#-28-module-comprehensive-deep-dive)
  - [00. Agentic AI using LangGraph (Roadmap)](#00-agentic-ai-using-langgraph)
  - [01. Generative AI vs. Agentic AI](#01-generative-ai-vs-agentic-ai)
  - [02. What Is Agentic AI?](#02-what-is-agentic-ai)
  - [03. LangChain vs. LangGraph](#03-langchain-vs-langgraph)
  - [04. LangGraph Core Concepts](#04-langgraph-core-concepts)
  - [05. Sequential Workflows in LangGraph](#05-sequential-workflows-in-langgraph)
  - [06. Parallel Workflows in LangGraph](#06-parallel-workflows-in-langgraph)
  - [07. Conditional Workflows in LangGraph](#07-conditional-workflows-in-langgraph)
  - [08. Iterative Workflows in LangGraph](#08-iterative-workflows-in-langgraph)
  - [09. Building a Chatbot with Memory](#09-building-a-chatbot-with-memory)
  - [10. Persistence & Fault Tolerance](#10-persistence--fault-tolerance)
  - [11. Chatbot UI with LangGraph & Streamlit](#11-chatbot-ui-with-langgraph--streamlit)
  - [12. Streaming in LangGraph](#12-streaming-in-langgraph)
  - [13. Multi-Thread Resume Chat (ChatGPT Style)](#13-multi-thread-resume-chat-chatgpt-style)
  - [14. SQLite Database Integration](#14-sqlite-database-integration)
  - [15. LangSmith Crash Course](#15-langsmith-crash-course)
  - [16. Observability in LangGraph](#16-observability-in-langgraph)
  - [17. Tools in LangGraph](#17-tools-in-langgraph)
  - [18. Building an MCP Client with LangGraph](#18-building-an-mcp-client-with-langgraph)
  - [19. RAG using LangGraph](#19-rag-using-langgraph)
  - [20. Human-in-the-Loop (HITL) Workflows](#20-human-in-the-loop-hitl-workflows)
  - [21. Modular Subgraphs in LangGraph](#21-modular-subgraphs-in-langgraph)
  - [22. How LLMs Remember Across Sessions](#22-how-llms-remember-across-sessions)
  - [23. Short-Term Memory & Context Management](#23-short-term-memory--context-management)
  - [24. Long-Term Memory with PostgresStore](#24-long-term-memory-with-postgresstore)
  - [25. AI Blog Writing Agent (Capstone Project)](#25-ai-blog-writing-agent-capstone-project)
  - [26. Corrective RAG (CRAG)](#26-corrective-rag-crag)
  - [27. Self-Reflective RAG (Self-RAG)](#27-self-reflective-rag-self-rag)
- [Featured Showcase Projects](#-featured-showcase-projects)
- [Technology & Integration Matrix](#-technology--integration-matrix)
- [Getting Started Locally](#-getting-started-locally)
- [Environment Configuration (.env)](#-environment-configuration-env)
- [Production Best Practices for LangGraph](#-production-best-practices-for-langgraph)
- [Contributing & License](#-contributing--license)

---

## 🏛 Architectural Overview

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                      User & Client Application Layer                      │
│       (Streamlit Multi-Tab UI / Jupyter Notebooks / Python Scripts)       │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                     LangGraph Orchestration Runtime                       │
│   - StateGraph & TypedDict Reducers (add_messages, operator.add)          │
│   - Sequential, Parallel (Send API), Conditional & Iterative Loops        │
│   - Modular Subgraphs (Isolated & Shared State) & HITL interrupt()        │
└───────────┬─────────────────────────┬─────────────────────────┬───────────┘
            │                         │                         │
            ▼                         ▼                         ▼
┌───────────────────────┐ ┌───────────────────────┐ ┌───────────────────────┐
│  Persistence & Memory │ │  Tools, Web & MCP     │ │ Advanced RAG Engines  │
│  - InMemorySaver      │ │  - ToolNode & @tool   │ │ - FAISS & PDF Loaders │
│  - SqliteSaver        │ │  - Tavily Web Search  │ │ - Corrective RAG      │
│  - PostgresSaver      │ │  - MCP Client/Server  │ │ - Self-RAG Loops      │
│  - PostgresStore (LTM)│ │  - DuckDuckGo / Math  │ │ - Relevance & Support │
└───────────┬───────────┘ └───────────┬───────────┘ └───────────┬───────────┘
            │                         │                         │
            └─────────────────────────┼─────────────────────────┘
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│               Model Provider, Embeddings & Observability                  │
│   - LLMs: Google Gemini (gemini-2.5-flash) / OpenAI (gpt-4o / gpt-4.1)    │
│   - Embeddings: HuggingFace (MiniLM), Google Gemini, OpenAI Embeddings    │
│   - Tracing & Evaluation: LangSmith Observability & Rate Limiters         │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Structure

```text
LangGraph/
├── 00_Agentic_AI_using_LangGraph/                           # Series overview & curriculum roadmap
├── 01_Generative_AI_vs_Agentic_AI/                          # Generative vs. Agentic AI paradigms
├── 02_What_is_Agentic_AI/                                   # Agency levels, autonomy & components
├── 03_LangChain_vs_LangGraph/                               # When to use LCEL vs. cyclic StateGraphs
├── 04_LangGraph_Core_Concepts/                              # State, Nodes, Edges, Reducers & Execution
├── 05_Sequential_Workflows_in_LangGraph/                    # Linear multi-step & prompt-chaining flows
├── 06_Parallel_Workflows_in_LangGraph/                      # Concurrent fan-out/fan-in workflows
├── 07_Conditional_Workflows_in_LangGraph/                   # Dynamic routing with conditional edges
├── 08_Iterative_Workflows_in_LangGraph/                     # Cyclic evaluation & refinement loops
├── 09_How_to_build_a_Chatbot_using_LangGraph/               # Basic conversational chatbot with memory
├── 10_Persistence_in_LangGraph/                             # Checkpointing, time-travel & fault tolerance
├── 11_Building_a_Chatbot_with_UI_in_LangGraph_and_Streamlit/# Stateful chatbot with Streamlit frontend
├── 12_Streaming_in_LangGraph/                               # Token-by-token UI streaming
├── 13_How_to_build_a_Resume_Chat_feature_like_ChatGPT/      # Multi-thread chat history & switching
├── 14_LangGraph_with_SQLite_Chatbot_with_Database_Integration/ # Durable SQLite checkpointer backend
├── 15_LangSmith_Crash_Course/                               # Tracing chains, RAG v1–v4 & LangGraph runs
├── 16_Observability_in_LangGraph/                           # End-to-end LangSmith observability in UI
├── 17_Tools_in_LangGraph/                                   # Built-in tools, custom tools & ToolNode
├── 18_How_to_build_MCP_Client_using_LangGraph/              # MCP client connecting to math_server.py
├── 19_RAG_using_LangGraph/                                  # Document Q&A RAG workflow & Streamlit UI
├── 20_Human_in_the_loop_HITL_using_LangGraph/               # interrupt() / Command approval workflows
├── 21_How_to_build_Subgraphs_in_LangGraph/                  # Isolated & shared-state modular subgraphs
├── 22_LLMs_Dont_Have_Memory_So_How_Do_They_Remember/        # Statelessness & memory fundamentals
├── 23_Short_Term_Memory_in_LangGraph/                       # InMemory, PostgresSaver, trim, delete, summarize
├── 24_Long_Term_Memory_in_LangGraph/                        # InMemoryStore, PostgresStore & Docker LTM
├── 25_Blog_Writing_Agent_AI_Agent_Project/                  # Multi-agent blog planner, researcher & UI
├── 26_Corrective_RAG/                                       # CRAG: refinement, evaluation, Tavily & rewrite
├── 27_Self_RAG/                                             # Self-RAG: retrieve/rel/support/usefulness loops
├── .gitignore                                               # Ignores .venv, .env, *.db, *.faiss caches
├── LICENSE                                                  # MIT License
└── README.md                                                # Master Repository Documentation
```

---

## 🔍 28-Module Comprehensive Deep Dive

### [00. Agentic AI using LangGraph](00_Agentic_AI_using_LangGraph)

- **Core Technology:** LangGraph, Agentic AI Systems, Stateful Graph Workflows.
- **Description:** Establishes the complete roadmap for the 28-part LangGraph series, introducing why graph-based orchestration is needed for reliable, multi-step AI agents.
- **Key Concepts Covered:**

  - Progression from GenAI fundamentals to deterministic, cyclic, and autonomous multi-agent graphs.
  - Overview of memory, persistence, streaming, tool calling, MCP, HITL, and production RAG patterns.
  - Detailed curriculum guide in [`README.md`](00_Agentic_AI_using_LangGraph/README.md).


---
### [01. Generative AI vs. Agentic AI](01_Generative_AI_vs_Agentic_AI)

- **Core Technology:** Foundation Models, Autonomous Workflows, Decision Loops.
- **Description:** Contrasts single-turn prompt-response Generative AI systems with proactive, goal-driven Agentic AI workflows.
- **Key Concepts Covered:**

  - Passive text/code generation vs. goal-directed planning, tool execution, and self-correction.
  - Real-world examples showing where prompt-only systems fail without agency.
  - Conceptual breakdown in [`README.md`](01_Generative_AI_vs_Agentic_AI/README.md).


---
### [02. What Is Agentic AI?](02_What_is_Agentic_AI)

- **Core Technology:** Agent Autonomy, Planning, Tool Integration, Memory.
- **Description:** Examines the core building blocks and levels of autonomy that define modern Agentic AI architectures.
- **Key Concepts Covered:**

  - Core pillars of an AI agent: reasoning controller, memory, tools, and environment feedback.
  - Balancing autonomy vs. determinism in enterprise workflows.
  - Detailed explanation in [`README.md`](02_What_is_Agentic_AI/README.md).


---
### [03. LangChain vs. LangGraph](03_LangChain_vs_LangGraph)

- **Core Technology:** LangChain (LCEL), LangGraph (`StateGraph`), Cyclic vs. DAG Execution.
- **Description:** Compares linear/DAG pipelines in LangChain Expression Language (LCEL) against stateful, cyclic execution graphs in LangGraph.
- **Key Concepts Covered:**

  - Why DAG chains struggle with loops, human approvals, and complex multi-actor state.
  - When to choose LangChain LCEL vs. LangGraph `StateGraph`.
  - Side-by-side architectural comparison in [`README.md`](03_LangChain_vs_LangGraph/README.md).


---
### [04. LangGraph Core Concepts](04_LangGraph_Core_Concepts)

- **Core Technology:** `StateGraph`, `TypedDict`, Nodes, Edges, Reducers, Supersteps.
- **Description:** Introduces the foundational primitives of LangGraph execution, inspired by Pregel/BSP superstep semantics.
- **Key Concepts Covered:**

  - Defining shared state schemas and reducer functions (`operator.add`, `add_messages`).
  - Connecting processing nodes via normal edges and runtime conditional edges.
  - Deep conceptual guide in [`README.md`](04_LangGraph_Core_Concepts/README.md).


---
### [05. Sequential Workflows in LangGraph](05_Sequential_Workflows_in_LangGraph)

- **Core Technology:** `StateGraph`, Sequential Edges, Prompt Chaining, Structured Pipelines.
- **Description:** Implements linear multi-step workflows progressing from pure Python nodes to single-LLM and multi-stage prompt-chaining graphs.
- **Notebooks & Code:**

  - [`01_sequential_workflow_without_llm.ipynb`](05_Sequential_Workflows_in_LangGraph/01_sequential_workflow_without_llm.ipynb): Deterministic BMI calculation graph demonstrating basic state transitions.
  - [`02_sequential_workflow_with_llm.ipynb`](05_Sequential_Workflows_in_LangGraph/02_sequential_workflow_with_llm.ipynb): Single-LLM Q&A sequential workflow.
  - [`03_sequential_workflow_using_prompt_chaining.ipynb`](05_Sequential_Workflows_in_LangGraph/03_sequential_workflow_using_prompt_chaining.ipynb): Multi-step outline-to-blog prompt chaining.


---
### [06. Parallel Workflows in LangGraph](06_Parallel_Workflows_in_LangGraph)

- **Core Technology:** Concurrent Fan-Out / Fan-In, `StateGraph`, Annotated Reducers.
- **Description:** Executes independent analysis branches in parallel and aggregates their results cleanly into shared state.
- **Notebooks & Code:**

  - [`01_parallel_workflow_without_llm.ipynb`](06_Parallel_Workflows_in_LangGraph/01_parallel_workflow_without_llm.ipynb): Parallel cricket analytics pipeline computing strike rate, boundary %, and balls/boundary concurrently.
  - [`02_parallel_workflow_with_llm.ipynb`](06_Parallel_Workflows_in_LangGraph/02_parallel_workflow_with_llm.ipynb): Concurrent multi-criteria UPSC essay evaluator aggregating scores and feedback.


---
### [07. Conditional Workflows in LangGraph](07_Conditional_Workflows_in_LangGraph)

- **Core Technology:** `add_conditional_edges`, Router Functions, Dynamic Branching.
- **Description:** Routes graph execution dynamically at runtime based on intermediate state evaluations.
- **Notebooks & Code:**

  - [`01_conditional_workflow_without_llm.ipynb`](07_Conditional_Workflows_in_LangGraph/01_conditional_workflow_without_llm.ipynb): Quadratic equation solver branching on discriminant values (`> 0`, `= 0`, `< 0`).
  - [`02_conditional_workflow_with_llm.ipynb`](07_Conditional_Workflows_in_LangGraph/02_conditional_workflow_with_llm.ipynb): Sentiment-driven customer support reply router (`positive` vs. `negative` diagnosis).


---
### [08. Iterative Workflows in LangGraph](08_Iterative_Workflows_in_LangGraph)

- **Core Technology:** Cyclic Edges, Generate-Evaluate-Optimize Loops, Iteration Guards.
- **Description:** Builds self-refining cyclic workflows where an evaluator critiques generated outputs and loops back until quality criteria or max iterations are met.
- **Notebooks & Code:**

  - [`Iterative_workflow_with_llm.ipynb`](08_Iterative_Workflows_in_LangGraph/Iterative_workflow_with_llm.ipynb): Iterative X (Twitter) post generator, evaluator, and optimizer loop with retry limits.


---
### [09. Building a Chatbot with Memory](09_How_to_build_a_Chatbot_using_LangGraph)

- **Core Technology:** `MessagesState`, `add_messages`, `InMemorySaver`.
- **Description:** Constructs a stateful multi-turn conversational chatbot that retains context across turns using LangGraph checkpointers.
- **Notebooks & Code:**

  - [`question_answering_chatbot_with_memory.ipynb`](09_How_to_build_a_Chatbot_using_LangGraph/question_answering_chatbot_with_memory.ipynb): Multi-turn chat loop backed by `thread_id` checkpointing.


---
### [10. Persistence & Fault Tolerance](10_Persistence_in_LangGraph)

- **Core Technology:** Checkpointers, `get_state()`, `get_state_history()`, Time-Travel, `update_state()`.
- **Description:** Explores how LangGraph persists state snapshots at every superstep to support state inspection, replay, branching, and crash recovery.
- **Notebooks & Code:**

  - [`01_persistence_in_langgraph.ipynb`](10_Persistence_in_LangGraph/01_persistence_in_langgraph.ipynb): Inspecting state snapshots, history replay, and time-travel state updates.
  - [`02_fault_tolerance.ipynb`](10_Persistence_in_LangGraph/02_fault_tolerance.ipynb): Simulating mid-execution failures and resuming cleanly from the last saved checkpoint.


---
### [11. Chatbot UI with LangGraph & Streamlit](11_Building_a_Chatbot_with_UI_in_LangGraph_and_Streamlit)

- **Core Technology:** Streamlit, `st.session_state`, LangGraph Checkpointing.
- **Description:** Bridges a compiled LangGraph backend with an interactive Streamlit chat interface for real-time browser conversations.
- **Application Architecture:**

  - [`langgraph_backend.py`](11_Building_a_Chatbot_with_UI_in_LangGraph_and_Streamlit/langgraph_backend.py): Exports the compiled conversational `chatbot` graph with memory checkpointer.
  - [`streamlit_frontend.py`](11_Building_a_Chatbot_with_UI_in_LangGraph_and_Streamlit/streamlit_frontend.py): Streamlit chat UI managing message history and graph invocations.


---
### [12. Streaming in LangGraph](12_Streaming_in_LangGraph)

- **Core Technology:** `.stream(..., stream_mode="messages")`, `st.write_stream`, Real-Time Token Streaming.
- **Description:** Upgrades the Streamlit chatbot to stream LLM response chunks token-by-token instead of waiting for full completion.
- **Application Architecture:**

  - [`langgraph_backend.py`](12_Streaming_in_LangGraph/langgraph_backend.py): LangGraph conversational backend supporting streaming responses.
  - [`streamlit_frontend_streaming.py`](12_Streaming_in_LangGraph/streamlit_frontend_streaming.py): Streamlit interface rendering live token streams.


---
### [13. Multi-Thread Resume Chat (ChatGPT Style)](13_How_to_build_a_Resume_Chat_feature_like_ChatGPT)

- **Core Technology:** Multi-Thread `thread_id` Management, Sidebar Thread Switcher, Streamlit.
- **Description:** Implements a ChatGPT-style sidebar allowing users to create new conversations, list past threads, and resume any prior chat seamlessly.
- **Application Architecture:**

  - [`langgraph_backend.py`](13_How_to_build_a_Resume_Chat_feature_like_ChatGPT/langgraph_backend.py): Thread-scoped LangGraph backend storing per-thread histories.
  - [`streamlit_frontend_threading.py`](13_How_to_build_a_Resume_Chat_feature_like_ChatGPT/streamlit_frontend_threading.py): Multi-thread Streamlit sidebar UI with instant thread switching.


---
### [14. SQLite Database Integration](14_LangGraph_with_SQLite_Chatbot_with_Database_Integration)

- **Core Technology:** `langgraph-checkpoint-sqlite`, `SqliteSaver`, `sqlite3`, Streamlit.
- **Description:** Replaces volatile RAM checkpointing with durable SQLite persistence so chat threads and histories survive server restarts.
- **Application Architecture:**

  - [`langgraph_database_backend.py`](14_LangGraph_with_SQLite_Chatbot_with_Database_Integration/langgraph_database_backend.py): Connects `SqliteSaver` to `chatbot.db` and retrieves all persisted thread IDs.
  - [`streamlit_frontend_database.py`](14_LangGraph_with_SQLite_Chatbot_with_Database_Integration/streamlit_frontend_database.py): Streamlit UI reloading saved conversations directly from SQLite.


---
### [15. LangSmith Crash Course](15_LangSmith_Crash_Course)

- **Core Technology:** LangSmith Tracing, `@traceable`, RAG Observability, Agent Debugging.
- **Description:** Provides a focused crash course on tracing LLM calls, chains, four progressive RAG pipelines (`v1`–`v4`), ReAct agents, and LangGraph executions.
- **Scripts & Demos:**

  - [`01_simple_llm_call.py`](15_LangSmith_Crash_Course/01_simple_llm_call.py) & [`02_sequential_chain.py`](15_LangSmith_Crash_Course/02_sequential_chain.py): Basic LLM and multi-step chain tracing.
  - [`03_rag_v1.py`](15_LangSmith_Crash_Course/03_rag_v1.py) through [`03_rag_v4.py`](15_LangSmith_Crash_Course/03_rag_v4.py): Evolving RAG tracing with `@traceable` and index caching.
  - [`04_agent.py`](15_LangSmith_Crash_Course/04_agent.py) & [`05_langgraph.py`](15_LangSmith_Crash_Course/05_langgraph.py): Tracing autonomous tool agents and LangGraph runs.


---
### [16. Observability in LangGraph](16_Observability_in_LangGraph)

- **Core Technology:** LangSmith Project Tagging, RunnableConfig Metadata, SQLite + Streamlit.
- **Description:** Wires production LangSmith tracing, thread metadata, and custom run names into the full-stack SQLite chatbot UI.
- **Application Architecture:**

  - [`langgraph_database_backend.py`](16_Observability_in_LangGraph/langgraph_database_backend.py): Instrumented SQLite-backed LangGraph workflow.
  - [`streamlit_frontend_database.py`](16_Observability_in_LangGraph/streamlit_frontend_database.py): Streamlit frontend passing thread/run metadata for observability.


---
### [17. Tools in LangGraph](17_Tools_in_LangGraph)

- **Core Technology:** `bind_tools`, `ToolNode`, `tools_condition`, Custom `@tool`, DuckDuckGo / Stock / Calculator Tools.
- **Description:** Empowers LangGraph agents to invoke external tools autonomously and stream both tool-call statuses and final answers into Streamlit.
**Notebooks & App:**

- [`tools_in_langgraph.ipynb`](17_Tools_in_LangGraph/tools_in_langgraph.ipynb): Notebook walkthrough of `ToolNode` and `tools_condition` routing.
- [`langgraph_tool_backend.py`](17_Tools_in_LangGraph/langgraph_tool_backend.py) & [`streamlit_frontend_tool.py`](17_Tools_in_LangGraph/streamlit_frontend_tool.py): Tool-enabled SQLite chatbot with live tool-execution status containers.


---
### [18. Building an MCP Client with LangGraph](18_How_to_build_MCP_Client_using_LangGraph)

- **Core Technology:** Model Context Protocol (MCP), `langchain-mcp-adapters`, FastMCP, Async LangGraph.
- **Description:** Connects a LangGraph agent as an MCP client communicating with a standalone MCP tool server (`math_server.py`) inside a Streamlit UI.
- **Application Architecture:**

  - [`math_server.py`](18_How_to_build_MCP_Client_using_LangGraph/math_server.py): Local MCP server exposing arithmetic tools over stdio/MCP.
  - [`langgraph_mcp_backend.py`](18_How_to_build_MCP_Client_using_LangGraph/langgraph_mcp_backend.py): Async LangGraph backend loading MCP server tools dynamically.
  - [`streamlit_frontend_mcp.py`](18_How_to_build_MCP_Client_using_LangGraph/streamlit_frontend_mcp.py): Streamlit UI interacting with the MCP-powered agent.


---
### [19. RAG using LangGraph](19_RAG_using_LangGraph)

- **Core Technology:** FAISS / Vector Stores, Document Loaders, `rag_tool`, Stateful RAG Graph.
- **Description:** Integrates Retrieval-Augmented Generation into a tool-calling LangGraph chatbot with per-thread PDF ingestion inside Streamlit.
**Notebooks & App:**

- [`rag_in_langgraph.ipynb`](19_RAG_using_LangGraph/rag_in_langgraph.ipynb): Core LangGraph RAG workflow notebook.
- [`langraph_rag_backend.py`](19_RAG_using_LangGraph/langraph_rag_backend.py) & [`streamlit_frontend_rag.py`](19_RAG_using_LangGraph/streamlit_frontend_rag.py): Full-stack PDF upload & per-thread RAG chatbot UI.


---
### [20. Human-in-the-Loop (HITL) Workflows](20_Human_in_the_loop_HITL_using_LangGraph)

- **Core Technology:** `interrupt()`, `Command(resume=...)`, Checkpointer Pause/Resume.
- **Description:** Demonstrates pausing graph execution mid-flight for human confirmation (e.g., before executing sensitive actions like stock purchases) and resuming cleanly.
**Notebooks & Scripts:**

- [`human_in_the_loop.ipynb`](20_Human_in_the_loop_HITL_using_LangGraph/human_in_the_loop.ipynb): Interactive HITL pause/resume patterns.
- [`chatbot_without_hitl.py`](20_Human_in_the_loop_HITL_using_LangGraph/chatbot_without_hitl.py) vs. [`chatbot_with_hitl.py`](20_Human_in_the_loop_HITL_using_LangGraph/chatbot_with_hitl.py): Side-by-side comparison showing approval gating with `interrupt()`.


---
### [21. Modular Subgraphs in LangGraph](21_How_to_build_Subgraphs_in_LangGraph)

- **Core Technology:** Composable `StateGraph` Subgraphs, Isolated vs. Shared State Schemas.
- **Description:** Teaches how to encapsulate multi-node sub-workflows as reusable subgraphs—either sharing parent state directly or translating across isolated state schemas.
- **Notebooks & Code:**

  - [`subgraph_isolated_in_langgraph.ipynb`](21_How_to_build_Subgraphs_in_LangGraph/subgraph_isolated_in_langgraph.ipynb): Parent/child graphs with distinct schemas bridged via a wrapper node.
  - [`subgraph_shared_in_langgraph.ipynb`](21_How_to_build_Subgraphs_in_LangGraph/subgraph_shared_in_langgraph.ipynb): Directly mounting a compiled subgraph sharing the parent `State`.


---
### [22. How LLMs Remember Across Sessions](22_LLMs_Dont_Have_Memory_So_How_Do_They_Remember)

- **Core Technology:** Context Windows, Conversation Buffers, Short-Term vs. Long-Term Memory.
- **Description:** Breaks down why LLMs are fundamentally stateless and compares thread-scoped short-term memory against user-scoped long-term memory.
- **Notebooks & Code:**

  - [`memory_in_llm.ipynb`](22_LLMs_Dont_Have_Memory_So_How_Do_They_Remember/memory_in_llm.ipynb): Hands-on demonstration of LLM statelessness and memory simulation.


---
### [23. Short-Term Memory & Context Management](23_Short_Term_Memory_in_LangGraph)

- **Core Technology:** `InMemorySaver`, `PostgresSaver`, `trim_messages`, `RemoveMessage`, Conditional Summarization, Docker.
- **Description:** Covers production short-term memory from RAM checkpointers to Dockerized PostgreSQL persistence and three context-overflow mitigation strategies.
**Notebooks & Config:**

- [`01_short_term_memory_basics.ipynb`](23_Short_Term_Memory_in_LangGraph/01_short_term_memory_basics.ipynb): Stateless baseline vs. `InMemorySaver` thread isolation.
- [`02_short_term_memory_persistence.ipynb`](23_Short_Term_Memory_in_LangGraph/02_short_term_memory_persistence.ipynb) & [`docker-compose.yml`](23_Short_Term_Memory_in_LangGraph/docker-compose.yml): Durable PostgreSQL checkpointing across restarts.
- [`03_short_term_memory_trimming.ipynb`](23_Short_Term_Memory_in_LangGraph/03_short_term_memory_trimming.ipynb), [`04_short_term_memory_deletion.ipynb`](23_Short_Term_Memory_in_LangGraph/04_short_term_memory_deletion.ipynb) & [`05_short_term_memory_summarization.ipynb`](23_Short_Term_Memory_in_LangGraph/05_short_term_memory_summarization.ipynb): Token-budget trimming, `RemoveMessage` pruning, and threshold-driven summarization.


---
### [24. Long-Term Memory with PostgresStore](24_Long_Term_Memory_in_LangGraph)

- **Core Technology:** `InMemoryStore`, `PostgresStore`, `pgvector`, Namespaced Semantic Search, Docker Compose.
- **Description:** Implements cross-thread user memory stores that extract, deduplicate (`is_new`), and retrieve personalized user facts across separate conversations.
**Notebooks & Config:**

- [`01_long_term_memory_basics.ipynb`](24_Long_Term_Memory_in_LangGraph/01_long_term_memory_basics.ipynb): Store namespaces, `put()`, `get()`, and semantic vector search (`all-MiniLM-L6-v2` / Gemini / OpenAI embeddings).
- [`02_long_term_memory_implementation.ipynb`](24_Long_Term_Memory_in_LangGraph/02_long_term_memory_implementation.ipynb): Incremental chatbot memory extraction (`remember -> chat`).
- [`03_long_term_memory_postgres.ipynb`](24_Long_Term_Memory_in_LangGraph/03_long_term_memory_postgres.ipynb) & [`docker-compose.yml`](24_Long_Term_Memory_in_LangGraph/docker-compose.yml): Persistent `PostgresStore` backed by `pgvector/pgvector:pg16`.


---
### [25. AI Blog Writing Agent (Capstone Project)](25_Blog_Writing_Agent_AI_Agent_Project)

- **Core Technology:** Orchestrator-Worker (`Send` API), Tavily Web Research, Reducer Subgraph, Gemini Image Gen, Streamlit UI.
- **Description:** Builds a complete planning AI agent that routes topics (`closed_book` / `hybrid` / `open_book`), conducts Tavily research, drafts sections in parallel using Medium-style prompts, generates diagrams, and exposes a 5-tab Streamlit app.
**Notebooks & App:**

- [`01_blog_writing_agent_basic.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/01_blog_writing_agent_basic.ipynb) & [`02_blog_writing_agent_improved_prompting.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/02_blog_writing_agent_improved_prompting.ipynb): Orchestrator-Worker baseline and schema/prompt engineering upgrades.
- [`tavily_test.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/tavily_test.ipynb), [`03_blog_writing_agent_research.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/03_blog_writing_agent_research.ipynb) & [`04_blog_writing_agent_research_fine_tuned.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/04_blog_writing_agent_research_fine_tuned.ipynb): Conditional routing, Tavily search, date filtering, and citation grounding.
- [`05_blog_writing_agent_image_generation.ipynb`](25_Blog_Writing_Agent_AI_Agent_Project/05_blog_writing_agent_image_generation.ipynb), [`blog_writing_agent_backend.py`](25_Blog_Writing_Agent_AI_Agent_Project/blog_writing_agent_backend.py) & [`blog_writing_agent_frontend.py`](25_Blog_Writing_Agent_AI_Agent_Project/blog_writing_agent_frontend.py): Image-planning reducer subgraph and full Streamlit application.


---
### [26. Corrective RAG (CRAG)](26_Corrective_RAG)

- **Core Technology:** FAISS, `HuggingFaceEmbeddings`, Retrieval Evaluator, Knowledge Refinement, Tavily Web Search, `InMemoryRateLimiter`.
- **Description:** Implements Corrective RAG from first principles across 6 iterations to eliminate "blind trust" in irrelevant chunks via thresholded scoring (`0.3` / `0.7`), sentence-strip filtering, query rewriting, and hybrid internal+external merging.
- **Notebooks & Code:**

  - [`01_basic_rag.ipynb`](26_Corrective_RAG/01_basic_rag.ipynb) & [`02_retrieval_refinement.ipynb`](26_Corrective_RAG/02_retrieval_refinement.ipynb): Textbook RAG baseline and sentence-strip decomposition/filtration.
  - [`03_retrieval_evaluator.ipynb`](26_Corrective_RAG/03_retrieval_evaluator.ipynb) & [`04_web_search_refinement.ipynb`](26_Corrective_RAG/04_web_search_refinement.ipynb): Structured chunk scoring (`CORRECT` / `INCORRECT` / `AMBIGUOUS`) and Tavily search integration.
  - [`05_query_rewrite.ipynb`](26_Corrective_RAG/05_query_rewrite.ipynb) & [`06_ambiguous.ipynb`](26_Corrective_RAG/06_ambiguous.ipynb): Search-optimized query rewriting and merged internal+external context refinement.


---
### [27. Self-Reflective RAG (Self-RAG)](27_Self_RAG)

- **Core Technology:** Self-Reflection Gates (`Retrieve`, `ISREL`, `ISSUP`, `ISUSE`), Revision & Rewrite Loops, FAISS, `InMemoryRateLimiter`.
- **Description:** Builds a self-fact-checking RAG system across 7 progressive steps (plus an optional web-fallback extension) that verifies retrieval need, chunk relevance, hallucination grounding, and answer usefulness.
- **Notebooks & Code:**

  - [`self_rag_step1.ipynb`](27_Self_RAG/self_rag_step1.ipynb) & [`self_rag_step2.ipynb`](27_Self_RAG/self_rag_step2.ipynb): Retrieval decision gate (`decide_retrieval`) and per-chunk relevance filtering (`is_relevant`).
  - [`self_rag_step3.ipynb`](27_Self_RAG/self_rag_step3.ipynb) & [`self_rag_web.ipynb`](27_Self_RAG/self_rag_web.ipynb): Grounded generation (`generate_from_context`) and optional Tavily web-search fallback.
  - [`self_rag_step4.ipynb`](27_Self_RAG/self_rag_step4.ipynb) & [`self_rag_step5.ipynb`](27_Self_RAG/self_rag_step5.ipynb): Hallucination detection (`is_sup`) and strict bounded revision loop (`revise_answer`).
  - [`self_rag_step6.ipynb`](27_Self_RAG/self_rag_step6.ipynb) & [`self_rag_step7.ipynb`](27_Self_RAG/self_rag_step7.ipynb): Answer usefulness verification (`is_use`) and `rewrite_question -> retrieve` loop.

---

## 💡 Featured Showcase Projects

1. **✍️ Autonomous Multi-Agent Blog Writer ([`25_Blog_Writing_Agent_AI_Agent_Project`](25_Blog_Writing_Agent_AI_Agent_Project))**
   - **Overview**: Plans structured multi-section outlines, decides whether Tavily web search is needed (`closed_book` / `hybrid` / `open_book`), drafts sections concurrently via LangGraph `Send`, and streams progress to a 5-tab Streamlit app.
   - **Run**: `cd 25_Blog_Writing_Agent_AI_Agent_Project` then `streamlit run blog_writing_agent_frontend.py`

2. **🔍 Corrective RAG (CRAG) Pipeline ([`26_Corrective_RAG`](26_Corrective_RAG))**
   - **Overview**: Evaluates FAISS textbook retrieval quality, filters sentence strips, rewrites queries for Tavily web search on `INCORRECT`/`AMBIGUOUS` verdicts, and caches local HuggingFace embeddings (`all-MiniLM-L6-v2`) with `InMemoryRateLimiter`.

3. **🪞 Self-Reflective RAG (Self-RAG) System ([`27_Self_RAG`](27_Self_RAG))**
   - **Overview**: Verifies every step of RAG execution (`decide_retrieval` -> `is_relevant` -> `is_sup` -> `revise_answer` -> `is_use` -> `rewrite_question`) to eliminate indiscriminate retrieval and hallucinations.

4. **🗄️ Persistent & Observable Chatbots ([`14_LangGraph_with_SQLite_Chatbot_with_Database_Integration`](14_LangGraph_with_SQLite_Chatbot_with_Database_Integration), [`18_How_to_build_MCP_Client_using_LangGraph`](18_How_to_build_MCP_Client_using_LangGraph), [`24_Long_Term_Memory_in_LangGraph`](24_Long_Term_Memory_in_LangGraph))**
   - **Overview**: Full-stack Streamlit interfaces featuring SQLite thread persistence, MCP tool integration, LangSmith tracing, and Dockerized PostgreSQL (`pgvector`) long-term semantic memory.

---

## 🛠 Technology & Integration Matrix

| Category                       | Supported Technologies & Libraries                                                                                             |
| :----------------------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| **Agent Framework**            | [LangGraph](https://langchain-ai.github.io/langgraph/), LangChain Core, LangChain Community                                    |
| **Foundation Models**          | Google Gemini (`gemini-2.5-flash`), OpenAI (`gpt-4o-mini` / `gpt-4.1-mini`)                                                    |
| **Embeddings & Vector Stores** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`), Google Gemini Embeddings, OpenAI Embeddings, FAISS, Chroma, `pgvector` |
| **Persistence & Memory**       | `InMemorySaver`, `SqliteSaver`, `PostgresSaver`, `InMemoryStore`, `PostgresStore`, Docker Compose                              |
| **Tools, Search & Protocols**  | Tavily Web Search (`langchain-tavily` / `TavilySearchResults`), Model Context Protocol (MCP), Custom `@tool`                   |
| **Observability & Guardrails** | LangSmith, `InMemoryRateLimiter`, Pydantic v2 Structured Outputs, HITL `interrupt()` / `Command`                               |
| **Frontend & Packaging**       | Streamlit, `python-dotenv`, `psycopg[binary,pool]`, `pypdf`                                                                    |

---

## 🚀 Getting Started Locally

### 1. Clone the Repository

```bash
git clone https://github.com/shubhamnagar234/LangGraph.git
cd LangGraph
```

### 2. Set Up a Python Virtual Environment

```powershell
# Create virtual environment
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate on macOS / Linux
source .venv/bin/activate
```

### 3. Install Dependencies

Install the core packages needed across the modules (add module-specific extras like `psycopg[binary,pool]` or `langgraph-checkpoint-postgres` when running PostgreSQL notebooks):

```bash
pip install --upgrade pip
pip install langgraph langchain langchain-core langchain-community langchain-google-genai langchain-openai langchain-huggingface sentence-transformers faiss-cpu pypdf python-dotenv streamlit tavily-python langsmith
```

### 4. Start Docker Services (for Modules 23 & 24)

```bash
cd 24_Long_Term_Memory_in_LangGraph
docker compose up -d
```

---

## 🔑 Environment Configuration (.env)

Create a `.env` file in the root directory with your required API keys:

```env
# Google Gemini (default active provider across modules)
GOOGLE_API_KEY="your-google-gemini-api-key"

# OpenAI (optional toggle available across modules)
OPENAI_API_KEY="your-openai-api-key"

# Tavily Web Search (Modules 25, 26, 27)
TAVILY_API_KEY="your-tavily-api-key"

# Optional: HuggingFace Hub & LangSmith Observability
HF_TOKEN="your-huggingface-read-token"
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_API_KEY="your-langsmith-api-key"
LANGCHAIN_PROJECT="LangGraph-Masterclass"
```

---

## 🛡 Production Best Practices for LangGraph

- **Keep Secrets Safe**: Never commit `.env` files, database binaries, or local FAISS indexes (`.gitignore` excludes `.env`, `*.db`, `*.faiss`, and `.venv`).
- **Normalize Multimodal/List Content**: Newer Gemini responses can return `AIMessage.content` as a `list` of blocks; always normalize content to text before calling `.strip()`.
- **Pace Free-Tier Requests**: Use `langchain_core.rate_limiters.InMemoryRateLimiter` (e.g., `requests_per_second=0.2` for ~12 RPM) when running sentence-by-sentence loops in CRAG or Self-RAG on Gemini Free Tier.
- **Bound Cyclic Loops**: Always enforce retry counters (`retries`, `rewrite_tries`, `max_retries`) on iterative self-correction loops to prevent infinite cycles and runaway API usage.
- **Use Durable Checkpointers & Stores in Production**: Replace `InMemorySaver` and `InMemoryStore` with `SqliteSaver` or PostgreSQL (`PostgresSaver` / `PostgresStore`) so threads and user memories survive restarts.

---

## 🤝 Contributing & License

Contributions, feedback, and improvements are warmly welcomed! Feel free to fork the repository, open an issue, or submit a pull request.

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete details.

Crafted with ❤️ by **Shubham Nagar**
