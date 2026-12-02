# RAG using LangGraph

## Overview

This chapter demonstrates how to convert a standard chatbot into a RAG (Retrieval-Augmented Generation) chatbot using LangGraph. It recaps previous incremental features (UI, streaming, persistence, observability, tools, MCP), demonstrates a multi-utility chatbot that accepts PDF uploads, and executes a three-step plan:

- **Recap of Previous Incremental Features**: UI, streaming, persistence, observability, tools, and MCP.
- **Multi-Utility Chatbot Demonstration**: Uploading a PDF, asking document-grounded questions, and mixing RAG with existing tools (calculator, stock price, MCP).
- **Three-Step Implementation Plan**:
  1. **Quick RAG Recap**
  2. **Build a RAG Tool from Scratch in LangGraph** (Jupyter Notebook implementation using FAISS vector store)
  3. **Integrate RAG into the Existing Chatbot Project**

---

## Intro and Recap

This section serves as a progress update for the **Agentic AI using LangGraph** project, which has been incrementally building a production-grade, multi-utility chatbot.

So far, the project has evolved from a basic prompt-and-response chatbot into a sophisticated agent by integrating several key architectural layers:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PLAYLIST INCREMENTAL PROGRESSION ROADMAP                 │
└─────────────────────────────────────────────────────────────────────────────┘
  [1] User Interface (UI)      ──► Streamlit Web Application
  [2] Streaming Output         ──► Real-Time Token Generation (`astream`)
  [3] State Persistence        ──► Multi-Session Resumption (SQLite Checkpoints)
  [4] Observability            ──► Execution Tracing with LangSmith
  [5] Autonomous Tools         ──► Web Search, Calculations, Market Data
  [6] Model Context Protocol   ──► Decoupled Client-Server Tools (`stdio` / `sse`)
  [7] Grounded RAG (Current)   ──► Dynamic PDF Ingestion & Retrieval (FAISS)
```

### Cumulative Architectural Milestones

- **User Interface (UI)**: Built with Streamlit to enable interactive user engagement and conversation management.
- **Streaming**: Implemented for real-time, token-by-token response generation via asynchronous stream generators.
- **Persistence**: Backed by checkpointers (SQLite / `aiosqlite`) to maintain conversation state and resume previous chat threads seamlessly.
- **Observability**: Integrated with LangSmith to monitor, debug, and trace internal graph executions, token usage, and latency.
- **Tools**: Expanded capabilities by connecting the agent to external execution functions (search engines, calculators, and financial APIs) via ReAct loops.
- **MCP (Model Context Protocol)**: Incorporated to decouple tool servers from the client application, enabling standardized connections across local `stdio` subprocesses and remote `sse` endpoints.

### Current Goal: Grounded RAG Integration

The goal is to further upgrade the chatbot by adding **Retrieval-Augmented Generation (RAG)**, transforming it into an agent capable of accepting custom document uploads (such as PDFs) and performing grounded, hallucination-free question answering.

| Feature Layer         | Technology / Implementation     | Core Responsibility                                                 |
| :-------------------- | :------------------------------ | :------------------------------------------------------------------ |
| **Frontend UI**       | Streamlit                       | Chat interface, thread management, dynamic renaming, file upload.   |
| **Streaming**         | `astream`, `st.write_stream`    | Real-time token delivery to the user without blocking.              |
| **State Persistence** | SQLite / `aiosqlite`            | Checkpointing conversation threads across browser reloads.          |
| **Observability**     | LangSmith                       | Tracing tool invocations, LLM latency, and agent decision branches. |
| **Native Tools**      | LangChain `@tool`, `ToolNode`   | Native arithmetic, DuckDuckGo search, Alpha Vantage stock price.    |
| **Protocol Tools**    | `langchain-mcp-adapters`        | Decoupled local (`stdio`) and remote (`sse`) MCP servers.           |
| **RAG (Current)**     | **FAISS + LangGraph Retriever** | **Grounded Q&A over user-uploaded PDF documents.**                  |

---

## Goal: Convert Chatbot into a RAG Chatbot (Upload Documents → Question Answering) and UI Demo

The objective is to upgrade the existing project into a multi-utility chatbot by integrating Retrieval-Augmented Generation (RAG). This transformation enables the chatbot to process user-uploaded documents, such as PDFs, and provide grounded answers based on that content.

### UI Capabilities:

- **Document Upload**: The UI includes a file uploader, allowing users to input personal documents or E-books for analysis.
- **Grounded Question Answering**: After uploading a file, the user can ask specific questions about the document content. The chatbot utilizes a RAG tool to retrieve relevant segments and generate accurate, context-aware responses.
- **Multi-Utility Functionality**: Beyond document analysis, the chatbot maintains its previous capabilities, such as integrating external tools for real-time information (e.g., fetching stock prices). This creates a flexible system that handles standard chat, tool-based queries, and RAG-based document interrogation simultaneously.

![Figure 1: Goal — Convert Chatbot into a RAG Chatbot and UI Capabilities](images/goal_convert_chatbot_into_a_rag_chatbot_upload_documents_question_answering_and_ui_demo.png)
_Figure 1: Architectural transformation from a standard conversational bot to a document-grounded RAG chatbot alongside Streamlit UI capabilities (PDF upload, grounded Q&A, web search, and stock market queries)._

---

## Demo: Upload PDF, Ask Document-Grounded Questions; Tools Continue to Work (Stock Price Example)

The multi-utility chatbot processes PDF document uploads and performs grounded question-answering. By uploading a document, the user can ask questions specific to that file, and the chatbot uses a RAG tool to retrieve relevant information and provide accurate answers.

Additionally, the chatbot retains its existing functionality by successfully processing tool-based queries, such as fetching the stock price of Apple, alongside the RAG document analysis.

![Figure 2: Multi-Utility PDF Chatbot Workflow and Stock Insights Demo](images/demo_upload_pdf_ask_document_grounded_questions_tools_continue_to_work_stock_price_example.png)
_Figure 2: End-to-end UI workflow showcasing PDF document indexing alongside live multi-utility tool execution (fetching AAPL stock price data)._

---

## Plan of Action: Three Conceptual Parts (RAG Recap, Standalone RAG Code, Integrate into Existing Project)

A three-step plan is executed to transform the existing multi-utility chatbot into a RAG-enabled system:

- **Quick RAG Recap**: A theoretical review of Retrieval-Augmented Generation, covering why it is necessary (e.g., handling outdated knowledge, privacy for personal documents, and reducing AI hallucinations), what the core principle of in-context learning is, and how the general architecture works.
- **Standalone RAG Development**: Writing the RAG logic from scratch in a separate codebase using LangGraph. This step ensures that the core components—document loading, splitting, embedding, vector storage, and the retriever tool—are functional and well-understood in isolation before being added to the main project.
- **Project Integration**: The independently developed RAG tool is integrated into the existing chatbot project. This involves updating the backend logic to handle PDF ingestion and modifying the frontend to allow document uploads, effectively merging the new capability with existing features like the calculator, stock price checker, and MCP tools.

![Figure 3: Plan of Action — Three Conceptual Parts](images/plan_of_action_three_conceptual_parts_rag_recap_standalone_rag_code_integrate_into_existing_project.png)
_Figure 3: Three-stage roadmap moving from RAG theoretical fundamentals to standalone LangGraph prototyping (`Load -> Split -> Embed -> Vector Store -> Retriever`) and final multi-utility chatbot integration._

---

## Why RAG: Outdated Knowledge, Privacy (Private Docs), and Hallucination Reduction

Three primary reasons necessitate using Retrieval-Augmented Generation (RAG) in AI applications:

- **Outdated Knowledge**: Large Language Models (LLMs) have a 'knowledge cut-off date' based on their training data. RAG allows these models to access current information via external searches rather than relying solely on static, pre-trained data.
- **Privacy**: LLMs are trained on general internet data and lack information on personal or sensitive professional files. RAG enables users to connect private, local documents securely to the model for analysis without exposing that data to the model's training process.
- **Hallucination Reduction**: LLMs can sometimes confidently generate false or non-existent information. RAG 'grounds' the model's responses by restricting it to the provided document content, ensuring it answers based on facts rather than guessing.

![Figure 4: Why RAG — Outdated Knowledge, Privacy, and Hallucination Reduction](images/why_rag_outdated_knowledge_privacy_private_docs_and_hallucination_reduction.png)
_Figure 4: Core motivations for Retrieval-Augmented Generation: overcoming training knowledge cut-offs, enabling secure Q&A over private PDFs, and reducing hallucinations via grounded context._

---

## RAG Principle: Provide LLM with Additional Context (Context-Learning) Rather than Pasting Full Documents

Retrieval-Augmented Generation (RAG) operates on the principle of in-context learning, which allows a Large Language Model (LLM) to answer questions based on external data without requiring the entire document to be pasted into the prompt. Because LLMs have limited context windows—a maximum threshold for the number of tokens they can process at once—pasting entire books, massive codebases, or extensive personal documentation is often impossible or inefficient.

The RAG mechanism solves this by:

- **Context Filtering**: Instead of providing the whole document, the system retrieves only the specific, relevant snippets that directly address the user's query.
- **The Architectural Pipeline**: The process involves splitting the document into smaller, manageable chunks, converting them into numerical embeddings (vectors) that capture their semantic meaning, and storing them in a vector database.
- **Dynamic Retrieval**: When a user asks a question, the system converts the query into a vector and performs a similarity search within the database to find the most contextually relevant chunks.
- **Grounded Generation**: These highly specific chunks are then passed to the LLM as additional context alongside the user's prompt. The model uses this grounded information, combined with its internal training (parametric knowledge), to generate a precise, accurate answer.

![Figure 5: RAG Principle — In-Context Learning vs. Basic LLM Flow](images/rag_principle_provide_llm_with_additional_context_context_learning_rather_than_pasting_full_documents.png)
_Figure 5: Comparison between basic prompt flow and RAG in-context learning, illustrating how retrieved context supplements parametric knowledge within the LLM's context window._

---

## Need for Context Filtering and Splitting to Respect Token Limits

The necessity of context filtering and splitting arises directly from the token limits (or context window) of Large Language Models (LLMs). Because LLMs can only process a finite number of tokens at any given time, it is impossible to simply feed an entire book, a large codebase, or an extensive document repository into the prompt all at once.

Key reasons for this approach include:

- **Resource Efficiency**: Splitting large documents into smaller, manageable chunks ensures that the data stays within the model's processing threshold, preventing errors or the truncation of information.
- **Selective Retrieval**: Rather than providing irrelevant data, the system filters the content to identify and retrieve only the specific segments that are semantically relevant to the user's query.
- **Improved Accuracy**: By delivering only the most pertinent information as context, the LLM is better grounded and less likely to struggle with excessive, noisy data, which reduces the potential for hallucinations.

![Figure 6: Need for Context Filtering and Splitting to Respect Token Limits](images/need_for_context_filtering_and_splitting_to_respect_token_limits.png)
_Figure 6: Pipeline demonstrating how large documents are chunked and filtered to fit within the LLM's token limit for resource efficiency, selective retrieval, and higher answer accuracy._

---

## RAG Architecture: Split → Embed → Store (Vector DB) → Retrieve → Build Prompt → Answer

The Retrieval-Augmented Generation (RAG) architecture functions as a multi-step pipeline designed to ground an LLM's responses in specific, external data. Here is the breakdown of the process:

- **Split**: The source document (e.g., a PDF or book) is divided into smaller, manageable chunks of text.
- **Embed**: Each chunk is converted into embeddings, which are numerical vectors that capture the semantic meaning of the text using an embedding model.
- **Store**: These embeddings, along with their corresponding text, are saved in a specialized vector database (like FAISS or Chroma) for efficient searching.
- **Retrieve**: When a user asks a question, the query is converted into a vector. The retriever compares this to the vectors in the database to extract the most semantically relevant chunks.
- **Build Prompt**: The original user query and the retrieved text chunks are combined into a structured prompt.
- **Answer**: This prompt is sent to the LLM, which uses the provided context and its internal knowledge to generate a grounded, accurate answer.

![Figure 7: End-to-End RAG Architecture Flow](images/rag_architecture_split_embed_store_vector_db_retrieve_build_prompt_answer.png)
_Figure 7: Six-stage RAG pipeline detailing document splitting, vector embedding, FAISS/Chroma storage, semantic retrieval, prompt template assembly, and grounded LLM generation._

---

## Implementation Setup: Packages, LLM (gpt-4o-mini or gemini-2.5-flash Example), PDF Loader, Text Splitter

The implementation setup for building a RAG-based chatbot using LangGraph involves several foundational steps to prepare the document for processing:

- **Package Installation & Setup**: The process begins by installing all necessary LangChain and LangGraph packages within a Jupyter notebook environment, followed by importing the required libraries.
- **LLM Selection**: The system initializes the Language Model (LLM), using `gpt-4o-mini` or `gemini-2.5-flash` as the primary engine for processing queries and generating responses.
- **PDF Document Loading**: To ingest external data, the `PyPDFLoader` class is utilized. By providing the file path to a PDF (e.g., an instructional book), the system creates a loader object that extracts the document's content.
- **Text Splitting**: To respect token limits and optimize context retrieval, the `RecursiveCharacterTextSplitter` is used to divide the document into smaller, more manageable chunks. During this process, parameters like chunk size and overlap are configured to ensure that contextual information is preserved between segments.

![Figure 8: Implementation Setup Workflow](images/implementation_setup_packages_llm_gpt_4o_mini_or_gemini_2_5_flash_example_pdf_loader_text_splitter.png)
_Figure 8: Foundational setup stages: dependency installation, dual-provider LLM selection (`gpt-4o-mini` or `gemini-2.5-flash`), `PyPDFLoader` extraction, and `RecursiveCharacterTextSplitter` chunking._

---

## Embeddings (OpenAIEmbeddings or GoogleGenerativeAIEmbeddings), Vector Store (FAISS) — Indexing Pipeline Completed

The indexing pipeline is finalized by converting text chunks into vector embeddings and storing them in a vector database for efficient retrieval:

- **Embedding Generation**: The system uses the OpenAIEmbeddings or GoogleGenerativeAIEmbeddings class—specifically the `text-embedding-3-small` or `gemini-embedding-001` model—to transform the document chunks into numerical vectors that encapsulate their semantic meaning.
- **Vector Storage (FAISS)**: These generated embeddings are indexed using FAISS (Facebook AI Similarity Search), a specialized vector store. The `FAISS.from_documents` function takes the split text chunks and the embedding model as inputs to build a searchable index.
- **Indexing Completion**: By the end of this stage, the document content is fully indexed, allowing the retriever component to perform similarity searches based on user queries against the stored vector representations.

![Figure 9: Embeddings and FAISS Vector Store Indexing Pipeline](images/embeddings_openaiembeddings_or_googlegenerativeaiembeddings_vector_store_faiss_indexing_pipeline_completed.png)
_Figure 9: Completing the indexing pipeline: transforming document chunks into dense vector embeddings (`text-embedding-3-small` / `gemini-embedding-001`) and building a searchable FAISS index._

---

## Retriever Demo: retriever.invoke() Returns Top-k Similar Chunks from the Vector Store

The retriever acts as the bridge between user queries and the vector store, enabling efficient document search. When the `retriever.invoke()` function is called, the system performs a semantic similarity search:

- **Mechanism**: The retriever converts the input query into an embedding vector, which is then compared against all stored vectors in the FAISS database.
- **Top-K Retrieval**: The function returns the 'k' most semantically similar chunks (set to four) that match the query's intent.
- **Context Extraction**: Each returned document object contains page content (the actual text) and metadata (like file information), both of which are critical for the LLM to provide grounded, accurate responses.

![Figure 10: Retriever Pipeline — Query to Top-k Chunks](images/retriever_demo_retriever_invoke_returns_top_k_similar_chunks_from_the_vector_store.png)
_Figure 10: Query-time similarity search showing how `retriever.invoke()` embeds the user question, queries FAISS, and extracts top-$k$ (`k=4`) document chunks with `page_content` and `metadata`._

---

## Wrap Retriever as a RAG Tool, Bind Tool to LLM, Build LangGraph Nodes (Chat Node + Tool Node)

To integrate the RAG component into a LangGraph workflow, the retriever is defined as a reusable tool and then incorporated into the graph's execution logic:

### 1. Wrapping the Retriever as a Tool:

- The retriever is wrapped in a function decorated with `@tool`.
- This function takes a user query, uses `retriever.invoke()` to fetch relevant document chunks, and returns the context and metadata to the LLM.

### 2. Binding to the LLM:

- The newly created RAG tool is added to a list of available tools, which is then bound to the LLM. This allows the model to "understand" when it needs to call this specific tool to answer a question grounded in the uploaded document.

### 3. Building LangGraph Nodes:

- **Chat Node**: This node runs the LLM, which decides whether to provide an answer directly or trigger a tool call.
- **Tool Node**: This node is responsible for executing the RAG tool (or any other available tools) once the LLM requests it, passing the retrieved information back to the chat node for final synthesis.

![Figure 11: Wrapping Retriever as a LangGraph Tool & Cyclic Workflow](images/wrap_retriever_as_a_rag_tool_bind_tool_to_llm_build_langgraph_nodes_chat_node_tool_node.png)
_Figure 11: Encapsulating `retriever.invoke()` inside `@tool`, binding it to OpenAI/Gemini LLMs, and assembling the cyclic `chat_node` ↔ `ToolNode` LangGraph workflow._

---

## Live Queries Demo: Document-Grounded Answers Take ~8–9s (Search → Retrieve → LLM)

Answering document-grounded questions takes approximately 8 to 9 seconds. This latency is primarily due to the multi-step retrieval and synthesis process required for each query:

- **Search & Retrieval**: The system first searches the FAISS vector store to extract the most semantically relevant text chunks from the uploaded PDF.
- **Context Processing**: These chunks are then passed to the LLM (`gpt-4o-mini` or `gemini-2.5-flash`), which synthesizes the final response based on the provided context.

Because this flow involves multiple round-trips—from the user query to the search node, the tool node, and back to the chat node—the total processing time reflects the necessary complexity of grounding the AI's response in private, uploaded documentation.

![Figure 12: Live Query Latency Breakdown (~8–9s)](images/live_queries_demo_document_grounded_answers_take_8_9s_search_retrieve_llm.png)
_Figure 12: Multi-step query latency overview across vector search, top-$k$ chunk retrieval, context augmentation, and final LLM synthesis._

---

## LangChain/LangSmith Tracing: Visualize Step-by-Step Flow (Chat Node → Tools → Retriever → Answer)

The LangSmith tracing feature provides a visual, step-by-step breakdown of how the RAG-enabled chatbot processes a query. This observability allows inspecting the interaction flow between the various graph components:

- **Chat Node (Entry Point)**: The user's input is first received by the Chat Node. The embedded LLM evaluates the query to determine if external information from the document is necessary to provide an accurate answer.
- **Tool Invocation**: Upon identifying the need for context, the system directs the flow to the Tools Node. Here, the RAG tool is triggered, sending the user's query as an input to the retrieval function.
- **Retriever Execution**: Behind the scenes, the Retriever searches the FAISS vector store for the top-k semantically similar text chunks. These chunks are extracted and returned as context.
- **Final Synthesis**: The retrieved document chunks and original query are passed back to the Chat Node. The LLM then synthesizes this grounding information to generate the final, informed response for the user.

### Step-by-Step LangSmith Observability Walkthrough

![Figure 13: LangSmith Projects Dashboard — Selecting LangGraph RAG Chatbot](images/rag_using_langgraph_langsmith_rag_trace_1.png)
_Figure 13: LangSmith workspace tracing panel listing `LangGraph RAG Chatbot` with recorded execution traces._

![Figure 14: LangSmith Traces Table — Root Graph and Standalone Retriever Runs](images/rag_using_langgraph_langsmith_rag_trace_2.png)
_Figure 14: Traces table showing the full `LangGraph` execution run (`6.68s`) alongside standalone `VectorStoreRetriever` invocations (`0.56s`)._

![Figure 15: Root LangGraph Trace Overview and Execution Waterfall](images/rag_using_langgraph_langsmith_rag_trace_3.png)
_Figure 15: Expanded `LangGraph` root trace (`6.68s`) displaying the complete ReAct waterfall: `chat_node` (1.97s) $\to$ `tools` (0.50s) $\to$ `chat_node` (4.01s)._

![Figure 16: First Chat Node Invocation — Input Query and Tool Request](images/rag_using_langgraph_langsmith_rag_trace_4.png)
_Figure 16: Inspecting `chat_node` (`graph:step:1`, 1.97s) where the agent receives `"Using the pdf notes, explain how to find the ideal value of K in KNN"` and decides to invoke `rag_tool`._

![Figure 17: Initial LLM Call (`ChatGoogleGenerativeAI`) Emitting `rag_tool` Call](images/rag_using_langgraph_langsmith_rag_trace_5.png)
_Figure 17: Inside `chat_node`, `gemini-2.5-flash` (`1.96s`, 170 tokens) generates a structured tool call `rag_tool(query="how to find the ideal value of K in KNN")`._

![Figure 18: Conditional Routing Decision via `tools_condition`](images/rag_using_langgraph_langsmith_rag_trace_6.png)
_Figure 18: `tools_condition` evaluates the AI message's tool call payload and outputs route `"tools"` (`seq:step:3`)._

![Figure 19: `tools` Node Execution (`ToolNode`)](images/rag_using_langgraph_langsmith_rag_trace_7.png)
_Figure 19: The `tools` node (`graph:step:2`, 0.50s) executes `rag_tool` and captures retrieved PDF chunks and metadata._

![Figure 20: `rag_tool` Span — Input Query and Retrieved Context Payload](images/rag_using_langgraph_langsmith_rag_trace_8.png)
_Figure 20: Inspecting `rag_tool` (`0.50s`), showing the incoming query and the structured JSON dictionary containing retrieved `k-Nearest Neighbors` textbook chunks._

![Figure 21: `VectorStoreRetriever` Span — Top-K FAISS Document Objects](images/rag_using_langgraph_langsmith_rag_trace_9.png)
_Figure 21: Drilling into `VectorStoreRetriever` (`0.50s`) reveals the matched `Document` objects returned from FAISS with `page_content` and source `metadata`._

![Figure 22: Second Chat Node Invocation — Grounded Answer Synthesis](images/rag_using_langgraph_langsmith_rag_trace_10.png)
_Figure 22: Execution loops back to `chat_node` (`4.01s`), receiving the full conversation state plus retrieved `rag_tool` context to synthesize the final answer._

![Figure 23: Second LLM Call (`ChatGoogleGenerativeAI`) Processing Augmented Context](images/rag_using_langgraph_langsmith_rag_trace_11.png)
_Figure 23: `gemini-2.5-flash` (`4.00s`, 2.305K tokens) processes the augmented prompt (user question + retrieved chunks) and produces the structured KNN explanation._

![Figure 24: Final `tools_condition` Routing to `END`](images/rag_using_langgraph_langsmith_rag_trace_12.png)
_Figure 24: Final `tools_condition` (`0.00s`) confirms no additional tool calls are required and terminates the ReAct loop._

---

## Integration into Existing Project: New Backend/Frontend Files, ingest_pdf() Function, Minor Stream/Thread Handling

The integration of the RAG (Retrieval-Augmented Generation) feature into the existing multi-utility chatbot project involves creating two new files: a backend file for LangGraph logic and a frontend file for the Streamlit interface.

### Key Integration Components:

- **ingest_pdf() Function**: This core function automates the document processing pipeline by handling PDF loading, text splitting, embedding generation, and vector store initialization.
- **Tool Integration**: The RAG retriever is registered as a tool alongside existing utilities (search, calculator, stock price), allowing the LLM to access document knowledge dynamically.
- **Frontend Enhancements**: The Streamlit sidebar is updated to include a file uploader widget, enabling users to add personal documents for grounded question-answering.
- **System Handling**: The project incorporates minor modifications to stream and thread handling to ensure seamless interaction between the chat interface and the updated LangGraph backend.

---

## Project Architecture & Communication Flow

The upgraded multi-utility chatbot combines **per-thread PDF indexing (FAISS)**, **SQLite conversation persistence**, and **multi-tool ReAct orchestration** behind an interactive Streamlit interface:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            STREAMLIT FRONTEND                               │
│                         (streamlit_frontend_rag.py)                         │
│                                                                             │
│  - Session State & Thread Hydration (`chat_threads`, `chat_titles`, docs)   │
│  - Sidebar PDF Uploader (`st.file_uploader` -> `ingest_pdf(...)`)           │
│  - Token-by-Token Assistant Streaming (`st.write_stream(ai_only_stream())`) │
│  - Live Tool Status Containers (`st.status()`) & Document Metadata Captions │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LANGGRAPH RAG AGENT BACKEND                          │
│                         (langraph_rag_backend.py)                           │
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
│  │                       Unified Bound Tool Registry                     │  │
│  └───────┬───────────────────────────┬───────────────────────────┬───────┘  │
└──────────┼───────────────────────────┼───────────────────────────┼──────────┘
           │                           │                           │
           ▼                           ▼                           ▼
┌──────────────────────┐    ┌──────────────────────┐    ┌─────────────────────┐
│   THREAD RAG STORE   │    │    CALCULATOR TOOL   │    │   EXTERNAL APIS     │
│  (_THREAD_RETRIEVERS)│    │   (@tool calculator) │    │                     │
│                      │    │                      │    │ - DuckDuckGo Search │
│  - PyPDFLoader       │    │  - add / sub         │    │ - Alpha Vantage     │
│  - Text Splitter     │    │  - mul / div         │    │   Stock Price       │
│  - FAISS VectorStore │    │                      │    │   (`GLOBAL_QUOTE`)  │
│  - `rag_tool` (k=4)  │    │                      │    │                     │
└──────────────────────┘    └──────────────────────┘    └─────────────────────┘
```

### End-to-End Request Lifecycle

1. **Document Ingestion (Optional Per-Thread Setup)**:
   - When the user uploads a PDF in the sidebar, `streamlit_frontend_rag.py` sends the raw bytes and active `thread_id` to `ingest_pdf()`.
   - The backend loads the PDF (`PyPDFLoader`), splits it into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`), indexes the chunks in an in-memory `FAISS` vector store, and caches both the `retriever` (`k=4`) and file metadata under `_THREAD_RETRIEVERS[thread_id]` and `_THREAD_METADATA[thread_id]`.
2. **Thread-Aware Reasoning (`chat_node`)**:
   - On every user turn, `chat_node` extracts `thread_id` from `config["configurable"]["thread_id"]` and prepends a `SystemMessage` instructing the LLM to pass `thread_id` whenever calling `rag_tool`.
   - The bound LLM (`gemini-2.5-flash` or `gpt-4o-mini`) autonomously chooses between answering directly, searching the indexed PDF (`rag_tool`), running calculations (`calculator`), searching the web (`DuckDuckGoSearchRun`), or querying live equities (`get_stock_price`).
3. **Tool Execution & State Synthesis (`ToolNode`)**:
   - `tools_condition` routes tool requests to `ToolNode(tools, handle_tool_errors=True)`, executes the chosen tool, wraps results in a `ToolMessage`, and loops back to `chat_node`.
   - The UI displays a live `st.status()` indicator (e.g., `🔧 Using rag_tool …` or `🔧 Using get_stock_price …`), streams final assistant tokens via `st.write_stream()`, and persists every turn inside `chatbot.db` via `SqliteSaver`.

---

## Complete Step-by-Step Code Walkthrough

This project consists of three core code files corresponding to the three-stage plan:

1. **`rag_in_langgraph.ipynb`** — Standalone Jupyter Notebook RAG prototype.
2. **`langraph_rag_backend.py`** — Production backend integrating per-thread PDF ingestion, FAISS RAG, SQLite checkpointing, and multi-utility tools.
3. **`streamlit_frontend_rag.py`** — Interactive Streamlit frontend with PDF upload, dynamic chat titles, real-time token streaming, and live tool status tracking.

---

### Part 1: Standalone RAG Prototype (`rag_in_langgraph.ipynb`)

The Jupyter notebook builds and tests the complete RAG tool pipeline in isolation using `intro-to-ml.pdf`.

#### Step 1: Dependencies, Imports & Environment Initialization

```python
# !pip install langchain langchain-openai langchain-google-genai langchain-huggingface sentence-transformers langchain-community langgraph python-dotenv faiss-cpu pypdf
```

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()
os.environ["LANGSMITH_PROJECT"] = "LangGraph RAG Chatbot"
```

- **Environment & Tracing**: `load_dotenv()` loads credentials (`GOOGLE_API_KEY`, `LANGCHAIN_API_KEY`, etc.), while setting `LANGSMITH_PROJECT` routes all graph runs directly to the **LangGraph RAG Chatbot** dashboard in LangSmith.

#### Step 2: LLM Initialization

```python
# -------------------
# 1. LLM
# -------------------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
```

- Uses explicit `google_api_key` lookup to avoid `DefaultCredentialsError` on Windows while keeping the `ChatOpenAI(model="gpt-4o-mini")` configuration ready to toggle.

#### Step 3: PDF Loading (Page Slicing) & Semantic Text Splitting

```python
loader = PyPDFLoader("intro-to-ml.pdf")
all_docs = loader.load()

# Load KNN pages (pages 34-37 for Iris k-NN + pages 48-58 for k-Nearest Neighbors & finding ideal K)
docs = (
    all_docs[34:37] + all_docs[48:58]
)  # 13 pages, ~30 chunks (stays well under the 100 RPM limit)
```

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
```

- **Rate-Limit Aware Page Slicing**: Loading the entire 392-page textbook (`intro-to-ml.pdf`) splits into **973 chunks**, which exceeds Gemini's free-tier `100 RPM` `embed_content` quota when indexed remotely. By slicing only the relevant KNN pages (`all_docs[34:37] + all_docs[48:58]`), the notebook processes **13 pages (30 chunks)** cleanly in a single batch—matching the pattern introduced in Chapter 15 (`15_LangSmith_Crash_Course`).
- **Context Preservation**: `chunk_overlap=200` maintains semantic continuity across adjacent 1,000-character chunk boundaries.

#### Step 4: Vector Embeddings, FAISS Index & Retriever

```python
# If using OpenAI embeddings
# from langchain_openai import OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# If using local HuggingFace embeddings (no rate limit for full 392-page PDFs)
# from langchain_huggingface import HuggingFaceEmbeddings
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# If using Google Generative AI embeddings
if os.getenv("OPENAI_API_KEY"):
    from langchain_openai import OpenAIEmbeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
else:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=google_api_key)

vector_store = FAISS.from_documents(chunks, embeddings)
```

```python
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k':4})
```

- Converts each chunk into dense vectors using `models/gemini-embedding-001` (or `text-embedding-3-small` if `OPENAI_API_KEY` is configured), indexes them in FAISS, and exposes a similarity retriever returning the top 4 matches (`k=4`).

#### Step 5: Wrapping the Retriever as `@tool`, Graph Assembly & Query Execution

```python
@tool
def rag_tool(query):

    """
    Retrieve relevant information from the pdf document.
    Use this tool when the user asks factual / conceptual questions
    that might be answered from the stored documents.
    """
    result = retriever.invoke(query)

    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        'query': query,
        'context': context,
        'metadata': metadata
    }

tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

tool_node = ToolNode(tools, handle_tool_errors=True)

graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile()
```

```python
result = chatbot.invoke(
    {
        "messages": [
            HumanMessage(
                content=(
                    "Using the pdf notes, explain how to find the ideal value of K in KNN"
                )
            )
        ]
    }
)
print(result['messages'][-1].content)
```

![Figure 25: Compiled Standalone LangGraph RAG StateGraph (`chatbot`)](images/rag_using_langgraph_graph.png)
_Figure 25: Rendered StateGraph topology of the standalone RAG agent illustrating conditional branching from `chat_node` to `tools` (`rag_tool`) and `__end__`._

---

### Part 2: Production Multi-Utility RAG Backend (`langraph_rag_backend.py`)

The backend scales the notebook prototype into a thread-safe, persistent multi-tool engine supporting dynamic PDF uploads per conversation thread.

#### Step 1: Windows `pywin32` Resolution & Environment Configuration

```python
from __future__ import annotations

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

from pathlib import Path
import sqlite3
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

os.environ["LANGSMITH_PROJECT"] = "LangGraph RAG Chatbot"

_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()
```

#### Step 2: Dual LLM & Rate-Limit-Free Embeddings Setup

```python
# -------------------
# 1. LLM
# -------------------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)

# Embeddings
# If using OpenAI
# from langchain_openai import OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# If using Google Generative AI (Note: free tier hits 429 rate limits on large PDFs)
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=google_api_key)
if os.getenv("OPENAI_API_KEY"):
    from langchain_openai import OpenAIEmbeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
else:
    from langchain_huggingface import HuggingFaceEmbeddings
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
```

- **Why Local `HuggingFaceEmbeddings` in the Backend?**: Unlike the notebook—where we can slice 13 pages—a user in the Streamlit UI can upload an entire 392-page (`973` chunk) PDF at any time. Using `sentence-transformers/all-MiniLM-L6-v2` locally with `local_files_only=True` (falling back to HuggingFace download if uncached) embeds full textbooks cleanly with zero API rate-limit errors (`429`).

#### Step 3: Per-Thread PDF Retriever Store & `ingest_pdf()` Pipeline

```python
# -------------------
# 2. PDF retriever store (per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass
```

- **Thread Isolation (`_THREAD_RETRIEVERS`)**: Documents uploaded in one chat thread do not leak into other conversations. Each `thread_id` maintains its own dedicated FAISS index and metadata record.
- **Safe Temporary File Cleanup**: Uploaded bytes are written to a temporary `.pdf` file solely for `PyPDFLoader` parsing and cleaned up deterministically in the `finally` block.

#### Step 4: Multi-Utility Toolset (`search_tool`, `calculator`, `get_stock_price`, `rag_tool`)

```python
# -------------------
# 3. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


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


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "C9PE94QUEW9VWGFM")
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    )
    r = requests.get(url)
    return r.json()


@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


tools = [search_tool, get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)
```

#### Step 5: State Schema, Thread-Aware `chat_node`, SQLite Checkpointer & Helpers

```python
# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For questions about the uploaded PDF, call "
            "the `rag_tool` and include the thread_id "
            f"`{thread_id}`. You can also use the web search, stock price, and "
            "calculator tools when helpful. If no document is available, ask the user "
            "to upload a PDF."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools, handle_tool_errors=True)

# -------------------
# 6. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def get_chat_state(thread_id: str):
    return chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})
```

- **Dynamic `SystemMessage` Injection**: Ensures the LLM always knows the active `thread_id` so `rag_tool` queries the exact FAISS retriever bound to that conversation.
- **Persistent Memory & Helpers**: `SqliteSaver` writes thread checkpoints to `chatbot.db`, while `retrieve_all_threads()`, `get_chat_state()`, `thread_has_document()`, and `thread_document_metadata()` power the frontend sidebar.

---

### Part 3: Interactive PDF & Multi-Tool Frontend (`streamlit_frontend_rag.py`)

#### Step 1: Imports, Utilities & Session Title Hydration

```python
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
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langraph_rag_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
    get_chat_state,
)


# =========================== Utilities ===========================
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


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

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

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]
selected_thread = None
```

#### Step 2: Sidebar PDF Uploader, Indexing Status & Conversation History

```python
# ============================ Sidebar ============================
st.sidebar.title("LangGraph PDF Chatbot")
st.sidebar.markdown(f"**Thread ID:** `{thread_key}`")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f"Using `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)"
    )
else:
    st.sidebar.info("No PDF indexed yet.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` already processed for this chat.")
    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="✅ PDF indexed", state="complete", expanded=False)

st.sidebar.subheader("Past conversations")
if not threads:
    st.sidebar.write("No past conversations yet.")
else:
    for thread_id in threads:
        chat_title = st.session_state["chat_titles"].get(thread_id, "New Chat")
        if st.sidebar.button(chat_title, key=f"side-thread-{thread_id}"):
            selected_thread = thread_id
```

- **Duplicate Ingestion Guard**: Tracks processed filenames inside `st.session_state["ingested_docs"][thread_key]` so Streamlit reruns never re-embed an already-indexed PDF.
- **Human-Readable Thread Titles**: Hydrates `chat_titles` from the first `HumanMessage` (`first_user_msg[:25]`) rather than showing raw UUID strings in the sidebar.

#### Step 3: Streaming Chat Loop, Dynamic Title Renaming & Live Tool Status

```python
# ============================ Main Layout ========================
st.title("Multi Utility Chatbot")

# Chat area
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Ask about your document or use tools")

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

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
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

    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
        )

st.divider()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        temp_messages.append({"role": role, "content": msg.content})
    st.session_state["message_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()
```

---

## Live Demonstration & Visual Walkthrough

Below is the complete end-to-end visual walkthrough of `streamlit_frontend_rag.py` running locally, covering initial chat, full-textbook PDF upload (`intro-to-ml.pdf`), grounded RAG Q&A, and live external tool execution:

### 1. Initial Chatbot Launch (No PDF Indexed)

![Figure 26: Initial Multi Utility Chatbot Interface](images/rag_using_langgraph_streamlit_demo_1.png)
_Figure 26: Initial application startup displaying the generated `Thread ID`, the `No PDF indexed yet.` banner, the 200MB PDF upload dropzone, and `Past conversations` in the sidebar._

---

### 2. Standard Conversational Greeting Before Upload

![Figure 27: Conversational Greeting Before Uploading a PDF](images/rag_using_langgraph_streamlit_demo_2.png)
_Figure 27: The user starts with `"Hi"`, and the agent replies immediately without triggering document retrieval._

---

### 3. Uploading `intro-to-ml.pdf` & Live FAISS Indexing

![Figure 28: Uploading intro-to-ml.pdf and Indexing in Progress](images/rag_using_langgraph_streamlit_demo_3.png)
_Figure 28: Uploading `intro-to-ml.pdf` (`6.7MB`) triggers `ingest_pdf()`, displaying an active `Indexing PDF...` spinner in the sidebar while pages are parsed, split, embedded, and stored in FAISS._

---

### 4. Indexing Completed & Dynamic Sidebar Title Update

![Figure 29: PDF Indexed Status and Dynamic Conversation Title](images/rag_using_langgraph_streamlit_demo_4.png)
_Figure 29: Once FAISS indexing finishes, the sidebar status collapses to `✅ PDF indexed` and the past conversation button dynamically reflects `"Hi"`._

---

### 5. Submitting a Document-Grounded Question

![Figure 30: Prompting a Grounded Question About Decision Trees](images/rag_using_langgraph_streamlit_demo_5.png)
_Figure 30: The user submits `"Explain how to split a node in Decision Tree."` targeting content inside the uploaded textbook._

---

### 6. Live `rag_tool` Execution & Chunk Telemetry Banner

![Figure 31: Active rag_tool Execution and Sidebar Chunk Count](images/rag_using_langgraph_streamlit_demo_6.png)
_Figure 31: The sidebar confirms `Using intro-to-ml.pdf (973 chunks from 392 pages)`, prevents duplicate re-indexing, and displays the active status box `🔧 Using rag_tool …`._

---

### 7. Grounded Response Streaming After Retrieval

![Figure 32: Grounded Explanation Streamed from Retrieved Chunks](images/rag_using_langgraph_streamlit_demo_7.png)
_Figure 32: Upon receiving FAISS chunks, the status container collapses to `✅ Tool finished`, and the LLM streams a structured explanation detailing axis-parallel splits (`x[1] <= 0.0596?`), child node partitioning, and pure leaves._

---

### 8. Completed RAG Response with Source Caption

![Figure 33: Completed Document-Grounded Answer with Metadata Caption](images/rag_using_langgraph_streamlit_demo_8.png)
_Figure 33: Finished response displaying the summary caption `Document indexed: intro-to-ml.pdf (chunks: 973, pages: 392)` underneath the assistant bubble._

---

### 9. Mixing RAG with External Tools (Stock Price Query)

![Figure 34: Asking a Live Stock Market Question in the Same PDF Thread](images/rag_using_langgraph_streamlit_demo_9.png)
_Figure 34: Within the same conversation thread, the user asks `"What is the stock price of Apple?"`, testing multi-utility tool routing._

---

### 10. Autonomous Selection of `get_stock_price` Tool

![Figure 35: Active Non-RAG Tool Execution (get_stock_price)](images/rag_using_langgraph_streamlit_demo_10.png)
_Figure 35: The LLM autonomously bypasses `rag_tool` and invokes `get_stock_price`, updating the status container to `🔧 Using get_stock_price …`._

---

### 11. Completed Multi-Utility Stock Price Response

![Figure 36: Live AAPL Stock Price Returned Alongside Indexed PDF](images/rag_using_langgraph_streamlit_demo_11.png)
_Figure 36: The agent collapses the status container to `✅ Tool finished` and renders the live response: `"The current stock price of Apple (AAPL) is 354.00."`._

---

## Prerequisites & Installation Guide

### 1. Python Environment

Ensure Python 3.10+ (tested and verified on Python 3.14 on Windows) is installed.

### 2. Dependency Installation

Install LangGraph, LangChain integrations (OpenAI, Google GenAI, HuggingFace, Community), FAISS, PDF parsing, and Streamlit:

```bash
pip install langgraph langchain-core langchain-community langchain-google-genai langchain-openai
pip install langchain-huggingface sentence-transformers faiss-cpu pypdf
pip install python-dotenv requests streamlit duckduckgo-search
pip install pywin32
```

### 3. Environment Variables Configuration (`.env`)

Create a `.env` file inside `19_RAG_using_LangGraph/.env`:

```env
GOOGLE_API_KEY='your_google_api_key_here'
GEMINI_API_KEY='your_google_api_key_here'
# OPENAI_API_KEY='your_openai_api_key_here'
ALPHA_VANTAGE_API_KEY='your_alpha_vantage_key_here'
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT='https://api.smith.langchain.com'
LANGCHAIN_API_KEY='your_langsmith_api_key_here'
LANGCHAIN_PROJECT='LangGraph RAG Chatbot'
```

---

## How to Run the Application

### Option 1: Run the Standalone Notebook (`rag_in_langgraph.ipynb`)

1. Open [`rag_in_langgraph.ipynb`](rag_in_langgraph.ipynb) in VS Code or Jupyter Lab.
2. Ensure [`intro-to-ml.pdf`](intro-to-ml.pdf) is in the same directory (`19_RAG_using_LangGraph/`).
3. Execute cells sequentially from top to bottom to slice the KNN pages, index into FAISS, and run the LangGraph query.

### Option 2: Launch the Full Multi-Utility Streamlit App

1. Open a terminal in `19_RAG_using_LangGraph/`:

   ```powershell
   streamlit run streamlit_frontend_rag.py
   ```

2. Navigate to `http://localhost:8501` in your browser:
   - Upload any PDF in the sidebar (e.g., `intro-to-ml.pdf`) and wait for `✅ PDF indexed`.
   - Ask document-grounded questions (e.g., _"Explain how to split a node in Decision Tree."_).
   - Mix in general utilities in the same chat (e.g., _"What is the stock price of Apple?"_, _"Multiply 128 by 42"_).

---

## Troubleshooting & Common Pitfalls

| Issue                                                                     | Root Cause                                                                                   | Solution                                                                                                                                                                                                                                                    |
| :------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `404 models/text-embedding-004 is not found`                              | Deprecated Gemini embedding model ID on API `v1beta`.                                        | Use `models/gemini-embedding-001` when calling `GoogleGenerativeAIEmbeddings`.                                                                                                                                                                              |
| `429 ResourceExhausted` (`embed_content_free_tier_requests`, limit `100`) | Indexing all 392 pages (`973` chunks) exceeds Gemini's free-tier per-minute embedding quota. | In the notebook, slice only target pages (`all_docs[34:37] + all_docs[48:58]`, ~30 chunks). In the backend (`langraph_rag_backend.py`), use local `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) to support arbitrary full PDF uploads with zero rate limits. |
| Offline / Network Error loading `HuggingFaceEmbeddings`                   | `transformers` attempts a remote `HEAD` check on `adapter_config.json` by default.           | Pass `model_kwargs={"local_files_only": True}` first inside a `try/except`, falling back to standard download only if uncached.                                                                                                                             |
| `rag_tool` returns `"No document indexed for this chat"`                  | Missing or mismatched `thread_id` passed by the LLM tool call.                               | Inject the active `thread_id` dynamically in `chat_node` via `SystemMessage` so the LLM always binds `thread_id` to `rag_tool`.                                                                                                                             |
| Duplicate re-indexing on Streamlit reruns                                 | `st.file_uploader` retains the uploaded file object across widget interactions.              | Cache processed filenames in `st.session_state["ingested_docs"][thread_key]` and skip `ingest_pdf()` if already present.                                                                                                                                    |

---

## Summary & Key Takeaways

1. **RAG as an Autonomous Tool**: Instead of hardcoding retrieval before every LLM call, wrapping `retriever.invoke()` inside `@tool` lets LangGraph's ReAct agent decide _when_ document search is needed versus answering directly or calling external APIs.
2. **Thread-Scoped Document Isolation**: Storing FAISS retrievers in `_THREAD_RETRIEVERS[thread_id]` keeps uploaded documents cleanly isolated per chat session while preserving conversation turns in `chatbot.db`.
3. **Practical Embedding Strategy**: Pairing page slicing (for cloud API notebooks) with local `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) in the Streamlit backend prevents API quota exhaustion on large PDFs.
4. **Full Observability**: Setting `LANGCHAIN_TRACING_V2=true` surfaces the exact `chat_node` $\to$ `tools` $\to$ `rag_tool` $\to$ `VectorStoreRetriever` $\to$ `chat_node` span waterfall inside LangSmith.
