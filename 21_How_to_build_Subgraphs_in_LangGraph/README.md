# How to build Subgraphs in LangGraph

## Overview

In this guide, we dive deep into how to build and use subgraphs in LangGraph—a critical concept for designing scalable, modular, and multi-agent GenAI systems. We start by understanding what subgraphs are at a conceptual level and why they become essential as GenAI workflows grow in complexity, breaking large agentic systems down into smaller, independent agents, each represented as a subgraph with its own logic, tools, memory, and state.

This guide covers:

- Why subgraphs are important for multi-agent architectures
- How subgraphs improve modularity, reusability, and maintainability
- LangGraph-specific benefits like failure isolation, state separation, and observability
- The two ways to implement subgraphs in LangGraph:
  - Invoking a subgraph from inside a node (isolated state)
  - Adding a subgraph directly as a node (shared state)

Finally, we walk through a practical coding example where a parent graph generates an answer and a subgraph handles translation, showing both implementation patterns side by side.

If you’re building agentic AI systems, multi-agent workflows, or production-grade GenAI applications with LangGraph, this guide provides a strong foundation for designing cleaner and more scalable architectures.

## What Are Subgraphs?

In LangGraph, a subgraph is a discrete, compiled graph that is embedded and executed as a single node inside another "parent" graph.

Essentially, you take an existing graph structure and replace one of its individual nodes—which might normally represent a simple task like an LLM call or a database retrieval—with another, more complex graph. This allows developers to encapsulate complex logic, tools, memory, and state within a self-contained unit that functions as part of a wider, multi-agent workflow.

![Figure 1: What Are Subgraphs?](images/what_are_subgraphs.png)
_Figure 1: Conceptual diagram of LangGraph subgraphs, where a parent graph invokes independent compiled subgraphs (`Subgraph 1`, `Subgraph 2`) that maintain their own keys alongside parent state._

---

## Why Subgraphs Are Needed in Complex GenAI Workflows

Subgraphs are essential for managing the complexity of modern GenAI applications, allowing developers to decompose large, monolithic agentic systems into smaller, independent, and manageable components. As GenAI applications grow, they often require advanced features like memory, human-in-the-loop (HITL), conditional routing, evaluation, and guardrails, which can make a single graph structure overwhelming and difficult to debug.

![Figure 2: Why Subgraphs Are Needed in Complex GenAI Workflows](images/why_subgraphs_are_needed_in_complex_genai_workflows.png)
_Figure 2: Decomposing an overloaded monolithic graph into modular subgraphs cleanly separates concerns such as tool calls, RAG, conditional routing, retries, memory, HITL, evaluation, and guardrails._

---

## Subgraphs for Multi-Agent Architectures

In multi-agent architectures, subgraphs are a crucial architectural pattern. They allow you to decompose a large, monolithic GenAI system into smaller, independent, and specialized agents.

Each agent can be represented as its own subgraph, encapsulating its specific logic, tools, memory, evaluation, and guardrails, which makes managing complex workflows far more efficient.

![Figure 3: Subgraphs for Multi-Agent Architectures](images/subgraphs_for_multi_agent_architectures.png)
_Figure 3: Multi-agent software engineering workflow where each specialized role (`Backend Team`, `Frontend Team`, `Test`, `Code Review`, `DevOps Team`) can be implemented as an encapsulated subgraph with its own tools, memory, evaluation, and guardrails._

---

## Core Benefits: Modularity, Reusability, Maintainability

Using subgraphs in LangGraph provides three core architectural benefits that help manage complexity in agentic systems:

- **Modularity**: Much like breaking down a large codebase into smaller functions, subgraphs allow you to decompose monolithic workflows into discrete, self-contained modules. This makes complex agentic systems significantly easier to design and organize.
- **Reusability**: Once you define a specific subgraph—such as a dedicated agent for coding tasks or translation (`Coding Agent` or `Translation Agent`)—it can be reused across different parts of your system or in entirely separate workflows and projects. This eliminates redundant logic and promotes consistent behavior.
- **Maintainability**: By isolating logic within subgraphs, you simplify the debugging and maintenance process. If an issue arises, you can pinpoint, isolate, test, and troubleshoot the specific subgraph responsible independently without needing to parse the entire system.

![Figure 4: Core Benefits — Modularity, Reusability, Maintainability](images/core_benefits_modularity_reusability_maintainability.png)
_Figure 4: Architectural pillars of subgraph design: decomposing monolithic graphs into modules, reusing specialized agents across multiple workflows, and isolating debugging/testing/maintenance._

---

## LangGraph-Specific Benefits of Subgraphs

Beyond general modularity, using subgraphs in LangGraph provides three key technical advantages specifically designed for agentic workflows:

- **Failure Isolation**: LangGraph is architected so that if a single subgraph encounters an error or fails, the entire parent graph does not necessarily crash. This ensures that a localized issue in one specialized agent doesn't bring down your entire GenAI system.
- **State Separation**: Each graph in LangGraph maintains its own state. By using subgraphs, you can define independent states for different agents, preventing state keys from overlapping, corrupting data, or causing unnecessary interference across different parts of the agentic system—a common problem in monolithic architectures.
- **Observability**: Subgraphs enable granular tracing across your workflows. LangGraph allows you to monitor and trace individual subgraphs, making it possible to track metrics like token usage and latency at the agent level rather than just the global level.

![Figure 5: LangGraph-Specific Benefits of Subgraphs](images/langgraph_specific_benefits_of_subgraphs.png)
_Figure 5: LangGraph runtime advantages—preventing localized subgraph errors from crashing sibling subgraphs, keeping `State A` and `State B` isolated, and tracking per-subgraph token usage and latency._

---

## Ways to Implement Subgraphs in LangGraph (Isolated vs. Shared State)

In LangGraph, there are two primary mechanisms for implementing subgraphs, primarily differentiated by how the parent graph and the child subgraph handle data and state communication:

### 1. Invoking a Subgraph from a Node (Isolated State)

- **Mechanism**: You build the parent and child graphs separately and call/invoke the compiled subgraph from within a node of the parent graph.
- **State Management**: This approach maintains separate, isolated states for both the parent graph and the subgraph. They operate as independent entities that do not share state keys.

### 2. Adding a Subgraph as a Node (Shared State)

- **Mechanism**: You add the compiled subgraph directly as a node within the parent graph's structure.
- **State Management**: This approach utilizes a shared state, where the subgraph can read from and write to the same shared state keys as the parent graph, allowing for direct interaction and a more unified data flow.

![Figure 6: Ways to Implement Subgraphs in LangGraph — Isolated vs. Shared State](images/ways_to_implement_subgraphs_in_langgraph_isolated_vs_shared_state.png)
_Figure 6: Architectural comparison between invoking a subgraph from inside a node (`Parent State != Subgraph State`) versus adding a compiled subgraph directly as a node (`Shared State`)._

---

## Practical Example: Translation Workflow with Subgraphs

A practical translation workflow demonstrates subgraphs in LangGraph. In this use case, a user asks a question, a parent graph generates an English answer, and a subgraph handles translating that answer into Hindi.

Key steps in the workflow:

1. **Define the Subgraph**: The subgraph is created specifically to take English text input and return a Hindi translation as output.
2. **Define the Parent Graph**: The parent graph consists of two main nodes: one to generate the English answer and another to invoke the translation subgraph.
3. **Execution**: The parent graph is invoked with a user question, orchestrating the generation and translation tasks to produce both English and Hindi versions as the final output.

![Figure 7: Practical Example — Translation Workflow with Subgraphs](images/practical_example_translation_workflow_with_subgraphs.png)
_Figure 7: End-to-end bilingual translation pipeline: Parent Graph generates the English response, delegates translation to the Subgraph, and returns both English and Hindi answers._

---

## Best Practices, Persistence, and Observability

Important advanced practices for managing subgraphs in LangGraph include:

- **Persistence**: To enable persistence (state saving) across your subgraphs, you simply need to provide a checkpointer to the parent graph. LangGraph will then automatically handle persistence for the child subgraphs as well.
- **Streaming**: You can stream the output generated by your subgraphs, allowing you to see results in real time as they are produced.
- **Observability**: LangGraph allows you to inspect and view the state of your subgraphs at any point during execution, which is crucial for monitoring and debugging complex multi-agent systems.

For further details, consult the official LangGraph documentation to explore these features in depth.

![Figure 8: Best Practices, Persistence, and Observability](images/best_practices_persistence_and_observability.png)
_Figure 8: Advanced subgraph capabilities in LangGraph: automatic child persistence via parent checkpointer, real-time subgraph output streaming, and granular state/trace inspection._

---

## Complete Step-by-Step Code Walkthrough

This chapter implements the exact same bilingual Q&A translation pipeline across two progressive Jupyter notebooks so you can compare both subgraph state-sharing architectures side by side:

1. **`subgraph_isolated_in_langgraph.ipynb`** — Defines a completely separate `SubState` schema for the translation subgraph and invokes it from inside a parent wrapper node (`translate_answer`).
2. **`subgraph_shared_in_langgraph.ipynb`** — Uses one shared `ParentState` schema for both graphs and registers the compiled `subgraph` directly inside `parent_builder.add_node("translate", subgraph)`.

Both implementations compile into the same high-level parent topology (`START -> answer -> translate -> END`).

---

### Part 1: Isolated-State Subgraph (`subgraph_isolated_in_langgraph.ipynb`)

When a subgraph needs its **own private input/output schema** (for example, a reusable translation agent built by another team with generic keys like `input_text` and `translated_text`), you invoke the compiled subgraph from inside a standard parent node that translates between `ParentState` and `SubState`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                ISOLATED-STATE SUBGRAPH ARCHITECTURE                         │
└─────────────────────────────────────────────────────────────────────────────┘

  Parent Graph (ParentState: question, answer_eng, answer_hin)
    │
    ▼  START ──► answer (generate_answer via parent_llm) ──► writes answer_eng
    │
    ▼  translate (translate_answer wrapper node)
         │  maps state['answer_eng'] ──► {'input_text': ...}
         ▼
       ┌─────────────────────────────────────────────────────────────┐
       │  Child Subgraph (SubState: input_text, translated_text)     │
       │    START ──► translate_text (subgraph_llm) ──► END          │
       └─────────────────────────────────────────────────────────────┘
         │  maps result['translated_text'] ──► {'answer_hin': ...}
         ▼
       END (ParentState contains question, answer_eng, answer_hin)
```

#### Step 1: Imports, `.env` Loading & LangSmith Setup

```python
import os

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGSMITH_PROJECT"] = "LangGraph Subgraph(Isolated) Chatbot"
```

- `load_dotenv()` loads environment variables from `.env` (including `GEMINI_API_KEY` / `GOOGLE_API_KEY` and LangSmith tracing credentials).
- `LANGSMITH_PROJECT` groups all isolated-subgraph runs cleanly inside `"LangGraph Subgraph(Isolated) Chatbot"` in LangSmith.

#### Step 2: Defining the Independent Subgraph (`SubState` & `translate_text`)

Notice that the child graph defines its own minimal `SubState` schema with zero knowledge of `ParentState` (`question`, `answer_eng`, `answer_hin`):

```python
class SubState(TypedDict):
    input_text: str
    translated_text: str


# If using ChatOpenAI
# subgraph_llm = ChatOpenAI(model="gpt-4o")

# If using ChatGoogleGenerativeAI
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
subgraph_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)


def translate_text(state: SubState):
    prompt = f"""
Translate the following text to Hindi.
Keep it natural and clear. Do not add extra content.

Text:
{state["input_text"]}
""".strip()

    translated_text = subgraph_llm.invoke(prompt).content

    return {"translated_text": translated_text}


subgraph_builder = StateGraph(SubState)
subgraph_builder.add_node("translate_text", translate_text)
subgraph_builder.add_edge(START, "translate_text")
subgraph_builder.add_edge("translate_text", END)

subgraph = subgraph_builder.compile()
```

- Passing `google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")` ensures `ChatGoogleGenerativeAI` authenticates reliably with either key name instead of falling back to Google Cloud Application Default Credentials (ADC).
- `subgraph` is compiled cleanly as a standalone graph (`START -> translate_text -> END`) that accepts `{"input_text": ...}` and returns `{"translated_text": ...}`.

#### Step 3: Defining `ParentState`, Wrapper Node & Compiling the Parent Graph

Because `ParentState` and `SubState` use completely different field names, the parent graph registers a wrapper function `translate_answer(state: ParentState)` that acts as an adapter:

```python
class ParentState(TypedDict):
    question: str
    answer_eng: str
    answer_hin: str


# If using ChatOpenAI
# parent_llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
parent_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)


def generate_answer(state: ParentState):
    answer = parent_llm.invoke(
        f"You are a helpful assistant. Answer clearly.\n\nQuestion: {state['question']}"
    ).content
    return {"answer_eng": answer}


def translate_answer(state: ParentState):
    # Call the compiled subgraph with mapped SubState input
    result = subgraph.invoke({"input_text": state["answer_eng"]})
    return {"answer_hin": result["translated_text"]}


parent_builder = StateGraph(ParentState)
parent_builder.add_node("answer", generate_answer)
parent_builder.add_node("translate", translate_answer)

parent_builder.add_edge(START, "answer")
parent_builder.add_edge("answer", "translate")
parent_builder.add_edge("translate", END)

graph = parent_builder.compile()
graph
```

![Figure 9: Compiled Isolated-State Parent Graph Visualization](images/subgraphs_in_langgraph_isolated_graph.png)
_Figure 9: Compiled graph rendered inside `subgraph_isolated_in_langgraph.ipynb`: `__start__` $\to$ `answer` (`generate_answer`) $\to$ `translate` (`translate_answer` wrapper invoking `subgraph`) $\to$ `__end__`._

#### Step 4: Invoking the Parent Graph

```python
graph.invoke({"question": "What is Quantum Physics"})
```

1. `generate_answer` calls `parent_llm` (`gemini-2.5-flash`) with `"What is Quantum Physics"` and writes the detailed Markdown explanation to `answer_eng`.
2. `translate_answer` reads `state["answer_eng"]`, invokes `subgraph.invoke({"input_text": ...})`, and maps `result["translated_text"]` back to `answer_hin`.
3. The final returned state contains `question`, `answer_eng`, and `answer_hin`, while `SubState` (`input_text`, `translated_text`) remains completely encapsulated inside `subgraph`.

#### LangSmith Observability Traces (`LangGraph Subgraph(Isolated) Chatbot`)

![Figure 10: LangSmith All Agents List Showing `LangGraph Subgraph(Isolated) Chatbot`](images/subgraphs_in_langgraph_langsmith_isolated_trace_1.png)
_Figure 10: LangSmith Tracing projects list showing `LangGraph Subgraph(Isolated) Chatbot` active with its recorded trace._

![Figure 11: Tracing Run Table for `"What is Quantum Physics"` (Isolated State)](images/subgraphs_in_langgraph_langsmith_isolated_trace_2.png)
_Figure 11: Root `LangGraph` trace for `"What is Quantum Physics"` completing in `7.33s` with `success` status._

![Figure 12: Full Trace Waterfall — Parent Nodes & Nested `LangGraph` Subgraph Span](images/subgraphs_in_langgraph_langsmith_isolated_trace_3.png)
_Figure 12: Execution waterfall (`7.33s` total): `answer` (`3.77s`, `ChatGoogleGenerativeAI` `3.03s` / `629` tokens) followed by `translate` (`3.48s`), which spawns a nested child `LangGraph` run (`3.48s`) $\to$ `translate_text` $\to$ `ChatGoogleGenerativeAI` (`3.47s` / `1.524K` tokens)._

![Figure 13: Inspecting the `answer` Node Span (Isolated State)](images/subgraphs_in_langgraph_langsmith_isolated_trace_4.png)
_Figure 13: Inspecting `answer` (`3.77s`): receives `Input: {question: "What is Quantum Physics"}` and produces the structured English explanation in `answer_eng`._

![Figure 14: Inspecting the `translate` Wrapper Node Span (Isolated State)](images/subgraphs_in_langgraph_langsmith_isolated_trace_5.png)
_Figure 14: Inspecting `translate` (`3.48s`): notice the wrapper node receives `{answer_eng, question}` and explicitly returns only `{answer_hin}` mapped back from the isolated `SubState` call (`result['translated_text']`)._

---

### Part 2: Shared-State Subgraph (`subgraph_shared_in_langgraph.ipynb`)

When both parent and child workflows operate over the **same domain state keys**, you can eliminate the wrapper node entirely by building `subgraph_builder = StateGraph(ParentState)` and registering the compiled `subgraph` directly as a parent node via `parent_builder.add_node("translate", subgraph)`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                 SHARED-STATE SUBGRAPH ARCHITECTURE                          │
└─────────────────────────────────────────────────────────────────────────────┘

  Shared State Schema (ParentState: question, answer_eng, answer_hin)
    │
    ▼  START ──► answer (generate_answer via parent_llm) ──► updates answer_eng
    │
    ▼  translate (compiled subgraph added directly via add_node("translate", subgraph))
       ┌─────────────────────────────────────────────────────────────┐
       │  Subgraph built with StateGraph(ParentState)                │
       │    START ──► translate_text (reads answer_eng directly)     │
       │          ──► returns {'answer_hin': translated_text} ──► END│
       └─────────────────────────────────────────────────────────────┘
    │
    ▼  END (ParentState contains question, answer_eng, answer_hin)
```

#### Step 1: Imports, `.env` Setup, Shared `ParentState` & Dual LLMs

```python
import os

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGSMITH_PROJECT"] = "LangGraph Subgraph (Shared) Chatbot"


class ParentState(TypedDict):
    question: str
    answer_eng: str
    answer_hin: str


# If using ChatOpenAI
# parent_llm = ChatOpenAI(model="gpt-4o-mini")
# subgraph_llm = ChatOpenAI(model="gpt-4o")

# If using ChatGoogleGenerativeAI
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
parent_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
subgraph_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
```

Notice there is no `SubState` class here—`ParentState` itself is passed to both `StateGraph(ParentState)` builders.

#### Step 2: Defining & Compiling the Subgraph Directly on `ParentState`

Because the subgraph uses `ParentState`, `translate_text` reads `state["answer_eng"]` directly and writes directly to `{'answer_hin': translated_text}`:

```python
def translate_text(state: ParentState):
    prompt = f"""
Translate the following text to Hindi.
Keep it natural and clear. Do not add extra content.

Text:
{state["answer_eng"]}
""".strip()

    translated_text = subgraph_llm.invoke(prompt).content

    return {"answer_hin": translated_text}


subgraph_builder = StateGraph(ParentState)
subgraph_builder.add_node("translate_text", translate_text)
subgraph_builder.add_edge(START, "translate_text")
subgraph_builder.add_edge("translate_text", END)

subgraph = subgraph_builder.compile()
```

#### Step 3: Adding the Compiled Subgraph Directly as a Parent Node & Running

Instead of writing a `translate_answer` wrapper function, `parent_builder.add_node("translate", subgraph)` attaches the compiled `subgraph` straight into the parent graph:

```python
def generate_answer(state: ParentState):
    answer = parent_llm.invoke(
        f"You are a helpful assistant. Answer clearly.\n\nQuestion: {state['question']}"
    ).content
    return {"answer_eng": answer}


parent_builder = StateGraph(ParentState)
parent_builder.add_node("answer", generate_answer)
parent_builder.add_node("translate", subgraph)

parent_builder.add_edge(START, "answer")
parent_builder.add_edge("answer", "translate")
parent_builder.add_edge("translate", END)

graph = parent_builder.compile()
graph.invoke({"question": "What is Quantum Physics"})
```

![Figure 15: Compiled Shared-State Parent Graph Visualization](images/subgraphs_in_langgraph_shared_graph.png)
_Figure 15: Compiled graph rendered inside `subgraph_shared_in_langgraph.ipynb`: `__start__` $\to$ `answer` (`generate_answer`) $\to$ `translate` (direct compiled `subgraph` node) $\to$ `__end__`._

#### LangSmith Observability Traces (`LangGraph Subgraph (Shared) Chatbot`)

![Figure 16: LangSmith All Agents List Showing Both Subgraph Projects](images/subgraphs_in_langgraph_langsmith_shared_trace_1.png)
_Figure 16: LangSmith Tracing projects list showing `LangGraph Subgraph (Shared) Chatbot` (`1` trace) alongside `LangGraph Subgraph(Isolated) Chatbot` (`1` trace)._

![Figure 17: Tracing Run Table for `"What is Quantum Physics"` (Shared State)](images/subgraphs_in_langgraph_langsmith_shared_trace_2.png)
_Figure 17: Root `LangGraph` trace for `"What is Quantum Physics"` completing in `6.00s` with `success` status._

![Figure 18: Full Trace Waterfall — Parent Graph & Embedded Shared-State Subgraph](images/subgraphs_in_langgraph_langsmith_shared_trace_3.png)
_Figure 18: Execution waterfall (`6.00s` total): `answer` (`2.62s`, `ChatGoogleGenerativeAI` `2.52s` / `659` tokens) followed by `translate` (`3.29s`) $\to$ nested `LangGraph` (`3.29s`) $\to$ `translate_text` (`3.29s`) $\to$ `ChatGoogleGenerativeAI` (`3.29s` / `1.586K` tokens)._

![Figure 19: Inspecting `answer` (`graph:step:1`) in Shared State](images/subgraphs_in_langgraph_langsmith_shared_trace_4.png)
_Figure 19: Inspecting `answer` (`graph:step:1`, `2.62s`): takes `{question: "What is Quantum Physics"}` and writes `answer_eng` directly into `ParentState`._

![Figure 20: Inspecting `translate` (`graph:step:2`) in Shared State](images/subgraphs_in_langgraph_langsmith_shared_trace_5.png)
_Figure 20: Inspecting `translate` (`graph:step:2`, `3.29s`): unlike the isolated wrapper node (Figure 14), adding `subgraph` directly passes `{answer_eng, question}` into the subgraph and outputs the full merged `ParentState` (`answer_eng`, `answer_hin`, `question`)._

---

## Comparison: Isolated-State vs. Shared-State Subgraphs

| Dimension                  | Isolated State (`subgraph_isolated_in_langgraph.ipynb`)       | Shared State (`subgraph_shared_in_langgraph.ipynb`)                        |
| :------------------------- | :------------------------------------------------------------ | :------------------------------------------------------------------------- |
| **State Schema**           | Separate `SubState` (`input_text`, `translated_text`)         | Shared `ParentState` (`question`, `answer_eng`, `answer_hin`)              |
| **Parent Registration**    | Wrapper node (`translate_answer`) calling `subgraph.invoke()` | Direct node registration: `parent_builder.add_node("translate", subgraph)` |
| **State Key Visibility**   | Child only sees explicitly mapped keys (`input_text`)         | Child reads and writes shared `ParentState` keys directly                  |
| **Wrapper / Adapter Code** | Required to map inputs in and outputs out                     | Zero wrapper boilerplate needed                                            |
| **Subgraph Reusability**   | High—works across projects with completely different schemas  | Coupled to parent graphs sharing the expected state keys                   |

---

## Prerequisites & Installation Guide

### 1. Python Environment

Ensure Python 3.10+ is installed (verified on Python 3.14 on Windows).

### 2. Dependency Installation

```bash
pip install langgraph langchain-core langchain-google-genai langchain-openai
pip install python-dotenv typing-extensions
```

### 3. Environment Variables Configuration (`.env`)

Configure a `.env` file in the workspace root (`LangGraph/.env`) or inside `21_How_to_build_Subgraphs_in_LangGraph/.env`:

```env
GOOGLE_API_KEY='your_google_api_key_here'
GEMINI_API_KEY='your_google_api_key_here'
# OPENAI_API_KEY='your_openai_api_key_here'

# Optional: LangSmith Observability
LANGCHAIN_TRACING_V2='true'
LANGCHAIN_API_KEY='your_langsmith_api_key_here'
```

---

## How to Run the Notebooks

1. Open either [`subgraph_isolated_in_langgraph.ipynb`](subgraph_isolated_in_langgraph.ipynb) or [`subgraph_shared_in_langgraph.ipynb`](subgraph_shared_in_langgraph.ipynb) in VS Code or Jupyter.
2. Select your Python environment (`Python 3`) and **Run All** cells sequentially from Cell 1.
3. Try swapping the prompt in the final cell (`graph.invoke({'question': 'What is Quantum Physics'})`) with other science or AI questions (e.g., `'What is Quantum Computing in simple terms?'` or `'What is Retrieval-Augmented Generation (RAG) in AI?'`) to observe both English generation and Hindi translation traces in LangSmith.

---

## Troubleshooting & Common Pitfalls

| Issue                                                | Root Cause                                                                                                  | Solution                                                                                                                     |
| :--------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| `DefaultCredentialsError` when initializing Gemini   | `.env` defines `GEMINI_API_KEY` instead of `GOOGLE_API_KEY`, so `ChatGoogleGenerativeAI` falls back to ADC. | Read `google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")` and pass `google_api_key=google_api_key`. |
| `NameError: name 'os' is not defined`                | Setting `os.environ["LANGSMITH_PROJECT"]` or calling `os.getenv(...)` before importing `os`.                | Include `import os` in the imports cell (Cell 1) and restart/re-run from the top.                                            |
| `KeyError` inside a shared-state subgraph node       | Subgraph `TypedDict` keys do not match the parent graph's state keys.                                       | Ensure both builders use matching key names in shared mode, or switch to an isolated `SubState` + wrapper function.          |
| Stale code runs in VS Code after external file edits | An already-open notebook tab overwrites disk edits when saving or executing an old cell buffer.             | Close and reopen the notebook tab (or run **File: Revert File**), then restart the kernel and run from Cell 1.               |
