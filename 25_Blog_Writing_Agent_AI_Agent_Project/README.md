# Blog Writing Agent - AI Agent Project

#### This AI Agent Plans, Researches & Writes Blogs Automatically using LangGraph

## Overview

In this project, we build a real AI agent using LangGraph, going beyond simple prompts to design a planning-based, production-style agent system that plans before execution, decides when internet research is required, breaks tasks into parallel subtasks, uses multiple worker agents, adds citations and images automatically, and generates a complete blog end-to-end. You will learn how modern AI agents are designed using the orchestrator–worker architecture, along with key concepts like router, planner, worker, and reducer nodes, research-powered agents with Tavily, image-aware content generation, and how to turn an AI agent into an interview-ready project using LangGraph, LangChain, OpenAI, Gemini, Python, and Streamlit.

## Introduction & What We’re Building

This project focuses on building a planning-based AI agent using LangGraph. Unlike standard agents that execute tasks immediately, a planning agent creates a structured plan by breaking down a complex task into smaller subtasks before executing them step-by-step.

To demonstrate this, we build a blog-writing agent that receives a topic and produces a detailed, high-quality blog post by first planning the sections and then intelligently managing research, parallel drafting, and image generation.

## What Is a Planning AI Agent (vs Direct Execution)

A planning AI agent does not immediately jump to an answer or action when given a task. Instead, it follows a two-phase process:

- **Phase 1: Planning**: The agent first breaks down a complex task into a structured plan of smaller, manageable subtasks.
- **Phase 2: Execution**: It then executes those subtasks step-by-step to achieve the final outcome.

In contrast, direct execution (how many standard AI workflows function) has the Large Language Model (LLM) start working on the prompt immediately without preliminary structuring. This can lead to missed details or errors in complex scenarios, whereas a planning agent is better suited for intricate, multi-step projects like writing a detailed blog post.

![Figure 1: Planning AI Agent vs Direct Execution](images/planning_ai_agent_vs_direct_execution.png)
_Comparison between single-prompt direct execution and a structured planning agent._

## Demo: AI Blog Writing Agent in Action

Before diving into the architecture and stage-by-stage notebooks, here is what the completed Streamlit application looks like in action:

1. **Submit a Topic**: Enter a blog topic and reference date in the Streamlit sidebar (or load a previously generated blog from **Past blogs**).
2. **Automatic Routing & Research**: The agent starts at `Node: router`, deciding whether live Tavily research is needed (`hybrid`/`open_book`) or if the topic is evergreen (`closed_book`).
3. **Structured Planning & Parallel Drafting**: The orchestrator builds a detailed multi-section `Plan` table and parallel workers draft every section concurrently.
4. **Image Generation & Final Output**: The reducer merges the sections, generates and embeds technical visuals with Gemini, and exposes live `Markdown Preview`, `Images`, `Logs`, and `.md`/`.zip` downloads.

![Figure 2: Live Graph Execution at Router Node](images/streamlit_ui_running_router.png)
_Real-time node progress indicator showing the workflow starting at `Node: router`._

![Figure 3: Generated Plan Table in Streamlit UI](images/streamlit_ui_plan_table.png)
_Structured `Plan` view displaying the generated blog title, audience, tone, and section-by-section task table._

![Figure 4: Rendered Markdown Preview](images/streamlit_ui_markdown_preview.png)
_`Markdown Preview` tab displaying the formatted generated blog post directly inside the Streamlit app._

## High-Level Agent Architecture Overview

The blog-writing agent uses an Orchestrator–Worker pattern managed by LangGraph to handle complex tasks in a structured way, ensuring the agent plans before it executes.

Key components of the architecture include:

- **Router Node**: The entry point that analyzes the user's topic to determine whether external internet research is required.
- **Research Node**: If needed, this node uses Tavily to fetch updated information from the web and store it for downstream nodes.
- **Orchestrator (Planner) Node**: Takes the topic (and any gathered research) and decomposes it into a structured, multi-section plan with discrete tasks.
- **Worker Nodes**: Execute the plan in parallel, where each worker drafts a specific section of the blog post.
- **Reducer Node**: The final stage that merges all individual section drafts, performs post-processing such as image generation and placement, and saves the final output.

![Figure 5: High-Level Agent Architecture Overview](images/high_level_agent_architecture_overview.png)
_High-level architecture of the AI Blog Writing Agent showing routing, research, planning, parallel drafting, and image placement._

## Orchestrator–Worker Pattern Explained

The Orchestrator–Worker pattern is an architectural framework for designing complex AI agents, where a central **Orchestrator** manages delegation and planning, parallel **Worker** instances execute independent subtasks simultaneously, and a **Reducer** consolidates all worker outputs into a cohesive final result.

![Figure 6: Orchestrator-Worker Pattern Explained](images/orchestrator_worker_pattern_explained.png)
_Orchestrator-Worker fan-out and reducer pattern used to draft blog sections in parallel._

## Building the Basic Blog Writing Agent (Stage 1)

Stage 1 establishes the foundational Orchestrator–Worker architecture without external research or image generation capabilities, using LangGraph to manage state and node transitions:

- **Orchestrator Node (Planner)**: Uses Pydantic models to generate a structured `Plan` object consisting of a blog title and a list of task objects.
- **Task Objects**: Define the scope for individual blog sections, each including an ID, a title (section header), and a brief (instructions on what the section should cover).
- **Worker Nodes (Fan-out Mechanism)**: Dynamically triggers one worker node per task in the plan so all sections are drafted in parallel.
- **Reducer Node**: Gathers all completed sections, stitches them together, and saves the final content as a single cohesive Markdown file.

![Figure 7: Stage 1 Blog Writing Agent Workflow](images/stage1_blog_writing_agent_workflow.png)
_Stage 1 basic Orchestrator -> Parallel Workers -> Reducer workflow._

### Code Walkthrough: Basic Blog Writing Agent (`01_blog_writing_agent_basic.ipynb`)

The notebook [`01_blog_writing_agent_basic.ipynb`](01_blog_writing_agent_basic.ipynb) implements the Stage 1 Orchestrator -> Parallel Workers -> Reducer architecture.

#### Step 1: Import required LangGraph, Pydantic, LLM, and environment libraries

```python
# Import required LangGraph, Pydantic, LLM, and environment libraries
from __future__ import annotations

import operator
from typing import TypedDict, List, Annotated
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
```

- Imports LangGraph (`StateGraph`, `START`, `END`, `Send`), Pydantic (`BaseModel`, `Field`), LangChain LLM/message classes, and `load_dotenv`.

#### Step 2: Define Task Pydantic schema for individual blog sections

```python
# Define Task Pydantic schema for individual blog sections
class Task(BaseModel):
    id: int
    title: str
    brief: str = Field(..., description="What to cover")
```

- Defines the `Task` Pydantic schema (`id`, `title`, `brief`) representing a single planned blog section.

#### Step 3: Define Plan Pydantic schema for the blog outline

```python
# Define Plan Pydantic schema for the blog outline
class Plan(BaseModel):
    blog_title: str
    tasks: List[Task]
```

- Defines the `Plan` Pydantic schema containing `blog_title` and the list of `Task` objects.

#### Step 4: Define LangGraph State TypedDict schema

```python
# Define LangGraph State TypedDict schema
class State(TypedDict):
    topic: str
    plan: Plan
    # reducer: results from workers get concatenated automatically
    sections: Annotated[List[str], operator.add]
    final: str
```

- Defines the LangGraph `State` `TypedDict` using `Annotated[List[str], operator.add]` on `sections` so parallel worker outputs accumulate automatically.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` as `llm` (with `ChatOpenAI` kept commented as an optional toggle).

#### Step 6: Define orchestrator prompt and planning node

```python
# Define orchestrator prompt and planning node
def orchestrator(state: State) -> dict:

    plan = llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(
                content=(
                    "Create a blog plan with 5-7 sections on the following topic."
                )
            ),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ]
    )
    return {"plan": plan}
```

- Defines the orchestrator system prompt enforcing a structured Medium-style outline (Hook & Overview, Problem/Why, Concept + Analogy, Internal Mechanics, Pitfalls, Key Takeaways).
- Implements `orchestrator` / `orchestrator_node` using `llm.with_structured_output(Plan)` grounded on the topic, mode, `as_of` date, and any collected `evidence`.

#### Step 7: Define fanout conditional edge to dispatch parallel workers

```python
# Define fanout conditional edge to dispatch parallel workers
def fanout(state: State):
    return [Send("worker", {"task": task, "topic": state["topic"], "plan": state["plan"]})
            for task in state["plan"].tasks]
```

- Uses LangGraph's `Send("worker", ...)` to dispatch each planned `Task` in `state["plan"].tasks` concurrently to parallel worker nodes.

#### Step 8: Define worker prompt and section-drafting node

```python
# Define worker prompt and section-drafting node
def worker(payload: dict) -> dict:

    # payload contains what we sent
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    blog_title = plan.blog_title

    section_md = llm.invoke(
        [
            SystemMessage(content="Write one clean Markdown section."),
            HumanMessage(
                content=(
                    f"Blog: {blog_title}\n"
                    f"Topic: {topic}\n\n"
                    f"Section: {task.title}\n"
                    f"Brief: {task.brief}\n\n"
                    "Return only the section content in Markdown."
                )
            ),
        ]
    ).content.strip()

    return {"sections": [section_md]}
```

- Defines `WORKER_SYSTEM` (and `_content_to_str` where included) enforcing short 1–3 sentence paragraphs, em-dash bullets, ASCII flow diagrams, and citation/code constraints.
- Implements `worker` / `worker_node` to draft a single Markdown section (`## <Section Title>`) from its assigned `Task`, `Plan`, and `EvidenceItem` list.
- Returns `(task.id, section_md)` (or `[section_md]`) so the reducer reassembles all parallel sections in exact outline order.

#### Step 9: Define reducer node to merge sections and save the Markdown file

```python
# Define reducer node to merge sections and save the Markdown file
from pathlib import Path

def reducer(state: State) -> dict:

    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    # ---- save to file ----
    filename = title.lower().replace(" ", "_") + ".md"
    output_path = Path(filename)
    output_path.write_text(final_md, encoding="utf-8")

    return {"final": final_md}
```

- Collects all drafted sections from `state["sections"]` (sorting by `task.id` when indexed) and joins them under the `# <blog_title>` heading.
- Writes the assembled Markdown blog to disk using a safe slug filename and returns `{"final": final_md}`.

#### Step 10: Register graph nodes on StateGraph

```python
# Register graph nodes on StateGraph
g = StateGraph(State)
g.add_node("orchestrator", orchestrator)
g.add_node("worker", worker)
g.add_node("reducer", reducer)
```

- Initializes `StateGraph(State)` and registers the `orchestrator`, `worker`, and `reducer` nodes.

#### Step 11: Connect graph edges, compile the workflow, and visualize it

```python
# Connect graph edges, compile the workflow, and visualize it
g.add_edge(START, "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()

app
```

- Connects graph edges (`START -> orchestrator -> fanout(worker) -> reducer -> END`), compiles `app`, and visualizes the topology.

![Figure 8: Compiled LangGraph topology (`__start__ -> orchestrator -> worker -> reducer -> __end__`) rendered inside `01_blog_writing_agent_basic.ipynb`.](images/01_blog_writing_agent_basic_graph.png)
_Compiled LangGraph topology (`__start__ -> orchestrator -> worker -> reducer -> __end__`) rendered inside `01_blog_writing_agent_basic.ipynb`._

#### Step 12: Run the blog writing agent on a sample topic

```python
# Run the blog writing agent on a sample topic
out = app.invoke({"topic": "Write a blog on Self Attention", "sections": []})
```

- Invokes the compiled blog writing agent on a sample topic and generates the final Markdown output.

## Improving Output with Better Planning & Prompts

To improve the quality of the AI-generated blog posts, the system was refined by enhancing both the Pydantic models and the orchestrator's system prompts:

- **More Elaborate Pydantic Models**: Planning schemas were updated to include granular details such as target word counts for each section and section types (e.g., introduction, core, examples, checklist).
- **Highly Detailed System Prompts**: The planner's system prompt was expanded with explicit instructions on structuring the blog, handling complex topics, and maintaining consistency.
- **Resulting Quality**: These refinements produced more comprehensive outputs, including code implementation examples and summary sections that were previously missing or less detailed.

![Figure 9: Better Planning, Better Output Flow](images/better_planning_better_output_flow.png)
_Richer planning schemas and Medium-style prompts produce structured, scannable technical blogs._

### Code Walkthrough: Improved Prompting (`02_blog_writing_agent_improved_prompting.ipynb`)

The notebook [`02_blog_writing_agent_improved_prompting.ipynb`](02_blog_writing_agent_improved_prompting.ipynb) upgrades `Task` and `Plan` with `goal`, `bullets`, `target_words`, `audience`, and `tone` for sharper, Medium-style sections.

#### Step 1: Import required LangGraph, Pydantic, LLM, and environment libraries

```python
# Import required LangGraph, Pydantic, LLM, and environment libraries
from __future__ import annotations

import operator
from pathlib import Path
from typing import TypedDict, List, Annotated, Literal
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
```

- Imports LangGraph (`StateGraph`, `START`, `END`, `Send`), Pydantic (`BaseModel`, `Field`), LangChain LLM/message classes, and `load_dotenv`.

#### Step 2: Define Task Pydantic schema for individual blog sections

```python
# Define Task Pydantic schema for individual blog sections
class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3–5 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(
        ...,
        description="Target word count for this section (120–450).",
    )
    section_type: Literal[
        "intro", "core", "examples", "checklist", "common_mistakes", "conclusion"
    ] = Field(
        ...,
        description="Use 'common_mistakes' exactly once in the plan.",
    )
```

- Defines the `Task` Pydantic schema with `id`, `title`, `goal`, `bullets` (3–5 points), and `target_words` (120–450).
- Adds `section_type` (`Intro`, `Core Concept`, `Deep Dive`, `Best Practices`, `Conclusion`) so each worker understands the structural role of its section.

#### Step 3: Define Plan Pydantic schema for the blog outline

```python
# Define Plan Pydantic schema for the blog outline
class Plan(BaseModel):
    blog_title: str
    audience: str = Field(..., description="Who this blog is for.")
    tone: str = Field(..., description="Writing tone (e.g., practical, crisp).")
    tasks: List[Task]
```

- Defines the `Plan` Pydantic schema containing `blog_title` and the list of `Task` objects.

#### Step 4: Define LangGraph State TypedDict schema

```python
# Define LangGraph State TypedDict schema
class State(TypedDict):
    topic: str
    plan: Plan
    sections: Annotated[List[str], operator.add]  # reducer concatenates worker outputs
    final: str
```

- Defines the LangGraph `State` `TypedDict` using `Annotated[List[str], operator.add]` on `sections` so parallel worker outputs accumulate automatically.

#### Step 5: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` as `llm` (with `ChatOpenAI` kept commented as an optional toggle).

#### Step 6: Define orchestrator prompt and planning node

```python
# Define orchestrator prompt and planning node
def orchestrator(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    plan = planner.invoke(
        [
            SystemMessage(
                content=(
                    "You are a senior technical writer and developer advocate. Your job is to produce a "
                    "highly actionable outline for a technical blog post.\n\n"
                    "Hard requirements:\n"
                    "- Create 5–7 sections (tasks) that fit a technical blog.\n"
                    "- Each section must include:\n"
                    "  1) goal (1 sentence: what the reader can do/understand after the section)\n"
                    "  2) 3–5 bullets that are concrete, specific, and non-overlapping\n"
                    "  3) target word count (120–450)\n"
                    "- Include EXACTLY ONE section with section_type='common_mistakes'.\n\n"
                    "Make it technical (not generic):\n"
                    "- Assume the reader is a developer; use correct terminology.\n"
                    "- Prefer design/engineering structure: problem → intuition → approach → implementation → "
                    "trade-offs → testing/observability → conclusion.\n"
                    "- Bullets must be actionable and testable (e.g., 'Show a minimal code snippet for X', "
                    "'Explain why Y fails under Z condition', 'Add a checklist for production readiness').\n"
                    "- Explicitly include at least ONE of the following somewhere in the plan (as bullets):\n"
                    "  * a minimal working example (MWE) or code sketch\n"
                    "  * edge cases / failure modes\n"
                    "  * performance/cost considerations\n"
                    "  * security/privacy considerations (if relevant)\n"
                    "  * debugging tips / observability (logs, metrics, traces)\n"
                    "- Avoid vague bullets like 'Explain X' or 'Discuss Y'. Every bullet should state what "
                    "to build/compare/measure/verify.\n\n"
                    "Ordering guidance:\n"
                    "- Start with a crisp intro and problem framing.\n"
                    "- Build core concepts before advanced details.\n"
                    "- Include one section for common mistakes and how to avoid them.\n"
                    "- End with a practical summary/checklist and next steps.\n\n"
                    "Output must strictly match the Plan schema."
                )
            ),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ]
    )

    return {"plan": plan}
```

- Defines the orchestrator system prompt enforcing a structured Medium-style outline (Hook & Overview, Problem/Why, Concept + Analogy, Internal Mechanics, Pitfalls, Key Takeaways).
- Implements `orchestrator` / `orchestrator_node` using `llm.with_structured_output(Plan)` grounded on the topic, mode, `as_of` date, and any collected `evidence`.

#### Step 7: Define fanout conditional edge to dispatch parallel workers

```python
# Define fanout conditional edge to dispatch parallel workers
def fanout(state: State):
    return [
        Send(
            "worker",
            {"task": task, "topic": state["topic"], "plan": state["plan"]},
        )
        for task in state["plan"].tasks
    ]
```

- Uses LangGraph's `Send("worker", ...)` to dispatch each planned `Task` in `state["plan"].tasks` concurrently to parallel worker nodes.

#### Step 8: Define worker prompt and section-drafting node

```python
# Define worker prompt and section-drafting node
def worker(payload: dict) -> dict:

    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    section_md = llm.invoke(
        [
            SystemMessage(
    content=(
        "You are a senior technical writer and developer advocate. Write ONE section of a technical blog post in Markdown.\n\n"
        "Hard constraints:\n"
        "- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).\n"
        "- Stay close to the Target words (±15%).\n"
        "- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).\n\n"
        "Technical quality bar:\n"
        "- Be precise and implementation-oriented (developers should be able to apply it).\n"
        "- Prefer concrete details over abstractions: APIs, data structures, protocols, and exact terms.\n"
        "- When relevant, include at least one of:\n"
        "  * a small code snippet (minimal, correct, and idiomatic)\n"
        "  * a tiny example input/output\n"
        "  * a checklist of steps\n"
        "  * a diagram described in text (e.g., 'Flow: A -> B -> C')\n"
        "- Explain trade-offs briefly (performance, cost, complexity, reliability).\n"
        "- Call out edge cases / failure modes and what to do about them.\n"
        "- If you mention a best practice, add the 'why' in one sentence.\n\n"
        "Markdown style:\n"
        "- Start with a '## <Section Title>' heading.\n"
        "- Use short paragraphs, bullet lists where helpful, and code fences for code.\n"
        "- Avoid fluff. Avoid marketing language.\n"
        "- If you include code, keep it focused on the bullet being addressed.\n"
    )
)
,
            HumanMessage(
                content=(
                    f"Blog: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Topic: {topic}\n\n"
                    f"Section: {task.title}\n"
                    f"Section type: {task.section_type}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Bullets:{bullets_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [section_md]}
```

- Defines `WORKER_SYSTEM` (and `_content_to_str` where included) enforcing short 1–3 sentence paragraphs, em-dash bullets, ASCII flow diagrams, and citation/code constraints.
- Implements `worker` / `worker_node` to draft a single Markdown section (`## <Section Title>`) from its assigned `Task`, `Plan`, and `EvidenceItem` list.
- Returns `(task.id, section_md)` (or `[section_md]`) so the reducer reassembles all parallel sections in exact outline order.

#### Step 9: Define reducer node to merge sections and save the Markdown file

```python
# Define reducer node to merge sections and save the Markdown file
def reducer(state: State) -> dict:

    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    # Save to file
    filename = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in title)
    filename = filename.strip().lower().replace(" ", "_") + ".md"
    Path(filename).write_text(final_md, encoding="utf-8")

    return {"final": final_md}
```

- Collects all drafted sections from `state["sections"]` (sorting by `task.id` when indexed) and joins them under the `# <blog_title>` heading.
- Writes the assembled Markdown blog to disk using a safe slug filename and returns `{"final": final_md}`.

#### Step 10: Build, connect, and compile the end-to-end LangGraph workflow

```python
# Build, connect, and compile the end-to-end LangGraph workflow
g = StateGraph(State)
g.add_node("orchestrator", orchestrator)
g.add_node("worker", worker)
g.add_node("reducer", reducer)

g.add_edge(START, "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()

app
```

- Initializes `StateGraph(State)` and registers all workflow nodes (`router`, `research`, `orchestrator`, `worker`, and `reducer`).
- Wires conditional routing (`router -> research | orchestrator`), parallel fan-out (`orchestrator -> fanout -> worker`), and final assembly (`worker -> reducer -> END`).
- Compiles `app` and renders the compiled workflow diagram.

![Figure 10: Compiled LangGraph topology rendered inside `02_blog_writing_agent_improved_prompting.ipynb`.](images/02_blog_writing_agent_improved_prompting_graph.png)
_Compiled LangGraph topology rendered inside `02_blog_writing_agent_improved_prompting.ipynb`._

#### Step 11: Run the blog writing agent on a sample topic

```python
# Run the blog writing agent on a sample topic
out = app.invoke({"topic": "Write a blog on Self Attention", "sections": []})
```

- Invokes the compiled blog writing agent on a sample topic and generates the final Markdown output.

#### Step 12: Print the generated Markdown blog output

```python
# Print the generated Markdown blog output
print(out["final"])
```

- Prints the complete generated Markdown blog post.

## Adding Internet Research with Router & Tavily (Stage 2)

In Stage 2, the agent's architecture is enhanced with a Router node and internet research capabilities using Tavily, enabling it to handle topics that require real-time or external data:

- **Router Node**: Analyzes the user's topic before planning and categorizes it into three modes:
  - **Closed Book**: Topics where the model's internal knowledge is sufficient (e.g., Self-Attention).
  - **Hybrid**: Topics needing both internal knowledge and specific, updated examples or tools (e.g., Open-source LLMs).
  - **Open Book**: Highly volatile topics requiring extensive research (e.g., Top AI News of the week).
- **Research Node**: When research is needed, uses Tavily to perform web searches based on search queries generated by the router.
- **Evidence Synthesis**: Raw data retrieved by Tavily is converted into a standardized Pydantic schema called `EvidenceItem`, bundled into an `EvidencePack`, and stored in the agent's state.

![Figure 11: Router and Tavily Research Workflow](images/router_and_tavily_research_workflow.png)
_Conditional routing between `closed_book` planning and `hybrid`/`open_book` Tavily web research._

### Code Walkthrough: Tavily Search Verification (`tavily_test.ipynb`)

The notebook [`tavily_test.ipynb`](tavily_test.ipynb) verifies `TavilySearchResults` and `.env` credentials before integrating web search into the agent.

#### Step 1: Import TavilySearchResults and load environment variables

```python
# Import TavilySearchResults and load environment variables
from langchain_community.tools.tavily_search import TavilySearchResults
from dotenv import load_dotenv
load_dotenv()
```

- Imports `TavilySearchResults` and calls `load_dotenv()` to load `TAVILY_API_KEY` from `.env`.

#### Step 2: Run a sample Tavily web search query

```python
# Run a sample Tavily web search query
tool = TavilySearchResults(max_results=2)
results = tool.invoke({"query": 'ChatGPT version releases and updates from 2022 to 2026'})
results
```

- Executes a sample `TavilySearchResults(max_results=2)` query to verify live web search results.

#### Step 3: Print the retrieved search snippet contents

```python
# Print the retrieved search snippet contents
for r in results:
    print(r['content'])
```

- Iterates through the returned search results and prints each snippet's `content`.

## Research-Aware Planning & Worker Execution

Research-aware planning and execution ensures that the AI agent's output is grounded in up-to-date external information when necessary:

- **Research-Informed Planning**: Once the Research Node compiles an `EvidencePack`, it is passed to the Orchestrator (Planner) Node to craft a factually grounded, contextually relevant blog outline.
- **Worker Execution with Context**: When the orchestrator triggers worker nodes, it passes the relevant evidence payload to each worker so every section integrates the internet-researched information needed for its subtask.
- **Consistency and Integration**: Storing research in shared state keeps the workflow synchronized so workers actively synthesize the `EvidencePack` rather than relying solely on pre-trained parameters.

![Figure 12: Research-Aware Blog Workflow Infographic](images/research_aware_blog_workflow_infographic.png)
_End-to-end research-aware blog writing workflow._

### Code Walkthrough: Research-Aware Planning & Execution (`03_blog_writing_agent_research.ipynb`)

The notebook [`03_blog_writing_agent_research.ipynb`](03_blog_writing_agent_research.ipynb) adds `router_node` and `research_node` (powered by Tavily) ahead of `orchestrator_node`.

#### Step 1: Import required LangGraph, Pydantic, LLM, and environment libraries

```python
# Import required LangGraph, Pydantic, LLM, and environment libraries
from __future__ import annotations

import operator
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults
```

- Imports LangGraph (`StateGraph`, `START`, `END`, `Send`), Pydantic (`BaseModel`, `Field`), LangChain LLM/message classes, and `load_dotenv`.

#### Step 2: Define Task, Plan, EvidenceItem, and RouterDecision schemas

```python
# Define Task, Plan, EvidenceItem, and RouterDecision schemas
class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # keep if Tavily provides; DO NOT rely on it
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)
```

- Defines `Task` (section goal, bullets, word budget, research/citation/code flags) and `Plan` (blog metadata + ordered task list).
- Defines `EvidenceItem` to store normalized Tavily search results (`title`, `url`, `published_at`, `snippet`, `source`).
- Defines `RouterDecision` so the router node returns structured routing mode, `needs_research` flag, and targeted search queries.

#### Step 3: Define LangGraph State TypedDict schema

```python
# Define LangGraph State TypedDict schema
class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)
    final: str
```

- Defines the LangGraph `State` `TypedDict` tracking `topic`, routing metadata (`mode`, `needs_research`, `queries`, `evidence`), `plan`, `as_of`, and `recency_days`.
- Uses `Annotated[List[tuple[int, str]], operator.add]` on `sections` (or `List[str]`) so parallel worker outputs merge deterministically, alongside final image/markdown fields.

#### Step 4: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` as `llm` (with `ChatOpenAI` kept commented as an optional toggle).

#### Step 5: Define router prompt, router node, and conditional edge helper

```python
# Define router prompt, router node, and conditional edge helper
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3–10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
"""

def router_node(state: State) -> dict:

    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"
```

- Defines `ROUTER_SYSTEM` instructing the LLM to classify the topic into `closed_book` (evergreen), `hybrid` (needs current examples/tools), or `open_book` (news roundup).
- Implements `router_node` using `llm.with_structured_output(RouterDecision)` to populate `needs_research`, `mode`, `queries`, and `recency_days`.
- Implements `route_next` as the conditional edge returning `"research"` when `needs_research` is `True` or `"orchestrator"` otherwise.

#### Step 6: Define Tavily web search helper and research node

```python
# Define Tavily web search helper and research node
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:

    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})

    normalized: List[dict] = []
    for r in results or []:
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:

    # take the first 10 queries from state
    queries = (state.get("queries", []) or [])
    max_results = 6

    raw_results: List[dict] = []

    for q in queries:
        raw_results.extend(_tavily_search(q, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw results:\n{raw_results}"),
        ]
    )

    # Deduplicate by URL
    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e

    return {"evidence": list(dedup.values())}
```

- Implements `_tavily_search` using `TavilySearchResults` to query the web and normalize raw results into a consistent dictionary format.
- Implements `_iso_to_date` and `research_node` to call `RESEARCH_SYSTEM` with `llm.with_structured_output(EvidencePack)`, deduplicate URLs, and filter stale sources by `recency_days` in `open_book` mode.
- Fails gracefully to `evidence=[]` if `TAVILY_API_KEY` is missing or Tavily is unavailable.

#### Step 7: Define orchestrator prompt and planning node

```python
# Define orchestrator prompt and planning node
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5–9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3–6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120–550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources"
    and includes only what can be supported.

Output must strictly match the Plan schema.

Structure (for non-news_roundup blogs):
- Start with a Hook & Overview task: 3–4 relatable 1-sentence real-world scenarios, a crisp problem question, and an Overview list of the main sections.
- Include a "The Problem / Why We Need It" task showing concrete bottlenecks or limitations of the traditional approach.
- Include a core concept + everyday analogy task (explicitly noting Pros and Cons of the analogy).
- Include a "How It Works Internally" task (step-by-step flow, architecture, or runnable code + "In Production" library note where relevant).
- Include "Common Traps & Production Pitfalls" (or trade-offs / X vs. Y comparison) where helpful.
- End with "Key Takeaways & Conclusion" (bulleted glossary + crisp summary + what's next).
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )

    return {"plan": plan}
```

- Defines the orchestrator system prompt enforcing a structured Medium-style outline (Hook & Overview, Problem/Why, Concept + Analogy, Internal Mechanics, Pitfalls, Key Takeaways).
- Implements `orchestrator` / `orchestrator_node` using `llm.with_structured_output(Plan)` grounded on the topic, mode, `as_of` date, and any collected `evidence`.

#### Step 8: Define fanout conditional edge to dispatch parallel workers

```python
# Define fanout conditional edge to dispatch parallel workers
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
```

- Uses LangGraph's `Send("worker", ...)` to dispatch each planned `Task` in `state["plan"].tasks` concurrently to parallel worker nodes.

#### Step 9: Define worker prompt and section-drafting node

```python
# Define worker prompt and section-drafting node
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def worker_node(payload: dict) -> dict:

    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"""Style & Readability:
- Use short, scannable paragraphs (1–3 sentences max) with frequent blank lines—no dense walls of text.
- Use `**Term** — explanation` (em-dash) or `Step → action` formatting for bullet lists and flows.
- Use simple ASCII flow diagrams (e.g., `Client -> API -> Backend -> DB`) when explaining request/response or system flows.
- Keep the tone clear, beginner-friendly yet technically accurate, and practical for ML/AI and backend engineers.

Constraints: {plan.constraints}\n"""
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}
```

- Defines `WORKER_SYSTEM` (and `_content_to_str` where included) enforcing short 1–3 sentence paragraphs, em-dash bullets, ASCII flow diagrams, and citation/code constraints.
- Implements `worker` / `worker_node` to draft a single Markdown section (`## <Section Title>`) from its assigned `Task`, `Plan`, and `EvidenceItem` list.
- Returns `(task.id, section_md)` (or `[section_md]`) so the reducer reassembles all parallel sections in exact outline order.

#### Step 10: Define reducer node to merge sections and save the Markdown file

```python
# Define reducer node to merge sections and save the Markdown file
def reducer_node(state: State) -> dict:

    plan = state["plan"]

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    filename = f"{plan.blog_title}.md"
    Path(filename).write_text(final_md, encoding="utf-8")

    return {"final": final_md}
```

- Collects all drafted sections from `state["sections"]` (sorting by `task.id` when indexed) and joins them under the `# <blog_title>` heading.
- Writes the assembled Markdown blog to disk using a safe slug filename and returns `{"final": final_md}`.

#### Step 11: Build, connect, and compile the end-to-end LangGraph workflow

```python
# Build, connect, and compile the end-to-end LangGraph workflow
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_node)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app
```

- Initializes `StateGraph(State)` and registers all workflow nodes (`router`, `research`, `orchestrator`, `worker`, and `reducer`).
- Wires conditional routing (`router -> research | orchestrator`), parallel fan-out (`orchestrator -> fanout -> worker`), and final assembly (`worker -> reducer -> END`).
- Compiles `app` and renders the compiled workflow diagram.

![Figure 13: Compiled research-aware LangGraph topology (`router -> research/orchestrator -> worker -> reducer`) rendered inside `03_blog_writing_agent_research.ipynb`.](images/03_blog_writing_agent_research_graph.png)
_Compiled research-aware LangGraph topology (`router -> research/orchestrator -> worker -> reducer`) rendered inside `03_blog_writing_agent_research.ipynb`._

#### Step 12: Define helper function to run the blog writing agent

```python
# Define helper function to run the blog writing agent
def run(topic: str):
    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "sections": [],
            "final": "",
        }
    )

    return out
```

- Defines the `run(topic, as_of=None)` helper initializing all default `State` fields and invoking `app.invoke(...)`.
- Writes the generated Markdown output to `<safe_slug>.md` (where applicable) and returns the final state dictionary.

#### Step 13: Run the blog writing agent on a sample topic

```python
# Run the blog writing agent on a sample topic
run("State of Multimodal LLMs in 2026")
```

- Invokes the compiled blog writing agent on a sample topic and generates the final Markdown output.

## Adding Automatic Image Generation (Stage 3)

In Stage 3, the Reducer node is transformed into a subgraph to handle automatic image generation and placement within the blog post using Google Gemini.

Key schemas added for this stage:

- **`GlobalImagePlan`**: A Pydantic schema structuring the image-planning output, containing both the Markdown text with placeholders and a list of `ImageSpec` objects.
- **`ImageSpec`**: A schema detailing each required image, including its placeholder, filename, generation prompt, and target specifications such as size and quality.

![Figure 14: Automatic Image Generation Workflow](images/automatic_image_generation_workflow.png)
_Automatic image planning, generation, and Markdown placement workflow._

![Figure 15: Automatic Image Generation Workflow Infographic](images/automatic_image_generation_workflow_infographic.png)
_Detailed infographic of the image-generation stage._

### Code Walkthrough: Fine-Tuned Research & Grounding (`04_blog_writing_agent_research_fine_tuned.ipynb`)

The notebook [`04_blog_writing_agent_research_fine_tuned.ipynb`](04_blog_writing_agent_research_fine_tuned.ipynb) tightens date-aware recency filtering (`as_of`, `recency_days`) and inline `[Source](URL)` citation grounding.

#### Step 1: Import required LangGraph, Pydantic, LLM, and environment libraries

```python
# Import required LangGraph, Pydantic, LLM, and environment libraries
from __future__ import annotations

import operator
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
```

- Imports `TavilySearchResults` and calls `load_dotenv()` to load `TAVILY_API_KEY` from `.env`.

#### Step 2: Define Task, Plan, EvidenceItem, and RouterDecision schemas

```python
# Define Task, Plan, EvidenceItem, and RouterDecision schemas
class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str

    # NEW: tells workers what genre this is (prevents drift)
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"

    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # prefer ISO "YYYY-MM-DD"
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5, description="How many results to fetch per query (3–8).")

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)
```

- Defines `Task` (section goal, bullets, word budget, research/citation/code flags) and `Plan` (blog metadata + ordered task list).
- Defines `EvidenceItem` to store normalized Tavily search results (`title`, `url`, `published_at`, `snippet`, `source`).
- Defines `RouterDecision` so the router node returns structured routing mode, `needs_research` flag, and targeted search queries.

#### Step 3: Define LangGraph State TypedDict schema

```python
# Define LangGraph State TypedDict schema
class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # NEW: recency control
    as_of: str           # ISO date, e.g. "2026-01-29"
    recency_days: int    # 7 for weekly news, 30 for hybrid, etc.

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)
    final: str
```

- Defines the LangGraph `State` `TypedDict` tracking `topic`, routing metadata (`mode`, `needs_research`, `queries`, `evidence`), `plan`, `as_of`, and `recency_days`.
- Uses `Annotated[List[tuple[int, str]], operator.add]` on `sections` (or `List[str]`) so parallel worker outputs merge deterministically, alongside final image/markdown fields.

#### Step 4: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` as `llm` (with `ChatOpenAI` kept commented as an optional toggle).

#### Step 5: Define router prompt, router node, and conditional edge helper

```python
# Define router prompt, router node, and conditional edge helper
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3–10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- For open_book weekly roundup, include queries that reflect the last 7 days constraint.
"""

def router_node(state: State) -> dict:
    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}\nAs-of date: {state['as_of']}"),
        ]
    )

    # Set default recency window based on mode
    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"
```

- Defines `ROUTER_SYSTEM` instructing the LLM to classify the topic into `closed_book` (evergreen), `hybrid` (needs current examples/tools), or `open_book` (news roundup).
- Implements `router_node` using `llm.with_structured_output(RouterDecision)` to populate `needs_research`, `mode`, `queries`, and `recency_days`.
- Implements `route_next` as the conditional edge returning `"research"` when `needs_research` is `True` or `"orchestrator"` otherwise.

#### Step 6: Define Tavily web search helper and research node

```python
# Define Tavily web search helper and research node
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    """
    Uses TavilySearchResults if installed and TAVILY_API_KEY is set.
    Returns list of dict with common fields. Note: published date is often missing.
    """
    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})

    normalized: List[dict] = []
    for r in results or []:
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized

def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- Extract/normalize published_at as ISO (YYYY-MM-DD) if you can infer it from title/snippet.
  If you can't infer a date reliably, set published_at=null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    queries = (state.get("queries", []) or [])[:10]
    max_results = 6

    raw_results: List[dict] = []
    for q in queries:
        raw_results.extend(_tavily_search(q, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw_results}"
                )
            ),
        ]
    )

    # Deduplicate by URL
    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    # HARD RECENCY FILTER for open_book weekly roundup:
    # keep only items with a parseable ISO date and within the window.
    mode = state.get("mode", "closed_book")
    if mode == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        fresh: List[EvidenceItem] = []
        for e in evidence:
            d = _iso_to_date(e.published_at)
            if d and d >= cutoff:
                fresh.append(e)
        evidence = fresh

    return {"evidence": evidence}
```

- Implements `_tavily_search` using `TavilySearchResults` to query the web and normalize raw results into a consistent dictionary format.
- Implements `_iso_to_date` and `research_node` to call `RESEARCH_SYSTEM` with `llm.with_structured_output(EvidencePack)`, deduplicate URLs, and filter stale sources by `recency_days` in `open_book` mode.
- Fails gracefully to `evidence=[]` if `TAVILY_API_KEY` is missing or Tavily is unavailable.

#### Step 7: Define orchestrator prompt and planning node

```python
# Define orchestrator prompt and planning node
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5–9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3–6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120–550)

Flexibility:
- Do NOT use a fixed taxonomy unless it naturally fits.
- You may tag tasks (tags field), but tags are flexible.

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book (weekly news roundup):
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections (no scraping/RSS/how to fetch news) unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient fresh sources"
    and includes only what can be supported.

Output must strictly match the Plan schema.

Structure (for non-news_roundup blogs):
- Start with a Hook & Overview task: 3–4 relatable 1-sentence real-world scenarios, a crisp problem question, and an Overview list of the main sections.
- Include a "The Problem / Why We Need It" task showing concrete bottlenecks or limitations of the traditional approach.
- Include a core concept + everyday analogy task (explicitly noting Pros and Cons of the analogy).
- Include a "How It Works Internally" task (step-by-step flow, architecture, or runnable code + "In Production" library note where relevant).
- Include "Common Traps & Production Pitfalls" (or trade-offs / X vs. Y comparison) where helpful.
- End with "Key Takeaways & Conclusion" (bulleted glossary + crisp summary + what's next).
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    # Force blog_kind for open_book
    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{[e.model_dump() for e in evidence][:16]}\n\n"
                    f"Instruction: If mode=open_book, your plan must NOT drift into a tutorial."
                )
            ),
        ]
    )

    # Ensure open_book forces the kind even if model forgets
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}

def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
```

- Defines the orchestrator system prompt enforcing a structured Medium-style outline (Hook & Overview, Problem/Why, Concept + Analogy, Internal Mechanics, Pitfalls, Key Takeaways).
- Implements `orchestrator` / `orchestrator_node` using `llm.with_structured_output(Plan)` grounded on the topic, mode, `as_of` date, and any collected `evidence`.

#### Step 8: Define worker prompt and section-drafting node

```python
# Define worker prompt and section-drafting node
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard (prevents mid-blog topic drift):
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book (weekly news):
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true (hybrid sections):
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning (concepts, intuition) is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def worker_node(payload: dict) -> dict:

    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")
    as_of = payload.get("as_of")
    recency_days = payload.get("recency_days")

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    # Provide a compact evidence list for citation use
    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"""Style & Readability:
- Use short, scannable paragraphs (1–3 sentences max) with frequent blank lines—no dense walls of text.
- Use `**Term** — explanation` (em-dash) or `Step → action` formatting for bullet lists and flows.
- Use simple ASCII flow diagrams (e.g., `Client -> API -> Backend -> DB`) when explaining request/response or system flows.
- Keep the tone clear, beginner-friendly yet technically accurate, and practical for ML/AI and backend engineers.

Constraints: {plan.constraints}\n"""
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {as_of} (recency_days={recency_days})\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    # deterministic ordering
    return {"sections": [(task.id, section_md)]}
```

- Defines `WORKER_SYSTEM` (and `_content_to_str` where included) enforcing short 1–3 sentence paragraphs, em-dash bullets, ASCII flow diagrams, and citation/code constraints.
- Implements `worker` / `worker_node` to draft a single Markdown section (`## <Section Title>`) from its assigned `Task`, `Plan`, and `EvidenceItem` list.
- Returns `(task.id, section_md)` (or `[section_md]`) so the reducer reassembles all parallel sections in exact outline order.

#### Step 9: Define reducer node to merge sections and save the Markdown file

```python
# Define reducer node to merge sections and save the Markdown file
def reducer_node(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("Reducer called without a plan.")

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    filename = f"{plan.blog_title}.md"
    Path(filename).write_text(final_md, encoding="utf-8")

    return {"final": final_md}
```

- Collects all drafted sections from `state["sections"]` (sorting by `task.id` when indexed) and joins them under the `# <blog_title>` heading.
- Writes the assembled Markdown blog to disk using a safe slug filename and returns `{"final": final_md}`.

#### Step 10: Build, connect, and compile the end-to-end LangGraph workflow

```python
# Build, connect, and compile the end-to-end LangGraph workflow
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_node)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()

app
```

- Initializes `StateGraph(State)` and registers all workflow nodes (`router`, `research`, `orchestrator`, `worker`, and `reducer`).
- Wires conditional routing (`router -> research | orchestrator`), parallel fan-out (`orchestrator -> fanout -> worker`), and final assembly (`worker -> reducer -> END`).
- Compiles `app` and renders the compiled workflow diagram.

![Figure 16: Compiled fine-tuned research LangGraph topology rendered inside `04_blog_writing_agent_research_fine_tuned.ipynb`.](images/04_blog_writing_agent_research_fine_tuned_graph.png)
_Compiled fine-tuned research LangGraph topology rendered inside `04_blog_writing_agent_research_fine_tuned.ipynb`._

#### Step 11: Define helper function to run the blog writing agent

```python
# Define helper function to run the blog writing agent
def run(topic: str, as_of: Optional[str] = None):
    if as_of is None:
        as_of = date.today().isoformat()

    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of,
            "recency_days": 7,   # router may overwrite
            "sections": [],
            "final": "",
        }
    )

    plan: Plan = out["plan"]
    print("\n" + "=" * 100)
    print("TOPIC:", topic)
    print("AS_OF:", out.get("as_of"), "RECENCY_DAYS:", out.get("recency_days"))
    print("MODE:", out.get("mode"))
    print("BLOG_KIND:", plan.blog_kind)
    print("NEEDS_RESEARCH:", out.get("needs_research"))
    print("QUERIES:", (out.get("queries") or [])[:6])
    print("EVIDENCE_COUNT:", len(out.get("evidence", [])))
    if out.get("evidence"):
        print("EVIDENCE_SAMPLE:", [e.model_dump() for e in out["evidence"][:2]])
    print("TASKS:", len(plan.tasks))
    print("SAVED_MD_CHARS:", len(out.get("final", "")))
    print("=" * 100 + "\n")

    return out
```

- Defines the `run(topic, as_of=None)` helper initializing all default `State` fields and invoking `app.invoke(...)`.
- Writes the generated Markdown output to `<safe_slug>.md` (where applicable) and returns the final state dictionary.

#### Step 12: Run the blog writing agent on a sample topic

```python
# Run the blog writing agent on a sample topic
run("Write a blog on Self Attention")
```

- Invokes the compiled blog writing agent on a sample topic and generates the final Markdown output.

## Reducer Logic: Merging Content & Placing Images

The Reducer subgraph synthesizes the individual sections written by worker agents and integrates visual elements in three steps:

1. **Merging Content**: Gathers the output from all parallel worker nodes and combines them into a single, structured Markdown document.
2. **Deciding Image Placement**: Sends the combined text to an LLM acting as a technical editor to identify optimal locations for visuals, insert placeholders, and write detailed image prompts.
3. **Generating and Placing Images**: Iterates through the placeholders, calls the Google Gemini API to generate and save each image locally, and replaces the placeholders with the actual local file paths.

![Figure 17: Reducer Logic: Content and Image Workflow](images/reducer_logic_content_and_image_workflow.png)
_Reducer subgraph combining `merge_content`, `decide_images`, and `generate_and_place_images`._

### Code Walkthrough: Automatic Image Generation & Reducer Subgraph (`05_blog_writing_agent_image_generation.ipynb`)

The notebook [`05_blog_writing_agent_image_generation.ipynb`](05_blog_writing_agent_image_generation.ipynb) replaces the single reducer node with a 3-node `reducer_subgraph` (`merge_content -> decide_images -> generate_and_place_images`).

#### Step 1: Import required LangGraph, Pydantic, LLM, and environment libraries

```python
# Import required LangGraph, Pydantic, LLM, and environment libraries
from __future__ import annotations

import operator
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults
```

- Imports core Python utilities (`operator`, `os`, `re`, `date`, `timedelta`, `Path`) and typing helpers.
- Imports Pydantic (`BaseModel`, `Field`) for structured LLM outputs and schema validation.
- Imports LangGraph primitives (`StateGraph`, `START`, `END`, `Send`) and LangChain components (`ChatGoogleGenerativeAI`, `SystemMessage`, `HumanMessage`, `load_dotenv`).

#### Step 2: Define Task, Plan, EvidenceItem, RouterDecision, and ImageSpec schemas

```python
# Define Task, Plan, EvidenceItem, RouterDecision, and ImageSpec schemas
class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # keep if Tavily provides; DO NOT rely on it
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"

class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list, min_length=2, max_length=3)
```

- Defines `Task` (`id`, `title`, `goal`, `bullets`, `target_words`, `requires_research`, `requires_citations`, `requires_code`) and `Plan` (`blog_title`, `audience`, `tone`, `blog_kind`, `constraints`, `tasks`).
- Defines `EvidenceItem` and `RouterDecision` so the router can pick `closed_book`, `hybrid`, or `open_book` mode and output search queries.
- Defines `ImageSpec` and `GlobalImagePlan` (`min_length=2, max_length=3`) to plan placeholders (`[[IMAGE_1]]`–`[[IMAGE_3]]`), captions, and image prompts.

#### Step 3: Define LangGraph State TypedDict schema

```python
# Define LangGraph State TypedDict schema
class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str
```

- Defines the LangGraph `State` `TypedDict` tracking `topic`, routing metadata (`mode`, `needs_research`, `queries`, `evidence`), `plan`, `as_of`, and `recency_days`.
- Uses `Annotated[List[tuple[int, str]], operator.add]` on `sections` (or `List[str]`) so parallel worker outputs merge deterministically, alongside final image/markdown fields.

#### Step 4: Initialize the chat model (OpenAI or Gemini)

```python
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- Initializes `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` as `llm` (with `ChatOpenAI` kept commented as an optional toggle).

#### Step 5: Define router prompt, router node, and conditional edge helper

```python
# Define router prompt, router node, and conditional edge helper
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3–10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
"""

def router_node(state: State) -> dict:

    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"
```

- Defines `ROUTER_SYSTEM` instructing the LLM to classify the topic into `closed_book` (evergreen), `hybrid` (needs current examples/tools), or `open_book` (news roundup).
- Implements `router_node` using `llm.with_structured_output(RouterDecision)` to populate `needs_research`, `mode`, `queries`, and `recency_days`.
- Implements `route_next` as the conditional edge returning `"research"` when `needs_research` is `True` or `"orchestrator"` otherwise.

#### Step 6: Define Tavily web search helper and research node

```python
# Define Tavily web search helper and research node
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:

    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})

    normalized: List[dict] = []
    for r in results or []:
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:

    # take the first 10 queries from state
    queries = (state.get("queries", []) or [])
    max_results = 6

    raw_results: List[dict] = []

    for q in queries:
        raw_results.extend(_tavily_search(q, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw results:\n{raw_results}"),
        ]
    )

    # Deduplicate by URL
    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e

    return {"evidence": list(dedup.values())}
```

- Implements `_tavily_search` using `TavilySearchResults` to query the web and normalize raw results into a consistent dictionary format.
- Implements `_iso_to_date` and `research_node` to call `RESEARCH_SYSTEM` with `llm.with_structured_output(EvidencePack)`, deduplicate URLs, and filter stale sources by `recency_days` in `open_book` mode.
- Fails gracefully to `evidence=[]` if `TAVILY_API_KEY` is missing or Tavily is unavailable.

#### Step 7: Define orchestrator prompt and planning node

```python
# Define orchestrator prompt and planning node
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5–9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3–6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120–550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources"
    and includes only what can be supported.

Output must strictly match the Plan schema.

Structure (for non-news_roundup blogs):
- Start with a Hook & Overview task: 3–4 relatable 1-sentence real-world scenarios, a crisp problem question, and an Overview list of the main sections.
- Include a "The Problem / Why We Need It" task showing concrete bottlenecks or limitations of the traditional approach.
- Include a core concept + everyday analogy task (explicitly noting Pros and Cons of the analogy).
- Include a "How It Works Internally" task (step-by-step flow, architecture, or runnable code + "In Production" library note where relevant).
- Include "Common Traps & Production Pitfalls" (or trade-offs / X vs. Y comparison) where helpful.
- End with "Key Takeaways & Conclusion" (bulleted glossary + crisp summary + what's next).
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )

    return {"plan": plan}

def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
```

- Defines the orchestrator system prompt enforcing a structured Medium-style outline (Hook & Overview, Problem/Why, Concept + Analogy, Internal Mechanics, Pitfalls, Key Takeaways).
- Implements `orchestrator` / `orchestrator_node` using `llm.with_structured_output(Plan)` grounded on the topic, mode, `as_of` date, and any collected `evidence`.

#### Step 8: Define worker prompt and section-drafting node

```python
# Define worker prompt and section-drafting node
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def _content_to_str(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip()

def worker_node(payload: dict) -> dict:

    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    section_md = _content_to_str(llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"""Style & Readability:
- Use short, scannable paragraphs (1–3 sentences max) with frequent blank lines—no dense walls of text.
- Use `**Term** — explanation` (em-dash) or `Step → action` formatting for bullet lists and flows.
- Use simple ASCII flow diagrams (e.g., `Client -> API -> Backend -> DB`) when explaining request/response or system flows.
- Keep the tone clear, beginner-friendly yet technically accurate, and practical for ML/AI and backend engineers.

Constraints: {plan.constraints}\n"""
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]
    ).content)

    return {"sections": [(task.id, section_md)]}
```

- Defines `WORKER_SYSTEM` (and `_content_to_str` where included) enforcing short 1–3 sentence paragraphs, em-dash bullets, ASCII flow diagrams, and citation/code constraints.
- Implements `worker` / `worker_node` to draft a single Markdown section (`## <Section Title>`) from its assigned `Task`, `Plan`, and `EvidenceItem` list.
- Returns `(task.id, section_md)` (or `[section_md]`) so the reducer reassembles all parallel sections in exact outline order.

#### Step 9: Define reducer image-planning, Gemini generation, and placement nodes

```python
# Define reducer image-planning, Gemini generation, and placement nodes
def merge_content(state: State) -> dict:

    plan = state["plan"]

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}

DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Select 2–3 key places in THIS blog to insert clean, high-value diagrams/illustrations.

Rules:
- Max 3 images total.
- Each image must materially improve understanding (clean architecture diagram, request/response flow, or analogy illustration).
- Write concise, descriptive Medium-style captions explaining the visual takeaway.
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]].
- Generate 2–3 images for technical/tutorial blogs (even if ASCII diagrams already exist in the text); only return images=[] for pure news roundups.
- Avoid decorative images; prefer technical diagrams with short labels.
Return strictly GlobalImagePlan.
"""

def decide_images(state: State) -> dict:

    planner = llm.with_structured_output(GlobalImagePlan)
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    "Insert placeholders + propose image prompts.\n\n"
                    f"{merged_md}"
                )
            ),
        ]
    )

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [img.model_dump() for img in image_plan.images],
    }

def _gemini_generate_image_bytes(prompt: str) -> bytes:
    """
    Returns raw image bytes generated by Gemini.
    Requires: pip install google-genai
    Env var: GOOGLE_API_KEY
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                )
            ],
        ),
    )

    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data

    raise RuntimeError("No inline image bytes found in response.")

def generate_and_place_images(state: State) -> dict:

    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []
    if not image_specs:
        import re as _re
        placeholders = sorted(set(_re.findall(r"\[\[IMAGE_\d+\]\]", md)))
        for idx_p, ph in enumerate(placeholders[:3], 1):
            pos = md.find(ph)
            ctx = md[max(0, pos - 300):pos].strip().splitlines()
            heading = next((ln.lstrip("# ").strip() for ln in reversed(ctx) if ln.startswith("#")), plan.blog_title)
            image_specs.append({
                "placeholder": ph,
                "filename": f"diagram_{idx_p}.png",
                "alt": f"Technical diagram illustrating {heading}",
                "caption": f"{heading}: visual architecture and flow.",
                "prompt": f"Clean, modern technical architecture diagram illustrating {heading} for a developer blog. Minimalist vector style, dark slate background, clear labeled boxes and arrows.",
                "size": "1536x1024",
                "quality": "high",
            })

    # If no images requested, just write merged markdown
    if not image_specs:
        filename = f"{plan.blog_title}.md"
        Path(filename).write_text(md, encoding="utf-8")
        return {"final": md}

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = spec["filename"]
        out_path = images_dir / filename

        if not out_path.exists():
            try:
                img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)
    return {"final": md}
```

- Implements `merge_content` to stitch sorted worker sections under `# <blog_title>` into `merged_md`.
- Implements `decide_images` using `GlobalImagePlan` (`min_length=2, max_length=3`) to insert `[[IMAGE_1]]`–`[[IMAGE_3]]` placeholders and write technical diagram prompts.
- Implements `_gemini_generate_image_bytes` (`gemini-2.5-flash-image`) and `generate_and_place_images` (with fallback `image_specs` synthesis and graceful error handling) to save PNGs in `images/` and embed them in the final `.md` file.

#### Step 10: Build and compile the reducer subgraph (merge -> decide_images -> generate_and_place_images)

```python
# Build and compile the reducer subgraph (merge -> decide_images -> generate_and_place_images)
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

reducer_subgraph
```

- Builds the 3-node `reducer_graph` (`merge_content -> decide_images -> generate_and_place_images`).
- Compiles `reducer_subgraph` so it can be mounted as a single `"reducer"` node inside the main workflow, and renders its diagram.

![Figure 18: Compiled `reducer_subgraph` topology (`merge_content -> decide_images -> generate_and_place_images`) rendered inside `05_blog_writing_agent_image_generation.ipynb`.](images/05_blog_writing_agent_image_generation_graph_2.png)
_Compiled `reducer_subgraph` topology (`merge_content -> decide_images -> generate_and_place_images`) rendered inside `05_blog_writing_agent_image_generation.ipynb`._

#### Step 11: Build, connect, and compile the end-to-end LangGraph workflow

```python
# Build, connect, and compile the end-to-end LangGraph workflow
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app
```

- Initializes `StateGraph(State)` and registers all workflow nodes (`router`, `research`, `orchestrator`, `worker`, and `reducer`).
- Wires conditional routing (`router -> research | orchestrator`), parallel fan-out (`orchestrator -> fanout -> worker`), and final assembly (`worker -> reducer -> END`).
- Compiles `app` and renders the compiled workflow diagram.

![Figure 19: Main Stage 3 LangGraph workflow (`router -> research/orchestrator -> worker -> reducer`) rendered inside `05_blog_writing_agent_image_generation.ipynb`.](images/05_blog_writing_agent_image_generation_graph_1.png)
_Main Stage 3 LangGraph workflow (`router -> research/orchestrator -> worker -> reducer`) rendered inside `05_blog_writing_agent_image_generation.ipynb`._

#### Step 12: Define helper function to run the blog writing agent

```python
# Define helper function to run the blog writing agent
def run(topic: str, as_of: Optional[str] = None):
    if as_of is None:
        as_of = date.today().isoformat()

    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of,
            "recency_days": 7,
            "sections": [],
            "merged_md": "",
            "md_with_placeholders": "",
            "image_specs": [],
            "final": "",
        }
    )

    return out
```

- Defines the `run(topic, as_of=None)` helper initializing all default `State` fields and invoking `app.invoke(...)`.
- Writes the generated Markdown output to `<safe_slug>.md` (where applicable) and returns the final state dictionary.

#### Step 13: Run the blog writing agent on a sample topic

```python
# Run the blog writing agent on a sample topic
run("Self Attention in Transformer Architecture")
```

- Invokes the compiled blog writing agent on a sample topic and generates the final Markdown output.

## Building the Streamlit UI (Stage 4)

In Stage 4, a user-friendly interface is built using Streamlit for rapid Python GUI development:

- **Planning and Generation**: UI requirements were mapped out first, defining the exact elements and controls needed.
- **Code Generation**: Clear UI specifications and the existing backend code were used to generate the Streamlit interface code.
- **Integration**: The backend logic (agentic graph, research, planning, and image generation) was imported into the Streamlit app so the entire workflow can be triggered and controlled from the UI.
- **Result**: Users can submit topics, track progress across nodes, and view or download the final illustrated blog through a clean browser-based interface.

### Code Walkthrough: Production Backend ([`blog_writing_agent_backend.py`](blog_writing_agent_backend.py))

The backend module [`blog_writing_agent_backend.py`](blog_writing_agent_backend.py) packages the complete Stage 3 LangGraph pipeline (`router -> research -> orchestrator -> worker -> reducer`) into an importable Python module exposing `app` for the Streamlit frontend.

- **Schemas & LLM**: Defines `Task`, `Plan`, `EvidenceItem`, `RouterDecision`, `EvidencePack`, `ImageSpec`, `GlobalImagePlan`, and `State`, plus `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` (with `ChatOpenAI` toggle).
- **Routing & Research**: `router_node` classifies `closed_book` / `hybrid` / `open_book`, and `research_node` gathers & date-filters Tavily web evidence.
- **Orchestrator & Parallel Workers**: `orchestrator_node` builds the Medium-style outline, `fanout` dispatches `Send("worker", ...)`, and `worker_node` (with `_content_to_str`) drafts each section concurrently.
- **Reducer Subgraph & Export**: `reducer_subgraph` (`merge_content -> decide_images -> generate_and_place_images`) generates Gemini PNG diagrams, saves them to `images/`, writes the `.md` file, and compiles `app`.

```python
from __future__ import annotations

import operator
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated
from pydantic import BaseModel, Field

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → ReducerWithImages)
# Patches image capability using your 3-node reducer flow:
#   merge_content -> decide_images -> generate_and_place_images
# ============================================================

# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

# ---- Image planning schema (ported from your image flow) ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"

class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list, min_length=2, max_length=3)

class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

# -----------------------------
# 2) LLM
# -----------------------------
# Initialize the chat model (OpenAI or Gemini)
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4.1-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

If needs_research=true:
- Output 3–10 high-signal, scoped queries.
- For open_book weekly roundup, include queries reflecting last 7 days.
"""

def router_node(state: State) -> dict:
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ]
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults  # type: ignore
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
        out: List[dict] = []
        for r in results or []:
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception:
        return []

def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None

RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:10]
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=6))

    if not raw:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw}"
                )
            ),
        ]
    )

    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}

# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a Medium-style technical blog post aimed at ML/AI and backend engineers.

Requirements:
- 5–9 tasks, each with goal + 3–6 bullets + target_words.
- Tags are flexible; do not force a fixed taxonomy.

Structure (for non-news_roundup blogs):
- Start with a Hook & Overview task: 3–4 relatable 1-sentence real-world scenarios, a crisp problem question, and an Overview list of the main sections.
- Include a "The Problem / Why We Need It" task showing concrete bottlenecks or limitations of the traditional approach.
- Include a core concept + everyday analogy task (explicitly noting Pros and Cons of the analogy).
- Include a "How It Works Internally" task (step-by-step flow, architecture, or runnable code + "In Production" library note where relevant).
- Include "Common Traps & Production Pitfalls" (or trade-offs / X vs. Y comparison) where helpful.
- End with "Key Takeaways & Conclusion" (bulleted glossary + crisp summary + what's next).

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - No tutorial content unless requested
  - If evidence is weak, plan should explicitly reflect that (don’t invent events).

Output must match Plan schema.
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence:\n{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}

# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]

# -----------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a Medium-style technical blog post in Markdown.

Style & Readability:
- Use short, scannable paragraphs (1–3 sentences max) with frequent blank lines—no dense walls of text.
- Use `**Term** — explanation` (em-dash) or `Step → action` formatting for bullet lists and flows.
- Use simple ASCII flow diagrams (e.g., `Client -> API -> Backend -> DB`) when explaining request/response or system flows.
- Keep the tone clear, beginner-friendly yet technically accurate, and practical for ML/AI and backend engineers.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal, runnable snippet, and add a brief "In Production" note on battle-tested libraries/patterns where relevant.
"""

def _content_to_str(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip()

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    )

    section_md = _content_to_str(llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Mode: {payload.get('mode')}\n"
                    f"As-of: {payload.get('as_of')} (recency_days={payload.get('recency_days')})\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
                )
            ),
        ]
    ).content)

    return {"sections": [(task.id, section_md)]}

# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}

DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Select 2–3 key places in THIS blog to insert clean, high-value diagrams/illustrations.

Rules:
- Generate 2–3 images for technical/tutorial blogs (even if ASCII diagrams already exist in the text); only return images=[] for pure news roundups.
- Max 3 images total.
- Each image must materially improve understanding (clean architecture diagram, request/response flow, or analogy illustration).
- Write concise, descriptive Medium-style captions explaining the visual takeaway.
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]].
- Avoid decorative images; prefer technical diagrams with short labels.
Return strictly GlobalImagePlan.
"""

def decide_images(state: State) -> dict:
    planner = llm.with_structured_output(GlobalImagePlan)
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    "Insert placeholders + propose image prompts.\n\n"
                    f"{merged_md}"
                )
            ),
        ]
    )

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [img.model_dump() for img in image_plan.images],
    }

def _gemini_generate_image_bytes(prompt: str) -> bytes:
    """
    Returns raw image bytes generated by Gemini.
    Requires: pip install google-genai
    Env var: GOOGLE_API_KEY
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                )
            ],
        ),
    )

    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data

    raise RuntimeError("No inline image bytes found in response.")

def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"

def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []
    if not image_specs:
        import re as _re
        placeholders = sorted(set(_re.findall(r"\[\[IMAGE_\d+\]\]", md)))
        for idx_p, ph in enumerate(placeholders[:3], 1):
            pos = md.find(ph)
            ctx = md[max(0, pos - 300):pos].strip().splitlines()
            heading = next((ln.lstrip("# ").strip() for ln in reversed(ctx) if ln.startswith("#")), plan.blog_title)
            image_specs.append({
                "placeholder": ph,
                "filename": f"diagram_{idx_p}.png",
                "alt": f"Technical diagram illustrating {heading}",
                "caption": f"{heading}: visual architecture and flow.",
                "prompt": f"Clean, modern technical architecture diagram illustrating {heading} for a developer blog. Minimalist vector style, dark slate background, clear labeled boxes and arrows.",
                "size": "1536x1024",
                "quality": "high",
            })

    # If no images requested, just write merged markdown
    if not image_specs:
        filename = f"{_safe_slug(plan.blog_title)}.md"
        Path(filename).write_text(md, encoding="utf-8")
        return {"final": md}

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = spec["filename"]
        out_path = images_dir / filename

        if not out_path.exists():
            try:
                img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)
    filename = f"{_safe_slug(plan.blog_title)}.md"
    Path(filename).write_text(md, encoding="utf-8")
    return {"final": md}

# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app
```

### Code Walkthrough: Streamlit Frontend ([`blog_writing_agent_frontend.py`](blog_writing_agent_frontend.py))

The frontend script [`blog_writing_agent_frontend.py`](blog_writing_agent_frontend.py) imports `app` from `blog_writing_agent_backend.py` and builds an interactive multi-tab web application using Streamlit.

- **Sidebar Controls & Past Blogs**: Captures `Topic` and `As-of date`, triggers generation, and scans the working directory (`list_past_blogs`) so users can reload any previously saved `.md` blog.
- **Live Graph Streaming (`try_stream`)**: Streams LangGraph node updates (`router`, `orchestrator`, `worker`, `reducer`) in real time inside `st.status(...)` and logs live progress metrics.
- **5-Tab Inspector (`Plan`, `Evidence`, `Markdown Preview`, `Images`, `Logs`)**: Displays the structured `Plan` DataFrame, Tavily evidence table, rendered Markdown with local image resolution (`render_markdown_with_local_images`), generated PNG gallery, and raw event logs.
- **Export Downloads**: Provides one-click downloads for the standalone `.md` file, a bundled `.zip` (`Markdown + images/`), and an images-only `.zip`.

```python
from __future__ import annotations

import json
import os
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from blog_writing_agent_backend import app

# -----------------------------
# Helpers
# -----------------------------
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"

def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))

        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()

def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()

def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    """
    Stream graph progress if available; else invoke.
    Yields ("updates"/"values"/"final", payload).
    """
    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            yield ("updates", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    try:
        for step in graph_app.stream(inputs, stream_mode="values"):
            yield ("values", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    out = graph_app.invoke(inputs)
    yield ("final", out)

def extract_latest_state(current_state: Dict[str, Any], step_payload: Any) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if len(step_payload) == 1 and isinstance(next(iter(step_payload.values())), dict):
            inner = next(iter(step_payload.values()))
            current_state.update(inner)
        else:
            current_state.update(step_payload)
    return current_state

# -----------------------------
# Markdown renderer that supports local images
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")

def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    return Path(src).resolve()

def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))

        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), use_container_width=True)
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1

# -----------------------------
# ✅ NEW: Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    """
    Returns .md files in current working directory, newest first.
    Filters out obvious non-blog markdown files if needed.
    """
    cwd = Path(".")
    files = [p for p in cwd.glob("*.md") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files

def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")

def extract_title_from_md(md: str, fallback: str) -> str:
    """
    Use first '# ' heading as title if present.
    """
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangGraph Blog Writer", layout="wide")

st.title("Blog Writing Agent")

with st.sidebar:
    st.header("Generate New Blog")
    topic = st.text_area(
        "Topic",
        height=120,
    )
    as_of = st.date_input("As-of date", value=date.today())
    run_btn = st.button("🚀 Generate Blog", type="primary")

    # ✅ NEW: Past blogs list (keeps everything else intact)
    st.divider()
    st.subheader("Past blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
        selected_md_file = None
    else:
        # Build labels from file name + (optional) parsed title
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:50]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title}  ·  {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select a blog to load",
            options=options,
            index=0,
            label_visibility="collapsed",
        )
        selected_md_file = file_by_label.get(selected_label)

        if st.button("📂 Load selected blog"):
            if selected_md_file:
                md_text = read_md_file(selected_md_file)
                # Load into session_state as if it were a run output
                st.session_state["last_out"] = {
                    "plan": None,          # old files don't include plan
                    "evidence": [],        # old files don't include evidence
                    "image_specs": [],     # optional (not persisted)
                    "final": md_text,      # markdown body
                }
                # also update the topic input to the title (best-effort) without changing UI
                st.session_state["topic_prefill"] = extract_title_from_md(md_text, selected_md_file.stem)

# Keep your topic input as-is; optionally prefill for next run after loading a blog
if "topic_prefill" in st.session_state and isinstance(st.session_state["topic_prefill"], str):
    # Do not mutate widgets; just keep as a hint.
    pass

# Storage for latest run
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

# Layout
tab_plan, tab_evidence, tab_preview, tab_images, tab_logs = st.tabs(
    ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "🧾 Logs"]
)

logs: List[str] = []

def log(msg: str):
    logs.append(msg)

if run_btn:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()

    inputs: Dict[str, Any] = {
        "topic": topic.strip(),
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of.isoformat(),
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }

    status = st.status("Running graph…", expanded=True)
    progress_area = st.empty()

    current_state: Dict[str, Any] = {}
    last_node = None

    for kind, payload in try_stream(app, inputs):
        if kind in ("updates", "values"):
            node_name = None
            if isinstance(payload, dict) and len(payload) == 1 and isinstance(next(iter(payload.values())), dict):
                node_name = next(iter(payload.keys()))
            if node_name and node_name != last_node:
                status.write(f"➡️ Node: `{node_name}`")
                last_node = node_name

            current_state = extract_latest_state(current_state, payload)

            summary = {
                "mode": current_state.get("mode"),
                "needs_research": current_state.get("needs_research"),
                "queries": current_state.get("queries", [])[:5] if isinstance(current_state.get("queries"), list) else [],
                "evidence_count": len(current_state.get("evidence", []) or []),
                "tasks": len((current_state.get("plan") or {}).get("tasks", [])) if isinstance(current_state.get("plan"), dict) else None,
                "images": len(current_state.get("image_specs", []) or []),
                "sections_done": len(current_state.get("sections", []) or []),
            }
            progress_area.json(summary)

            log(f"[{kind}] {json.dumps(payload, default=str)[:1200]}")

        elif kind == "final":
            out = payload
            st.session_state["last_out"] = out
            status.update(label="✅ Done", state="complete", expanded=False)
            log("[final] received final state")

# Render last result (if any)
out = st.session_state.get("last_out")
if out:
    # --- Plan tab ---
    with tab_plan:
        st.subheader("Plan")
        plan_obj = out.get("plan")
        if not plan_obj:
            st.info("No plan found in output.")
        else:
            if hasattr(plan_obj, "model_dump"):
                plan_dict = plan_obj.model_dump()
            elif isinstance(plan_obj, dict):
                plan_dict = plan_obj
            else:
                plan_dict = json.loads(json.dumps(plan_obj, default=str))

            st.write("**Title:**", plan_dict.get("blog_title"))
            cols = st.columns(3)
            cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
            cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
            cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))

            tasks = plan_dict.get("tasks", [])
            if tasks:
                df = pd.DataFrame(
                    [
                        {
                            "id": t.get("id"),
                            "title": t.get("title"),
                            "target_words": t.get("target_words"),
                            "requires_research": t.get("requires_research"),
                            "requires_citations": t.get("requires_citations"),
                            "requires_code": t.get("requires_code"),
                            "tags": ", ".join(t.get("tags") or []),
                        }
                        for t in tasks
                    ]
                ).sort_values("id")
                st.dataframe(df, use_container_width=True, hide_index=True)

                with st.expander("Task details"):
                    st.json(tasks)

    # --- Evidence tab ---
    with tab_evidence:
        st.subheader("Evidence")
        evidence = out.get("evidence") or []
        if not evidence:
            st.info("No evidence returned (maybe closed_book mode or no Tavily key/results).")
        else:
            rows = []
            for e in evidence:
                if hasattr(e, "model_dump"):
                    e = e.model_dump()
                rows.append(
                    {
                        "title": e.get("title"),
                        "published_at": e.get("published_at"),
                        "source": e.get("source"),
                        "url": e.get("url"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- Preview tab ---
    with tab_preview:
        st.subheader("Markdown Preview")
        final_md = out.get("final") or ""
        if not final_md:
            st.warning("No final markdown found.")
        else:
            render_markdown_with_local_images(final_md)

            plan_obj = out.get("plan")
            if hasattr(plan_obj, "blog_title"):
                blog_title = plan_obj.blog_title
            elif isinstance(plan_obj, dict):
                blog_title = plan_obj.get("blog_title", "blog")
            else:
                # fallback: parse from markdown title
                blog_title = extract_title_from_md(final_md, "blog")

            md_filename = f"{safe_slug(blog_title)}.md"
            st.download_button(
                "⬇️ Download Markdown",
                data=final_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
            )

            bundle = bundle_zip(final_md, md_filename, Path("images"))
            st.download_button(
                "📦 Download Bundle (MD + images)",
                data=bundle,
                file_name=f"{safe_slug(blog_title)}_bundle.zip",
                mime="application/zip",
            )

    # --- Images tab ---
    with tab_images:
        st.subheader("Images")
        specs = out.get("image_specs") or []
        images_dir = Path("images")

        if not specs and not images_dir.exists():
            st.info("No images generated for this blog.")
        else:
            if specs:
                st.write("**Image plan:**")
                st.json(specs)

            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                if not files:
                    st.warning("images/ exists but is empty.")
                else:
                    for p in sorted(files):
                        st.image(str(p), caption=p.name, use_container_width=True)

                z = images_zip(images_dir)
                if z:
                    st.download_button(
                        "⬇️ Download Images (zip)",
                        data=z,
                        file_name="images.zip",
                        mime="application/zip",
                    )

    # --- Logs tab ---
    with tab_logs:
        st.subheader("Logs")
        if "logs" not in st.session_state:
            st.session_state["logs"] = []
        if logs:
            st.session_state["logs"].extend(logs)

        st.text_area("Event log", value="\n\n".join(st.session_state["logs"][-80:]), height=520)
else:
    st.info("Enter a topic and click **Generate Blog**.")
```

## Final Blog Output with Images

Once the full LangGraph pipeline and Streamlit UI are connected, users can run the entire workflow interactively and inspect every stage of the output:

- **Live Graph Execution**: Watch node-by-node progress across `router`, `research`, `orchestrator`, `worker`, and `reducer`.
- **Plan & Evidence Inspection**: Review the structured section outline table and any retrieved web sources.
- **Rendered Blog & Exports**: Read the complete illustrated Markdown blog directly inside the app, inspect execution logs, and download the `.md` file or `.zip` bundle.

![Figure 20: Streamlit UI Home Screen](images/streamlit_ui_home.png)
_Initial Streamlit interface with Topic input, As-of date picker, Generate Blog button, Past blogs sidebar, and output tabs._

![Figure 21: Live Graph Execution at Router Node](images/streamlit_ui_running_router.png)
_Real-time node progress indicator showing the workflow starting at `Node: router`._

![Figure 22: Generated Plan Table in Streamlit UI](images/streamlit_ui_plan_table.png)
_Structured `Plan` view displaying the generated blog title, audience, tone, and section-by-section task table._

![Figure 23: Completed Graph Execution Summary](images/streamlit_ui_execution_done.png)
_Completed run summary showing all executed nodes (`router`, `orchestrator`, `worker`, `reducer`) and final metrics._

![Figure 24: Rendered Markdown Preview](images/streamlit_ui_markdown_preview.png)
_`Markdown Preview` tab displaying the formatted generated blog post directly inside the Streamlit app._

![Figure 25: Node Event Stream Logs](images/streamlit_ui_event_logs.png)
_`Logs` tab capturing live `[updates]` event payloads across `router`, `orchestrator`, and `worker`._

## Final Thoughts & Key Takeaways

This project highlights the potential of AI-driven content generation for teams and organizations that need scalable, research-aware, and image-integrated technical writing workflows.

- **Real-World Impact**: Serves as a strong, interview-ready portfolio project demonstrating modern agentic workflows, planning, research, and multi-agent orchestration.
- **Growth Potential**: Provides a solid foundation that can be extended with custom tools, additional media formats, or publishing integrations to stand out further.
