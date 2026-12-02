# Human in the loop (HITL) using LangGraph

## Overview

In this project, we explore Human-in-the-Loop (HITL)—one of the most important concepts for building safe, reliable, and production-ready agentic AI systems using LangGraph.

We begin with a clear, intuitive explanation of what HITL is and why fully autonomous AI systems are not enough in real-world applications. You’ll understand where AI agents struggle today—ambiguity, hallucinations, financial actions, and ethical judgment—and why human intervention is critical at key decision points.

The project covers:

- Why autonomy alone is risky in agentic AI systems
- The two core reasons HITL exists: system reliability and accountability
- How HITL improves accuracy, safety, and user trust
- Common HITL patterns such as:
- Action approval
- Output review and editing
- Ambiguity clarification
- Escalation to human agents

From there, we shift to LangGraph’s implementation of HITL, explaining the concepts of interrupt, pause-and-resume execution, checkpoints, and commands in a simple, intuitive way.

## What is Human-in-the-Loop (HITL)?

**Human-in-the-Loop (HITL)** is a design approach for AI systems where a human actively participates at **critical decision points** within an AI workflow.

Think of HITL as putting a human "checkpoint" inside an AI pipeline so that important decisions are not made autonomously by the model.

Instead of allowing models to operate with total autonomy, HITL inserts a human checkpoint into the pipeline to perform tasks such as:

- **Supervising** and guiding the model's output.
- **Approving** or rejecting important actions, especially those involving financial or sensitive data.
- **Correcting** errors or hallucinations.
- **Clarifying** ambiguities in user requests.

This approach is essential because, while AI agents are built for autonomy, current Large Language Models (LLMs) are not perfect and struggle with complex scenarios, ambiguity, and ethical judgmen. By keeping a human in the loop, developers can ensure greater **system reliability, accuracy, and accountability**, effectively balancing AI efficiency with human oversight.

![Figure 1: What is Human-in-the-Loop (HITL)?](images/what_is_human_in_the_loop_hitl.png)
_Figure 1: Conceptual overview of a Human-in-the-Loop (HITL) pipeline inserting a human checkpoint between the AI/LLM and final output to supervise, approve/reject, correct, and clarify._

---

## Why Agentic AI Needs Human Oversight?

Agentic AI systems, while powerful for autonomy, are not yet advanced enough to be fully trusted in all scenarios. Human oversight is critical for several key reasons:

- **Handling Inherent Model Limitations**: Current Large Language Models (LLMs) can misinterpret user goals, encounter ambiguities, or even hallucinate, leading to potentially incorrect outcomes. Humans can clarify these edge cases and guide the agent when it struggles.
- **Ensuring Accountability**: AI systems cannot be held accountable for mistakes, particularly in high-stakes areas like financial transactions or legal decisions. A human-in-the-loop ensures there is always a responsible party for the actions taken by the system.
- **Safety and Ethical Alignment**: Human intervention provides a safety net to supervise, approve, or correct actions before they are executed, such as preventing the accidental deletion of important files or ensuring responses are ethically sound and empathetic.

![Figure 2: Why Agentic AI Needs Human Oversight](images/why_agentic_ai_needs_human_oversight.png)
_Figure 2: Why autonomous agents require human oversight: addressing model limitations (misinterpretation, ambiguity, hallucinations), enforcing accountability in finance/legal tasks, and guaranteeing safety and ethical alignment._

---

## HITL Explained with Real-World Examples

Human-in-the-Loop (HITL) by highlighting scenarios where complete AI autonomy is insufficient.

- **Travel Ticket Booking**: A key example provided is travel booking. While an AI agent can research and find cheap flight options, a human is brought in at the final stage to approve the booking and payment.

- **Gmail's Smart Rep**ly: Another example is Gmail's smart reply feature, where an AI generates a suggested response, but it requires a user to review and authorize the email before it is sent to ensure the output is appropriate.

These examples demonstrate how human oversight is used to provide accountability and guidance in high-stakes decision-making processes.

![Figure 3: HITL Explained with Real-World Examples](images/hitl_explained_with_real_world_examples.png)
_Figure 3: Real-world HITL examples in Travel Ticket Booking (AI finds options $\to$ Human approves $\to$ Booking & Payment) and Gmail Smart Reply (AI drafts reply $\to$ Human reviews & sends)._

---

## Why Human-in-the-Loop (HITL) exists?

- To help agentic systems
- To add accountability

### Core Reasons for HITL: Accuracy & Accountability

Human-in-the-Loop (HITL) is vital for AI systems because current Large Language Models (LLMs) are not perfect and require human guidance at critical decision points. The two primary reasons for implementing HITL are:

- **Improving System Accuracy**: Models often struggle with ambiguity, misinterpreted user goals, or hallucinations. By integrating a human checkpoint, developers can correct errors, clarify ambiguous instructions, and refine model outputs, ensuring that the final result is reliable and accurate.

- **Ensuring Accountability**: AI systems cannot be held responsible for their actions. In high-stakes areas like financial transactions, legal decisions, or professional communications, it is crucial to have a human who can take ownership of the outcomes. HITL provides a necessary layer of oversight that allows humans to approve or reject sensitive actions, ensuring accountability that an AI simply cannot provide.

![Figure 4: Why Human-in-the-Loop (HITL) Exists — Accuracy & Accountability](images/why_human_in_the_loop_hitl_exists.png)
_Figure 4: The two foundational pillars of HITL: improving accuracy through human correction/refinement and adding accountability via explicit human approval/rejection._

---

## Benefits of HITL in Agentic Systems

- Accuracy
- Safety
- Ethical alignment
- Better user experience

Integrating a Human-in-the-Loop (HITL) approach in agentic AI systems provides several significant benefits, including

- **Improved Accuracy**: Humans can intervene when models struggle, reducing the risk of errors or misinterpretations.
- **Enhanced Safety**: Human oversight acts as a necessary safeguard, preventing unintended actions like the accidental deletion of important files.
- **Ethical Alignment**: Human intervention allows the AI's behavior to be aligned with company policies and values, such as ensuring responses are empathetic and tone-appropriate.
- **Better User Experience**: By using the synergy between human judgment and AI, the overall reliability and trust in the system are significantly increased.

![Figure 5: Benefits of HITL in Agentic Systems](images/benefits_of_hitl_in_agentic_systems.png)
_Figure 5: Four core benefits of combining human judgment with AI autonomy: Accuracy, Safety, Ethical Alignment, and Better User Experience._

---

## Common HITL Patterns in AI Systems

- Action Approval Pattern (Approve/Reject Before Execution)
- Output Review/Ed.it Pattern
- Ambiguity Clarification Pattern
- Escalation Pattern

Implementing Human-in-the-Loop (HITL) design involves integrating human judgment at critical decision points to ensure reliability and accountability in AI agents. Here are the most common patterns:

- **Action Approval Pattern**: This is the most common pattern where an AI agent pauses before executing a high-stakes action—such as processing a financial payment, sending an important email, or deleting files from a server—to seek explicit human permission.
- **Output Review and Edit Pattern**: The AI generates a draft, such as a blog post or social media content, and a human reviews it for quality and tone, making necessary refinements before the agent publishes it.
- **Ambiguity Clarification Pattern**: If an AI agent encounters a vague user instruction—like a request to "book tickets for next Friday" without specifying which one—the system interrupts to ask for a human to clarify the exact intent before proceeding.
- **Escalation Pattern**: Frequently used in customer support scenarios, the AI attempts to handle user requests, but if the issue is too complex or the agent feels it can no longer assist, the system escalates the conversation to a human representative.

![Figure 6: Common HITL Patterns in AI Systems](images/common_hitl_patterns_in_ai_systems.png)
_Figure 6: Four standard HITL architectural patterns: Action Approval, Output Review/Edit, Ambiguity Clarification, and Human Escalation._

---

## HITL from a LangGraph Perspective

From a LangGraph perspective, Human-in-the-Loop (HITL) is implemented primarily through two key concepts: interrupts and commands.

- When a graph encounters an interrupt, the execution flow pauses, allowing the system to save its current checkpointed state (the data at that specific point) to a database or memory . This break gives the human time to review the agent's progress or decide whether to approve an action.

- To resume the workflow, the developer uses the command function, which takes the human's input (e.g., 'yes' or 'no' approval) and injects it back into the graph. LangGraph then resumes execution exactly where it left off, using the updated state to move forward.

- This architecture allows for complex agentic workflows where human judgment acts as a critical checkpoint in the process, ensuring safety and accountability without sacrificing the power of autonomous AI agents.

![Figure 7: HITL from a LangGraph Perspective](images/hitl_from_a_langgraph_perspective.png)
_Figure 7: How LangGraph implements HITL using `interrupt()` (pause and save state to a checkpointer) and `Command(resume=...)` (resume execution and update graph state)._

---

## Conceptual Workflow: HITL with Interrupts

The conceptual workflow for implementing Human-in-the-Loop (HITL) using LangGraph relies on two primary functions: interrupt and command.

The workflow operates as follows:

- **Execution and Interruption**: As the agentic workflow executes, a developer can place an interrupt at a critical decision node. When the graph reaches this node, the execution pauses.
- **Checkpointing**: LangGraph automatically saves the current state (including relevant data like drafts or variables) using a checkpoint (often in memory or a database), ensuring no work is lost while waiting for human input.
- **Human Review**: The system sends a notification or message to the user interface, prompting the human to review the progress and provide a decision (e.g., 'yes' to approve or 'no' to reject).
- **Resuming with Command**: The front-end sends the human's input back to the back-end by re-calling the invoke function, this time accompanied by a command parameter containing the human's decision. LangGraph then retrieves the checkpointed state and resumes execution from that exact node, using the new input to determine the next step.

![Figure 8: Conceptual Workflow — HITL with Interrupts](images/conceptual_workflow_hitl_with_interrupts.png)
_Figure 8: End-to-end HITL lifecycle in LangGraph: Frontend submit $\to$ node execution hits `interrupt()` $\to$ state persisted in checkpointer $\to$ human approves/rejects $\to$ `Command(resume=...)` resumes from checkpoint._

---

## Complete Step-by-Step Code Walkthrough

This repository implements Human-in-the-Loop (HITL) across three progressive code files:

1. **`human_in_the_loop.ipynb`** — Basic node-level approval gate inside a single-node graph (`START -> chat -> END`).
2. **`chatbot_without_hitl.py`** — Baseline ReAct stock-trading CLI without HITL, demonstrating the risk of autonomous tool execution.
3. **`chatbot_with_hitl.py`** — Upgraded ReAct stock-trading CLI inserting `interrupt()` directly inside the high-stakes `purchase_stock` tool.

---

## Basic HITL Code Example in LangGraph

A basic Human-in-the-Loop (HITL) implementation in LangGraph involves two core components: an interrupt to pause execution at a decision point and a command to resume it once a human provides input.

### Core Implementation Steps:

- **Define the Interrupt**: Place the interrupt() function inside your agent node. This pauses the workflow, saves the current state (via a checkpoint), and returns a prompt or message to the user.

- **Handle Human Input**: Once the system is paused, the frontend captures the human's response (e.g., 'yes' or 'no') and sends it back to the graph using the command parameter within a new invoke call.

- **Resume Execution**: LangGraph retrieves the saved state from the checkpointer and resumes execution from the exact node where it was interrupted, using the provided command to decide how to proceed.

### Key Takeaway:

By using an in-memory saver for checkpointing, you maintain the system's state across multiple invoke calls, ensuring that the human's feedback is seamlessly integrated into the agent's logic.

![Figure 9: Basic HITL Code Example in LangGraph](images/basic_hitl_code_example_in_langgraph.png)
_Figure 9: Visual summary of the minimal single-node HITL pattern (`Start -> Chat (Interrupt) -> End`) showing `interrupt("Approve?")` pausing for human Yes/No input and resuming via `Command`._

### Part 1: Basic Node-Level HITL (`human_in_the_loop.ipynb`)

This notebook illustrates the simplest HITL pattern: gating an LLM node before it answers a user prompt.

#### Step 1: Imports, `.env` Setup & Dual LLM Configuration

```python
import os
from typing import Annotated, TypedDict

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import AnyMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGSMITH_PROJECT"] = "LangGraph HITL Chatbot"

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

#### Step 2: Defining `ChatState` and an Interrupt-Gated `chat_node`

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):

    decision = interrupt({
        "type": "approval",
        "reason": "Model is about to answer a user question.",
        "question": state["messages"][-1].content,
        "instruction": "Approve this question? yes/no"
    })

    if decision["approved"] == 'no':
        return {"messages": [AIMessage(content="Not approved.")]}

    else:
        response = llm.invoke(state["messages"])
        return {"messages": [response]}
```

- **How `interrupt({...})` Works Here**: When `chat_node` runs, LangGraph suspends execution immediately at `interrupt(...)`, persists the graph state using the checkpointer, and attaches the dictionary payload under `result['__interrupt__']`.
- **Re-Execution Semantics on Resume**: When resumed with `Command(resume=...)`, LangGraph restarts the interrupted node (`chat_node`) from the beginning of the node, with `interrupt(...)` returning the human's resume value (`decision`) instead of raising an interrupt again.

#### Step 3: Compiling with `MemorySaver` (Mandatory for Interrupts)

```python
# 3. Build the graph: START -> chat -> END
builder = StateGraph(ChatState)

builder.add_node("chat", chat_node)

builder.add_edge(START, "chat")
builder.add_edge("chat", END)

# Checkpointer is required for interrupts
checkpointer = MemorySaver()

# Compile the app
app = builder.compile(checkpointer=checkpointer)
```

- **Why a Checkpointer Is Mandatory**: Without a checkpointer (`MemorySaver` or `SqliteSaver`), LangGraph cannot persist paused graph state across separate `.invoke()` calls, and calling `interrupt()` will fail at runtime.

#### Step 4: Two-Phase Invocation (Pause $\to$ Inspect $\to$ Resume with `Command`)

```python
# Create a new thread id for this conversation
config = {"configurable": {"thread_id": '1234'}}

# ---- STEP 1: user asks a question ----
initial_input = {
    "messages": [
        ("user", "Explain gradient descent in very simple terms.")
    ]
}

# Invoke the graph for the first time (pauses at interrupt)
result = app.invoke(initial_input, config=config)

# Extract the interrupt prompt payload sent by chat_node
message = result['__interrupt__'][0].value
user_input = input(f"\nBackend message - {message} \n Approve this question? (y/n): ")

# Resume the graph with the approval decision
final_result = app.invoke(
    Command(resume={"approved": user_input}),
    config=config,
)
print(final_result["messages"][-1].content)
```

- **Thread Isolation**: Both `.invoke()` calls must share the exact same `thread_id` (`"1234"`) so LangGraph resumes the paused snapshot rather than starting a fresh run.

![Figure 10: Compiled Node-Level HITL StateGraph (`human_in_the_loop.ipynb`)](images/human_in_the_loop_graph.png)
_Figure 10: Compiled sequential LangGraph topology (`__start__ -> chat -> __end__`) backing the node-level approval workflow._

#### Interactive Notebook Execution & Approval Branching

![Figure 11: Notebook Paused at `interrupt()` Prompting User Approval](images/hitl_using_langgraph_notebook_demo_1.png)
_Figure 11: Invoking `app` with `"Explain gradient descent in very simple terms."` pauses at `interrupt(...)`, displaying the backend approval dictionary inside VS Code's interactive prompt._

![Figure 12: Submitting `"no"` to Reject the Request](images/hitl_using_langgraph_notebook_demo_2.png)
_Figure 12: Entering `"no"` into the prompt input captures the rejection decision before resuming the graph._

![Figure 13: Resumed Output After Rejection (`Not approved.`)](images/hitl_using_langgraph_notebook_demo_3.png)
_Figure 13: Passing `Command(resume={"approved": user_input})` resumes `chat_node`, short-circuits the LLM call, and prints `Not approved.`._

![Figure 14: Re-Invoking the Graph and Triggering the Approval Prompt](images/hitl_using_langgraph_notebook_demo_4.png)
_Figure 14: Re-running the question triggers the same checkpointed approval gate again._

![Figure 15: Submitting `"yes"` to Approve LLM Execution](images/hitl_using_langgraph_notebook_demo_5.png)
_Figure 15: Entering `"yes"` approves the request for downstream synthesis._

![Figure 16: Resumed Output After Approval (Full LLM Explanation)](images/hitl_using_langgraph_notebook_demo_6.png)
_Figure 16: Resuming with `approved: "yes"` proceeds to `llm.invoke()` and prints the full plain-text explanation of gradient descent._

#### LangSmith Observability Traces (`LangGraph HITL Chatbot`)

![Figure 17: LangSmith Projects Dashboard — `LangGraph HITL Chatbot`](images/hitl_using_langgraph_langsmith_notebook_trace_1.png)
_Figure 17: LangSmith tracing panel listing the `LangGraph HITL Chatbot` project with 4 recorded runs across both interrupt/resume cycles._

![Figure 18: LangSmith Traces Table for `human_in_the_loop.ipynb`](images/hitl_using_langgraph_langsmith_notebook_trace_2.png)
_Figure 18: Traces table capturing all four execution steps: initial pause (`1.85s`), `"no"` resume (`0.01s`), second pause (`0.01s`), and approved `"yes"` resume (`2.05s`)._

![Figure 19: Thread Turn 1 — Initial Question Entering the Graph](images/hitl_using_langgraph_langsmith_notebook_trace_3.png)
_Figure 19: Inspecting Turn 1 (`thread_id: 1234`, `1.85s`) displaying the incoming user prompt prior to interruption._

![Figure 20: Turn 1 `chat` Node — `GraphInterrupt` Exception Captured](images/hitl_using_langgraph_langsmith_notebook_trace_4.png)
_Figure 20: Drilling into Turn 1's `chat` span (`1.76s`) shows `Interrupted Run GraphInterrupt` holding the structured `approval` payload._

![Figure 21: Turn 2 Resume Payload (`approved: no`)](images/hitl_using_langgraph_langsmith_notebook_trace_5.png)
_Figure 21: Turn 2 (`0.01s`) receives `Command(resume={"approved": "no"})` directly inside the LangGraph root input._

![Figure 22: Turn 2 `chat` Node — Early Return (`Not approved.`)](images/hitl_using_langgraph_langsmith_notebook_trace_6.png)
_Figure 22: Turn 2's `chat` node returns `AI: Not approved.` in `0.00s` without calling `ChatGoogleGenerativeAI`, saving tokens and cost._

![Figure 23: Turn 3 — Second Invocation Prior to Approval](images/hitl_using_langgraph_langsmith_notebook_trace_7.png)
_Figure 23: Turn 3 (`0.01s`) submits the question a second time on the persistent thread._

![Figure 24: Turn 3 `chat` Node — Second `GraphInterrupt` Pause](images/hitl_using_langgraph_langsmith_notebook_trace_8.png)
_Figure 24: Turn 3's `chat` span pauses cleanly with `GraphInterrupt` awaiting human decision._

![Figure 25: Turn 4 Resume Payload (`approved: yes`)](images/hitl_using_langgraph_langsmith_notebook_trace_9.png)
_Figure 25: Turn 4 (`2.05s`) injects `resume: {approved: "yes"}` via `Command` to resume execution._

![Figure 26: Turn 4 `chat` Node — Approved Input Context & Output](images/hitl_using_langgraph_langsmith_notebook_trace_10.png)
_Figure 26: Turn 4's `chat` node (`2.05s`) executes `ChatGoogleGenerativeAI` (`gemini-2.5-flash`, `284` tokens) and returns the final response._

![Figure 27: Turn 4 `ChatGoogleGenerativeAI` Child Span](images/hitl_using_langgraph_langsmith_notebook_trace_11.png)
_Figure 27: Inspecting the `ChatGoogleGenerativeAI` span inside Turn 4 shows the complete foggy-mountain gradient descent analogy generated after approval._

---

## Advanced Example: HITL in a Tool-Using Chatbot

An advanced implementation of Human-in-the-Loop (HITL) within a tool-using chatbot. This setup allows the bot to perform tasks like checking stock prices and executing hypothetical stock purchases while ensuring critical actions have human oversight.

### Key Components of the Advanced Workflow:

- **Tool Integration**: The chatbot is equipped with two specific tools: one for retrieving real-time stock prices and a secondary, dummy tool for executing stock purchases.
- **The Risk of Autonomy**: Without HITL, an agent might execute a high-stakes request—such as purchasing shares—without verifying the user's intent, potentially leading to financial errors or misinterpretation of company names.
- **HITL Implementation**: By inserting an interrupt function directly into the purchase tool's logic, the system forces a pause. This requires the user to manually provide a 'yes' or 'no' command before the action proceeds.
- **Resumption**: Once the user inputs their decision, the command function re-invokes the graph with the human's choice, allowing the agent to either complete the purchase or cancel the request based on that explicit feedback.

![Figure 28: Advanced Example — HITL in a Tool-Using Chatbot](images/advanced_example_hitl_in_a_tool_using_chatbot.png)
_Figure 28: Tool-level HITL architecture where `get_stock_price` executes autonomously while `purchase_stock` triggers `interrupt()`, saves checkpoint state, and resumes execution or cancellation after explicit human approval._

### Part 2: Baseline Stock Bot Without HITL (`chatbot_without_hitl.py`)

Before adding a human approval checkpoint, `chatbot_without_hitl.py` demonstrates a standard ReAct tool-calling CLI agent that executes stock purchases autonomously without asking confirmation.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   BASELINE WORKFLOW (WITHOUT HITL)                          │
└─────────────────────────────────────────────────────────────────────────────┘
  User: "Buy 10 shares of AAPL"
         │
         ▼
  `chat_node` (LLM emits tool call: `purchase_stock(symbol="AAPL", quantity=10)`)
         │
         ▼  (tools_condition -> "tools")
  `ToolNode` immediately executes `purchase_stock` -> returns {"status": "success"}
         │
         ▼
  `chat_node` confirms purchase — ZERO human approval checkpoint!
```

#### Complete Code & Tool Analysis (`chatbot_without_hitl.py`)

```python
import os
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from dotenv import load_dotenv
import requests

os.environ["LANGSMITH_PROJECT"] = "LangGraph without HITL Chatbot"

_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()
os.environ["LANGSMITH_PROJECT"] = "LangGraph HITL Chatbot"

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

# -------------------
# 2. Tools
# -------------------
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    r = requests.get(url)
    return r.json()

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    NOTE: This is a mock implementation:
    - No real brokerage API is called.
    - It simply returns a confirmation payload.
    """
    return {
        "status": "success",
        "message": f"Purchase order placed for {quantity} shares of {symbol}.",
        "symbol": symbol,
        "quantity": quantity,
    }

tools = [get_stock_price, purchase_stock]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Nodes
# -------------------
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)

# -------------------
# 5. Checkpointer (in-memory)
# -------------------
memory = MemorySaver()

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=memory)

# -------------------
# 7. Simple usage example (CLI)
# -------------------
if __name__ == "__main__":
    print("📈 Stock Bot with Tools (get_stock_price, purchase_stock)")
    print("Type 'exit' to quit.\n")

    thread_id = "demo-thread"

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in {"exit", "quit"}:
            print("Goodbye!")
            break

        state = {"messages": [HumanMessage(content=user_input)]}

        result = chatbot.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )

        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.text}\n")
```

- **The Risk**: If a user asks a vague question or the LLM misunderstands quantities/tickers, `purchase_stock` executes immediately inside `ToolNode` with zero human verification.

![Figure 29: Baseline Stock Bot ReAct Graph (`chatbot_without_hitl.py`)](images/chatbot_without_hitl_graph.png)
_Figure 29: Cyclic ReAct workflow (`__start__ -> chat_node <-> tools -> __end__`) connecting `get_stock_price` and the unguarded mock `purchase_stock` tool._

#### Terminal Demonstration & LangSmith Traces (`LangGraph without HITL Chatbot`)

![Figure 30: Terminal Execution of `chatbot_without_hitl.py`](images/hitl_using_langgraph_without_hitl_cli_demo_1.png)
_Figure 30: CLI session showing `"What is the stock price of Apple?"` (`$351.19`) followed by `"Purchase 10 stocks"` executing immediately with zero confirmation checkpoint._

![Figure 31: LangSmith Dashboard — `LangGraph without HITL Chatbot`](images/hitl_using_langgraph_langsmith_without_hitl_trace_1.png)
_Figure 31: LangSmith project dashboard displaying `LangGraph without HITL Chatbot` (`5 traces`)._

![Figure 32: Traces Table — Baseline ReAct Executions](images/hitl_using_langgraph_langsmith_without_hitl_trace_2.png)
_Figure 32: Traces list showing all baseline runs including `Purchase 10 stocks` completing in `1.07s` without any pause._

![Figure 33: Turn 1 Greeting Waterfall (`Hi`)](images/hitl_using_langgraph_langsmith_without_hitl_trace_3.png)
_Figure 33: Turn 1 (`1.38s`, `174` tokens) routes directly from `chat_node` to `__end__` via `tools_condition` without calling any tools._

![Figure 34: Multi-Turn Thread Overview (`thread_id: demo-thread`)](images/hitl_using_langgraph_langsmith_without_hitl_trace_4.png)
_Figure 34: Thread waterfall view across all four turns highlighting runtime metadata (`thread_id: demo-thread`) and tool latencies._

![Figure 35: Turn 2 Greeting Confirmation Waterfall](images/hitl_using_langgraph_langsmith_without_hitl_trace_5.png)
_Figure 35: Turn 2 (`1.10s`) showing standard conversational output on the active thread._

![Figure 36: Turn 3 Tool Call — `get_stock_price("AAPL")`](images/hitl_using_langgraph_langsmith_without_hitl_trace_6.png)
_Figure 36: Turn 3 (`2.85s`, `703` tokens) executes `get_stock_price("AAPL")` (`1.12s`) via Alpha Vantage and summarizes `$351.19`._

![Figure 37: Turn 4 Autonomous Tool Call — `purchase_stock("AAPL", 10)`](images/hitl_using_langgraph_langsmith_without_hitl_trace_7.png)
_Figure 37: Turn 4 (`1.07s`) routes straight into `tools` and completes `purchase_stock(symbol="AAPL", quantity=10)` (`0.00s`) without waiting for human approval._

---

### Part 3: Production Tool-Level HITL Chatbot (`chatbot_with_hitl.py`)

In `chatbot_with_hitl.py`, we protect the high-stakes action (`purchase_stock`) while letting low-risk read-only tools (`get_stock_price`) run autonomously without unnecessary interruptions.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   TOOL-LEVEL HITL WORKFLOW (WITH HITL)                      │
└─────────────────────────────────────────────────────────────────────────────┘
  User: "Check TSLA stock price" ──► `get_stock_price("TSLA")` runs immediately
                                     (no interrupt -> smooth UX)

  User: "Buy 10 shares of AAPL"
         │
         ▼
  `chat_node` -> calls `purchase_stock("AAPL", 10)`
         │
         ▼
  `interrupt("Approve buying 10 shares of AAPL? (yes/no)")` PAUSES graph
         │
         ├── CLI detects `result.get("__interrupt__", [])`
         ├── Prompts human: `HITL: Approve buying 10 shares of AAPL? (yes/no)`
         └── Resumes via `chatbot.invoke(Command(resume=decision), config=...)`
                │
                ├── If `decision == "yes"` -> {"status": "success", ...}
                └── Else                  -> {"status": "cancelled", ...}
```

#### Step 1: Configuration & Adding `interrupt()` Inside the `@tool` (`purchase_stock`)

At startup, `chatbot_with_hitl.py` configures LangSmith observability (`os.environ["LANGSMITH_PROJECT"] = "LangGraph with HITL Chatbot"`), loads `.env`, initializes `gemini-2.5-flash` (with commented `gpt-4o-mini` fallback), and inserts `interrupt()` directly inside `purchase_stock`:

```python
os.environ["LANGSMITH_PROJECT"] = "LangGraph with HITL Chatbot"

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }

    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }
```

- **Selective Gating**: `get_stock_price` remains completely uninterrupted for read-only lookups, whereas `purchase_stock` blocks at `interrupt(...)` until an explicit `"yes"` confirmation is injected.

#### Step 2: Inspecting `__interrupt__` and Resuming in the CLI Loop

```python
# -------------------
# 7. Simple usage example (CLI with HITL)
# -------------------
if __name__ == "__main__":

    # Use a fixed thread_id so the conversation is persisted in memory
    thread_id = "demo-thread"

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Build initial state for this turn
        state = {"messages": [HumanMessage(content=user_input)]}

        # Run the graph (may hit an interrupt)
        result = chatbot.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )

        # Check for HITL interrupt from purchase_stock
        interrupts = result.get("__interrupt__", [])

        if interrupts:
            # Our interrupt payload is the string we passed to interrupt(...)
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            # Resume graph with the human decision ("yes" / "no" / whatever)
            result = chatbot.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}},
            )

        # Get the latest message from the assistant
        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.text}\n")
```

- **Why Check `result.get("__interrupt__", [])`?**: Normal chat turns and `get_stock_price` queries do not produce an `__interrupt__` key, so the loop immediately prints `last_msg.text` (cleanly extracting plain text even when models return structured content blocks with signatures). Only when `purchase_stock` triggers `interrupt(...)` does the CLI prompt the user and send `Command(resume=decision)` on the same `thread_id`.

#### Terminal Demonstration & LangSmith Traces (`LangGraph with HITL Chatbot`)

![Figure 38: Terminal Execution of `chatbot_with_hitl.py` (Approve & Decline Flows)](images/hitl_using_langgraph_with_hitl_cli_demo_1.png)
_Figure 38: Complete HITL CLI session demonstrating read-only lookups (`AAPL` `$351.19`, `GOOGL` `$299.98`) running uninterrupted, approving 10 AAPL shares (`yes`), and declining 20 GOOGL shares (`no`)._

![Figure 39: LangSmith Projects Dashboard — `LangGraph with HITL Chatbot`](images/hitl_using_langgraph_langsmith_with_hitl_trace_1.png)
_Figure 39: LangSmith tracing panel displaying `LangGraph with HITL Chatbot` alongside the baseline and notebook projects._

![Figure 40: Traces Table — Pausing & Resuming Across 7 Trace Runs](images/hitl_using_langgraph_langsmith_with_hitl_trace_2.png)
_Figure 40: Traces table illustrating how interrupted runs pause with empty `ai: ""` output (`1.19s` for AAPL, `0.84s` for GOOGL) and complete in subsequent `Command(resume=...)` runs (`0.64s` and `0.63s`)._

![Figure 41: Thread Turn 1 — Direct Greeting Without Tools](images/hitl_using_langgraph_langsmith_with_hitl_trace_3.png)
_Figure 41: Turn 1 (`1.26s`, `183` tokens) handles `"Hi"` directly in `chat_node` without triggering any tools._

![Figure 42: Thread Turn 2 — Read-Only `get_stock_price("AAPL")`](images/hitl_using_langgraph_langsmith_with_hitl_trace_4.png)
_Figure 42: Turn 2 (`3.23s`, `1.079K` tokens) autonomously calls `get_stock_price("AAPL")` and responds with `$351.19` with zero human friction._

![Figure 43: Thread Turn 3 — Interrupted Call to `purchase_stock("AAPL", 10)`](images/hitl_using_langgraph_langsmith_with_hitl_trace_5.png)
_Figure 43: Turn 3 (`1.19s`) invokes `purchase_stock(symbol="AAPL", quantity=10)`, hitting `interrupt()` inside `tools` and pausing execution (`ai: ""`)._

![Figure 44: Thread Turn 4 — Resumed Execution After Human Approval (`yes`)](images/hitl_using_langgraph_langsmith_with_hitl_trace_6.png)
_Figure 44: Turn 4 (`0.64s`, `1.044K` tokens) resumes via `Command(resume="yes")`, executes `purchase_stock` (`"status": "success"`), and loops to `chat_node` to confirm the order._

![Figure 45: Thread Turn 5 — Read-Only `get_stock_price("GOOGL")`](images/hitl_using_langgraph_langsmith_with_hitl_trace_7.png)
_Figure 45: Turn 5 (`2.22s`, `1.331K` tokens) fetches Alphabet/Google (`GOOGL`) stock price (`$299.98`) uninterrupted on the same thread._

![Figure 46: Thread Turn 6 — Interrupted Call to `purchase_stock("GOOGL", 20)`](images/hitl_using_langgraph_langsmith_with_hitl_trace_8.png)
_Figure 46: Turn 6 (`0.84s`) intercepts `"Purchase 20 stocks of Google"` via `chat_node` (`tools_condition` $\to$ `tools`) and pauses before purchase execution._

![Figure 47: Thread Turn 7 — Resumed Execution After Human Rejection (`no`)](images/hitl_using_langgraph_langsmith_with_hitl_trace_9.png)
_Figure 47: Turn 7 (`0.63s`, `888` tokens) resumes via `Command(resume="no")`, causing `purchase_stock` to return `"status": "cancelled"` and confirming the 20-share GOOGL order was declined._

---

## Comparison: Node-Level vs. Tool-Level HITL Architecture

| Dimension                     | `human_in_the_loop.ipynb` (Node-Level)  | `chatbot_without_hitl.py` (Baseline) | `chatbot_with_hitl.py` (Tool-Level)              |
| :---------------------------- | :-------------------------------------- | :----------------------------------- | :----------------------------------------------- |
| **Graph Topology**            | `START -> chat -> END`                  | `START -> chat_node <-> tools`       | `START -> chat_node <-> tools`                   |
| **Interrupt Placement**       | Inside `chat_node` (runs on every turn) | None                                 | Inside `@tool purchase_stock` (high-stakes only) |
| **Read-Only Operations**      | Requires approval before answering      | Executes immediately                 | `get_stock_price` executes without friction      |
| **High-Stakes Action Safety** | Blocks before LLM call                  | Immediate unverified execution       | Pauses until human returns `"yes"` via `Command` |
| **Resume Payload**            | Dict (`{"approved": user_input}`)       | N/A                                  | String (`"yes"` / `"no"`)                        |

---

## Prerequisites & Installation Guide

### 1. Python Environment

Ensure Python 3.10+ is installed (verified on Python 3.14 on Windows).

### 2. Dependency Installation

```bash
pip install langgraph langchain-core langchain-google-genai langchain-openai
pip install python-dotenv requests
```

### 3. Environment Variables Configuration (`.env`)

Create a `.env` file inside `20_Human_in_the_loop_HITL_using_LangGraph/.env`:

```env
GOOGLE_API_KEY='your_google_api_key_here'
GEMINI_API_KEY='your_google_api_key_here'
# OPENAI_API_KEY='your_openai_api_key_here'
```

---

## How to Run the Application

### Option 1: Run the Jupyter Notebook (`human_in_the_loop.ipynb`)

1. Open [`human_in_the_loop.ipynb`](human_in_the_loop.ipynb) in VS Code or Jupyter.
2. Run each cell sequentially—when prompted at Cell 10, enter `yes` or `no` to resume the paused graph via `Command(resume=...)`.

### Option 2: Compare CLI Agents (`chatbot_without_hitl.py` vs. `chatbot_with_hitl.py`)

Run either CLI script from inside `20_Human_in_the_loop_HITL_using_LangGraph/`:

```powershell
# Baseline (no confirmation before purchase)
python chatbot_without_hitl.py

# HITL-protected (asks confirmation before purchase_stock executes)
python chatbot_with_hitl.py
```

Example interaction in `chatbot_with_hitl.py`:

- Ask: _"What is the stock price of Apple?"_ $\to$ Runs `get_stock_price("AAPL")` directly with zero interruption.
- Ask: _"Buy 5 shares of AAPL"_ $\to$ Pauses and prints `HITL: Approve buying 5 shares of AAPL? (yes/no)`. Enter `yes` to confirm or `no` to cancel cleanly.

---

## Troubleshooting & Common Pitfalls

| Issue                                                        | Root Cause                                                                                         | Solution                                                                                                           |
| :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- |
| `ValueError: No checkpointer set` when calling `interrupt()` | Compiling the graph without passing `checkpointer=MemorySaver()` (or `SqliteSaver`).               | Always compile HITL graphs with a persistent or in-memory checkpointer (`graph.compile(checkpointer=memory)`).     |
| Graph starts over instead of resuming from `interrupt()`     | Passing a different `thread_id` (or omitting `config`) when calling `invoke(Command(resume=...))`. | Pass the exact same `config={"configurable": {"thread_id": thread_id}}` used in the initial turn.                  |
| Side effects run twice inside an interrupted node/tool       | LangGraph re-executes the entire node/tool from the start upon `Command(resume=...)`.              | Place non-idempotent API calls or database mutations **after** `interrupt(...)` rather than before it.             |
| `DefaultCredentialsError` on startup                         | Missing `.env` lookup relative to script path on Windows.                                          | Load `.env` via `Path(__file__).parent / ".env"` and pass `google_api_key` explicitly to `ChatGoogleGenerativeAI`. |

---

## Key Takeaways and Final Thoughts

The implementation of Human-in-the-Loop (HITL) patterns in LangGraph is a fundamental approach for creating safe, reliable, and production-ready agentic AI systems. By integrating human oversight at critical decision points, developers can mitigate risks associated with model hallucinations, ambiguity, and high-stakes actions.

### Key Takeaways and Technical Concepts:

- **Interrupts**: These act as pauses within the agent's execution flow, allowing for necessary human intervention before sensitive operations are performed.
- **Checkpoints**: By saving the system's current state in a database or memory during an interrupt, LangGraph ensures that no progress is lost, maintaining data integrity while awaiting human input.
- **Commands**: Once a human provides feedback (such as 'yes' or 'no' for approval), the command function is used to inject this decision back into the workflow, allowing LangGraph to resume execution seamlessly from the point of interruption.

### Final Thoughts:

- Implementing HITL is not just about error correction; it is a design philosophy that adds accountability to AI agents in domains like finance or automated communication.
- The modular nature of LangGraph makes this pattern intuitive and highly scalable, enabling developers to build sophisticated systems where human judgment and AI autonomy work in synergy.
