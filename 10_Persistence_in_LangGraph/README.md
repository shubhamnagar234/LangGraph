# Persistence in LangGraph | Time Travel in LangGraph

## What is Persistence in LangGraph?

- **Persistence** in LangGraph refers to the ability to **save and restore the state of a workflow over time**.
- Normally, once a graph finishes execution using `.invoke()`, all data stored in its state is erased from RAM and becomes inaccessible.
- Persistence changes this by saving the state — including all intermediate values and the final output — into a database, so you can retrieve it later, resume interrupted workflows, or even travel back to previous points in execution.
- This approach is essential for building chatbots, fault-tolerant pipelines, human-in-the-loop systems, and any long-running workflow.

![Persistence in LangGraph](images/concept_of_graph_and_state.png)

## Why Persistence?

- Persistence gives your workflows the ability to remember what happened in the past.
- It's like having a "save point" — if something goes wrong, you resume from the last checkpoint instead of starting over.
- Persistence means storing all intermediate state values at every superstep of the graph's execution.
- This makes your workflow fault-tolerant, memory-enabled, and able to continue exactly where it left off.
- It powers chatbot memory, allowing users to resume past conversations using a unique `thread_id`.
- It enables **Human-in-the-Loop** patterns, where a workflow pauses and waits for human input without losing state.
- It enables **Time Travel**, allowing developers to jump back to any past checkpoint and re-run the workflow from that point.

## Speciality of Persistence

The unique power of Persistence in LangGraph is that it doesn't just save the final output — it captures and stores **all intermediate values** of the state at every superstep of the graph's execution. This unlocks four major capabilities:

- **Short-Term Memory**: Store conversation history to build resumable chatbots.
- **Fault Tolerance**: Resume from exact failure point without restarting from scratch.
- **Human-in-the-Loop**: Pause and wait for human feedback while preserving state.
- **Time Travel**: Navigate back to specific checkpoints to debug, modify, or replay.

## Key Concepts

### Checkpointers

- A **Checkpointer** is a core component that divides a graph's execution into checkpoints at every superstep, saving the state to a database at each point.
- In implementation, you define a checkpointer (e.g., `InMemorySaver` for local dev) and pass it when compiling your graph.
- For production, use persistent databases like PostgreSQL or Redis.

![Checkpointers in Persistence](images/checkpointers_in_persistence1.png)

![Checkpointers in Persistence (Detail)](images/checkpointers_in_persistence2.png)

### Threads

- **Threads** use unique `thread_id` values to distinguish between multiple separate executions of a workflow.
- `thread_id = "user_01"` saves User 1's conversation; `thread_id = "user_02"` saves User 2's — they don't affect each other.
- This is how persistent chatbots remember different users separately.

![Threads in Persistence](images/threads_in_persistence.png)

## Building Chatbots

Building chatbots in LangGraph heavily relies on the Persistence feature to handle conversation history effectively.

- **Memory and Continuity**: Unlike standard workflows where data is erased after execution, persistence allows you to store the entire interaction history in a database. This enables features like resuming past conversations.
- **The Role of Threads**: To manage multiple users or separate sessions, LangGraph uses threads. Each conversation is assigned a unique `thread_id`. When a user wants to continue a previous chat, you simply fetch the messages associated with that specific thread ID.
- **State Management**: The chatbot's state (containing the exchange of messages between the AI and the human) is saved at every checkpoint, preserving conversation context ready to be loaded at any time.

![Building Chatbots with Persistence](images/building_chatbots.png)

## Example of Checkpointer in Persistence

A practical example of using a Checkpointer in LangGraph is the `MemorySaver` / `InMemorySaver` class, primarily used for local development and demonstration purposes.

- **Importing**: Import `InMemorySaver` from `langgraph.checkpoint.memory`.
- **Instantiation**: Create an instance of the checkpointer object.
- **Compilation**: Pass this checkpointer into the graph's `compile()` method.

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
workflow = graph.compile(checkpointer=checkpointer)
```

- This simple setup instructs LangGraph to automatically save all intermediate and final state values into memory at every superstep.
- While `InMemorySaver` is ideal for testing, production environments use persistent databases like **PostgreSQL** or **Redis** to ensure data survives after the program stops.

![Example of Checkpointer in Persistence](images/examples_checkpointers_in_persistence.png)

## Benefits of Persistence

Persistence in LangGraph provides four primary benefits that significantly enhance the capabilities of LLM-based workflows

![Benefits of Persistence](images/benefits_in_persistence.png)

### Short-Term Memory

In LangGraph, **Short-Term Memory** refers to the system's ability to maintain context during interactions by storing conversation history in a database.

- **Persistence as the Foundation**: This capability relies entirely on the persistence feature. Without storing interaction data, a chatbot cannot remember past messages.
- **Resuming Conversations**: By leveraging persistent state, users can pause an interaction and resume their past conversation exactly where it left off — a fundamental requirement for high-quality chatbots.
- **Practical Implementation**: States are saved and retrieved across different threads, ensuring that the model maintains continuity throughout the entire session.

![Short-Term Memory](images/short_term_memory.png)

### Fault Tolerance

**Fault Tolerance** ensures that if a workflow crashes — due to server downtime or API failures — you do not lose progress or need to restart from the beginning.

- **Checkpointing Mechanism**: By saving the state at every intermediate superstep, the system keeps a full record of all progress made up to the point of failure.
- **Resumption**: When a crash occurs, re-triggering the workflow with the same `thread_id` causes the system to recognize the last successful checkpoint and resume execution from there.
- **Reliability**: Critical for long-running or complex LLM-based workflows, providing a robust way to handle unexpected errors gracefully.

![Fault Tolerance](images/fault_tolerance.png)

### Human-in-the-Loop (HITL)

**Human-in-the-Loop (HITL)** is a workflow pattern that allows for human intervention or approval at specific stages of an automated process.

- **Mechanism**: When the workflow reaches a point requiring human input (e.g., approving a social media post before publishing), LangGraph interrupts and suspends execution.
- **The Role of Persistence**: Because the workflow is saved at checkpoints, it can remain idle indefinitely without losing state information. Once the human provides input, the system retrieves the saved state and resumes exactly where it left off.
- **Use Cases**: Automated agents, business approval workflows, content moderation, multi-step pipelines where human review is needed before proceeding.

![Human in the Loop](images/human_in_the_loop.png)

### Time Travel

**Time Travel** is a powerful debugging and development feature that allows you to replay or revisit previous states of your workflow execution.

- **Mechanism**: Because persistence stores every intermediate state at specific checkpoints, you can use a `checkpoint_id` to jump back to any point in the workflow's history.
- **Re-execution**: Once you've jumped to a specific checkpoint using `get_state()`, you can invoke the workflow from that point forward, re-running remaining nodes.
- **State Modification**: You can use `update_state()` to modify the state at a specific checkpoint, creating a new branch in your execution history for experimenting with alternative scenarios.

![Time Travel in LangGraph](images/time_travel.png)

---

## Example 1: Building a Joke Generator Using LangGraph: A Step-by-Step Guide(with LLM)

### What We're Building

We're building a simple joke generator and explainer using:

- A Large Language Model (LLM)
- LangGraph to organize the workflow
- `InMemorySaver` for persistence (checkpointing)

This app will:

- Take a **topic** as input.
- Generate a **joke** about that topic.
- Generate an **explanation** of the joke.
- Save everything as persistent state under a `thread_id`.
- Allow us to inspect the full state history and use **Time Travel** to jump to any past checkpoint.

![Joke Generator Workflow](images/code_workflow.png)

![Joke Generator Workflow (with Example)](images/code_workflow_with_example.png)

### Understanding the Workflow: A Visual Breakdown

**START**

- The workflow begins here — the entry point where you provide the input topic.

**generate_joke**

- The LLM generates a joke on the given topic.
- Stores the result in the `joke` field of the state.

**generate_explanation**

- The LLM reads the generated joke from state and writes an explanation for it.
- Stores the result in the `explanation` field.

**END**

- The workflow ends. The final state (topic, joke, explanation) is saved under the `thread_id`.

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict
from dotenv import load_dotenv
```

- **LLM Integration**: We import `ChatGoogleGenerativeAI` to power our joke generator and explainer.
- **Core Tools**: We pull in standard `langgraph` components to structure the workflow graph.
- **Persistence**: We import `InMemorySaver` from `langgraph.checkpoint.memory` — this is the checkpointer that saves state in RAM.

### 2: Configure Environment Variables

```python
load_dotenv()
```

- **API Keys**: We define our API keys in a `.env` file (e.g. `GEMINI_API_KEY`, `OPENAI_API_KEY`).
- **Loading**: We use `dotenv.load_dotenv()` to securely load these credentials into our application's environment.

### 3: Initialize the LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- **Model Selection**: We initialize the Gemini 2.5 Flash model using `ChatGoogleGenerativeAI`.
- **Flexibility**: The commented-out OpenAI alternative makes it easy to switch providers.

### 4: Define the State (JokeState)

```python
# 1. Define the state
class JokeState(TypedDict):

    topic: str
    joke: str
    explanation: str
```

- **State Definition**: `JokeState` holds the input topic, the generated joke, and its explanation.
- **Shared Memory**: Every node in the workflow reads from and writes to this state, passing data forward automatically.

### 4: Build the Graph

```python
graph = StateGraph(JokeState)
```

- **Initialization**: We start by creating a `StateGraph` object tied to our `JokeState` schema.

### 5: Define Your Workflow Nodes (Functions)

- **generate_joke**

```python
# 2. Define generate_joke
def generate_joke(state: JokeState) -> JokeState:

    prompt = f'generate a joke on the topic {state["topic"]}'
    response = llm.invoke(prompt).content

    return {'joke': response}
```

- **Action**: Takes the topic from the state and asks the LLM to generate a joke.
- **State Update**: Returns only the `joke` key, which LangGraph automatically merges back into the overall state.

- **generate_explanation**

```python
# 3. Define generate_explanation
def generate_explanation(state: JokeState) -> JokeState:

    prompt = f'write an explanation for the joke - {state["joke"]}'
    response = llm.invoke(prompt).content

    return {'explanation': response}
```

- **Action**: Reads the joke from the state and asks the LLM to explain it in plain language.
- **State Update**: Returns only the `explanation` key, which updates the state.

### 7: Build the LangGraph Workflow

```python
graph.add_node('generate_joke', generate_joke)
graph.add_node('generate_explanation', generate_explanation)

graph.add_edge(START, 'generate_joke')
graph.add_edge('generate_joke', 'generate_explanation')
graph.add_edge('generate_explanation', END)

checkpointer = InMemorySaver()

workflow = graph.compile(checkpointer=checkpointer)
```

- **Nodes**: We register our two functions as nodes in the graph.
- **Edges**: We define the sequential flow: `START` → `generate_joke` → `generate_explanation` → `END`.
- **Persistence**: We create an `InMemorySaver` and pass it to `graph.compile(checkpointer=checkpointer)`. This is all it takes to enable persistence!

### 8: Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Building a Joke Generator Using LangGraph: A Step-by-Step Guide(with LLM) Graph](images/building_a_joke_generator_using_langgraph_graph.png)

### 9: Execute the Workflow (Thread 1)

```python
config1 = {"configurable": {"thread_id": "1"}}
workflow.invoke({'topic':'pizza'}, config=config1)
```

- **Configuration**: We define a `config` dict with a `thread_id`. This ID uniquely identifies this execution's saved state in the checkpointer.
- **Invocation**: We pass a topic and the config. The workflow runs both nodes and returns the final state.
- **Persistence**: After execution, the state is saved under `thread_id = "1"`.

### 10: Inspect the Saved State

```python
workflow.get_state(config1)
```

```python
list(workflow.get_state_history(config1))
```

- **get_state()**: Fetches the **final** saved state for this thread (topic, joke, explanation).
- **get_state_history()**: Returns **all intermediate checkpoints** step-by-step — one for each node that executed.
- This history is the foundation of **Time Travel** and **Fault Tolerance**.

### 11: Run a Second Thread (Thread 2)

```python
config2 = {"configurable": {"thread_id": "2"}}
workflow.invoke({'topic':'pasta'}, config=config2)
```

- **Isolation**: Thread 1 and Thread 2 are completely independent — they don't affect each other's saved states.
- **Multiple Users**: This is exactly how a chatbot with multiple users works — each user gets their own `thread_id`.

```python
workflow.get_state(config2)
list(workflow.get_state_history(config2))
```

### 12: Time Travel — Jump to a Previous Checkpoint

> **Note**: In LangGraph 1.2.x with `InMemorySaver`, checkpoint IDs only live in memory during the **current session**. Never hardcode them — always fetch dynamically from state history.

```python
# Time Travel: Step 1 - Inspect a past checkpoint dynamically
# Get all checkpoints saved so far
history = list(workflow.get_state_history(config1))

# Pick the earliest checkpoint that has 'topic' but no 'joke' yet (step 0)
target_snapshot = [s for s in history if s.values.get('topic') and not s.values.get('joke')][-1]
target_checkpoint_id = target_snapshot.config['configurable']['checkpoint_id']
print('Target checkpoint_id:', target_checkpoint_id)
print('State at that point:', target_snapshot.values)
```

- **Dynamic Lookup**: We use `get_state_history()` to find the earliest checkpoint (where only `topic` is set, before `generate_joke` ran) — no hardcoding needed.
- **Inspect**: We can see exactly what state the workflow was in at that point in time.

```python
# Time Travel: Step 2 - Fork the past checkpoint using update_state()
# This creates a live checkpoint in the CURRENT session that we can invoke from
new_config = workflow.update_state(
    {
        "configurable": {
            "thread_id": "1",
            "checkpoint_id": target_checkpoint_id,
            "checkpoint_ns": ""
        }
    },
    {'topic': 'samosa'}  # Change topic to replay with a different input
)
print('New checkpoint_id after fork:', new_config['configurable']['checkpoint_id'])
```

- **Fork via update_state**: This creates a **new live checkpoint** in the current session — this is the key step that makes `invoke(None)` work reliably in LangGraph 1.2.x.
- **Branch**: You can change any state values here (e.g., `topic='samosa'`) to explore different outcomes.

```python
# Time Travel: Step 3 - Resume from the forked checkpoint
# Note: invoke(None, ...) works because update_state() created a LIVE checkpoint
result = workflow.invoke(
    None,
    {"configurable": {"thread_id": "1", "checkpoint_id": new_config['configurable']['checkpoint_id']}}
)
print('Topic:', result['topic'])
print('Joke:', result['joke'])
```

- **Resume from Fork**: We invoke with `None` and the **new checkpoint id** from `update_state()` — LangGraph resumes from `generate_joke` onward with the new topic.
- **Use Cases**: Debugging, running "what-if" experiments, or re-running a specific step with different data.

![Time Travel in LangGraph](images/time_travel.png)

### 13: Update State at a Checkpoint

```python
# Updating State: Modify a past checkpoint to create a new branch
# Reuse target_checkpoint_id from the Time Travel section above
branch_config = workflow.update_state(
    {
        "configurable": {
            "thread_id": "1",
            "checkpoint_id": target_checkpoint_id,
            "checkpoint_ns": ""
        }
    },
    {'topic': 'samosa'}
)
print(branch_config)
```

```python
list(workflow.get_state_history(config1))
```

```python
# Invoke from the branched checkpoint created above
result = workflow.invoke(
    None,
    {"configurable": {"thread_id": "1", "checkpoint_id": branch_config['configurable']['checkpoint_id']}}
)
print('Topic:', result['topic'])
print('Joke:', result['joke'])
```

```python
list(workflow.get_state_history(config1))
```

- **State Modification**: `update_state()` lets you modify any state value at a specific past checkpoint, creating a new branch in execution history.
- **Dynamic IDs**: We use `branch_config['configurable']['checkpoint_id']` — the live checkpoint id created by `update_state()` in this session.
- **Power**: This lets you experiment with alternative scenarios (e.g., `topic='samosa'`) without restarting the entire workflow.

---

## Example 2: Fault Tolerance — Simulating a Crash and Recovering: A Step-by-Step Guide

### What We're Building

We're demonstrating **Fault Tolerance** using:

- A simple 3-step workflow (`step_1` → `step_2` → `step_3`)
- `InMemorySaver` for persistence
- A simulated crash in `step_2` using `time.sleep(1000)` (you interrupt it manually)

This app will:

- Run through steps, saving checkpoints after each one.
- Crash mid-execution at `step_2`.
- Resume from the last saved checkpoint without starting over.

![Fault Tolerance Workflow](images/fault_tolerance.png)

### Understanding the Workflow: A Visual Breakdown

**START**

- The workflow begins and passes the initial `input` to `step_1`.

**step_1**

- Executes successfully, saves `step1 = "done"` to state.
- A checkpoint is saved after this step.

**step_2 — Crash Zone**

- Prints a message and sleeps for **1000 seconds** to simulate a hang.
- You interrupt execution (Stop Kernel button) before it finishes.
- Persistence has already saved `step_1`'s checkpoint — nothing is lost.

**step_3**

- Only runs if `step_2` completes. In the crash scenario, it won't run initially.
- After resuming, `step_2` and `step_3` both complete.

**END**

- The workflow ends with all three steps completed.

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict
from dotenv import load_dotenv
import time
```

- **Core Tools**: Standard LangGraph and Python imports including `START` and `END`.
- **InMemorySaver**: Our checkpointer for saving intermediate state.
- **time**: Used to simulate a real-world delay/crash scenario.

### 2: Configure Environment Variables

```python
load_dotenv()
```

- **API Keys**: We define our API keys in a `.env` file (e.g. `GEMINI_API_KEY`, `OPENAI_API_KEY`).
- **Loading**: We use `dotenv.load_dotenv()` to securely load these credentials.

### 3: Initialize the LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- **Model Selection**: We initialize the Gemini 2.5 Flash model.
- **Optional**: You can switch to OpenAI by uncommenting the ChatOpenAI line.

### 4: Define the State (CrashState)

```python
# 1. Define the state
class CrashState(TypedDict):
    input: str
    step1: str
    step2: str
    step3: str
```

- **State Tracking**: `CrashState` holds the input and tracks the completion status of each step.

### 5: Build the Graph

```python
graph = StateGraph(CrashState)
```

- **Initialization**: We create a `StateGraph` object tied to our `CrashState` schema.

### 6: Define Your Workflow Nodes (Functions)

- **step_1**

```python
# 2. Define steps
def step_1(state: CrashState) -> CrashState:
    print("✅ Step 1 executed")
    return {"step1": "done", "input": state["input"]}
```

- **Action**: Runs normally and saves its result.
- **State Update**: A checkpoint is automatically saved after this step completes.

- **step_2 (Crash Zone)**

```python
def step_2(state: CrashState) -> CrashState:
    print("⏳ Step 2 hanging... now manually interrupt from the notebook toolbar (STOP button)")
    for _ in range(1000):
        time.sleep(1)   # sleep in 1-second chunks so interrupts land promptly
    return {"step2": "done"}
```

- **Action**: Simulates a long-running operation or network call by sleeping for 1000 seconds.
- **Crash**: Interrupt execution during this delay (Stop Kernel button). Persistence has already saved step_1!

- **step_3**

```python
def step_3(state: CrashState) -> CrashState:
    print("✅ Step 3 executed")
    return {"step3": "done"}
```

- **Action**: Runs normally after step_2 completes.
- **State Update**: Saves its result and the workflow proceeds to `END`.

### 5: Build the LangGraph Workflow

```python
# 3. Build the graph
graph = StateGraph(CrashState)

graph.add_node("step_1", step_1)
graph.add_node("step_2", step_2)
graph.add_node("step_3", step_3)

graph.add_edge(START, "step_1")
graph.add_edge("step_1", "step_2")
graph.add_edge("step_2", "step_3")
graph.add_edge("step_3", END)

checkpointer = InMemorySaver()
workflow = graph.compile(checkpointer=checkpointer)
```

- **Nodes**: All three step functions are registered as nodes.
- **Edges**: The workflow is strictly sequential: `START` → `step_1` → `step_2` → `step_3` → `END`.
- **Persistence**: The `InMemorySaver` checkpointer is passed at compile time, enabling automatic state saving after every node.

### 6: Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Fault Tolerance — Simulating a Crash and Recovering: A Step-by-Step Guide Graph](images/fault_tolerance_simulating_a_crash_and_recovering_graph.png)

### 7: Run the Workflow (and Crash It)

```python
# 4. Run and crash
try:
    print("▶️ Running graph: Please manually interrupt during Step 2...")
    workflow.invoke({"input": "start"}, config={"configurable": {"thread_id": "thread-1"}})
except KeyboardInterrupt:
    print("❌ Kernel manually interrupted (crash simulated).")
```

- **Run**: Execute this cell and watch "✅ Step 1 executed" and then "⏳ Step 2 hanging..." appear.
- **Crash**: Click the **Stop Kernel** button while step_2 is sleeping to simulate the crash.
- **Persistence saves the day**: step_1's checkpoint is already saved, so nothing is lost.

### 8: Resume After Crash

```python
# 5. Re-run to show fault-tolerant resume
print("\n🔁 Re-running the graph to demonstrate fault tolerance...")
try:
    final_state = workflow.invoke(None, config={"configurable": {"thread_id": "thread-1"}})
    print("\n✅ Final State:", final_state)
except KeyboardInterrupt:
    print("❌ Interrupted again during resume.")
```

- **Resume**: Passing `None` as input tells LangGraph: "don't provide new input — use the saved checkpoint".
- **Smart Recovery**: LangGraph checks the saved state for `thread_id = "thread-1"`, sees it crashed at step_2, and **resumes from step_2** automatically.
- **Result**: step_2 and step_3 both complete, and the final state shows all three steps as "done".

### 9: Verify the Final State

```python
# 6. Check saved state
workflow.get_state({"configurable": {"thread_id": "thread-1"}})
```

- **Verification**: The final state shows `step1: done`, `step2: done`, `step3: done` — even though the workflow crashed mid-way.
- **This is Fault Tolerance** in action: persistence guarantees that no progress is lost, no matter what happens.

### 10: View Full State History

```python
# 7. View full state history
list(workflow.get_state_history({"configurable": {"thread_id": "thread-1"}}))
```

- **State History**: Returns all saved checkpoints step-by-step, showing the exact state at each node.
- **Full Trace**: You can see exactly what happened before the crash and after the resume.

---

## Conclusion

- In this tutorial, we learned about **Persistence** in LangGraph and how it fundamentally changes workflow behavior.
- We built a joke generator workflow and saw how `InMemorySaver` saves state after every node, enabling state inspection and history retrieval.
- **Threads** allow multiple isolated workflow executions, making multi-user chatbots and parallel pipelines straightforward.
- **Time Travel** lets us jump to any past checkpoint using a `checkpoint_id`, re-run from that point, or modify state to create alternative branches.
- **Fault Tolerance** was demonstrated by simulating a crash at step2 and successfully resuming from the saved checkpoint — without restarting from scratch.
- Together, these four benefits (Short-Term Memory, Fault Tolerance, Human-in-the-Loop, Time Travel) make LangGraph an incredibly powerful framework for building reliable, production-grade AI applications.
