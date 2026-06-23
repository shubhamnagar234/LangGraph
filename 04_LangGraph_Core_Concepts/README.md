# LangGraph Core Concepts

## Overview

- How LangGraph structures workflows with nodes and edges?
- How state, reducers, and orchestrators work together?
- The full execution model that powers agentic AI systems.

## What is LangGraph?

- LangGraph is an orchestration framework for building **intelligent, stateful, and multi-step** LLM workflows.
- It enables advanced features like **parallelism, loops, branching, memory, and resumability** - making it ideal for agentic and production-grade AI applications.
- It models your logic as a **graph of nodes** (tasks) and **edges** (routing) instead of a linear chain

![What is LangGraph?](images/langgraph.png)

## LLM Workflows

1. LLM Workflow are a step by step process using which we can build complex LLM applications.
2. Each step in a workflow performs distinct task - such as prompting, reasoning, tool calling, memory access, or decision-making.
3. Workflows can be linear, parallel, branched, or looped, allowing for complex behaviours like retires, multi-agent communication, or tool-augmented reasoning.
4. Common workflows

### Prompt Chaining

- Involves executing a series of LLM calls sequentially, where the output of one step becomes the input for the next. This is ideal for breaking down complex tasks into smaller, manageable sub-tasks (e.g., creating an outline first, then writing a full report).

![Prompt Chaining](images/prompt_chaining.png)

### Routing

- Functions as a decision-making layer. An initial LLM call analyzes the user's input and directs the query to the most capable tool or specialized LLM (e.g., distinguishing between technical support vs. billing inquiries).

![Routing](images/routing.png)

### Parallelization

- Splits a task into multiple independent sub-tasks that run simultaneously. All outputs are then aggregated for a final result, which is highly efficient for processes like content moderation where multiple safety checks can occur at once.

![Parallelization](images/parallelization.png)

### Orchestrator Workers

- Similar to parallelization, but the sub-tasks are dynamically determined by a central "orchestrator" LLM. The orchestrator analyzes the input and assigns specific tasks to various workers based on the current context.

![Orchestrator Workers](images/orchestrator_workers.png)

### Evaluator Optimizer

- Designed for iterative improvement. A generator LLM creates a draft, which is then sent to an evaluator. If the draft fails to meet specific quality criteria, the evaluator provides feedback, and the generator creates a refined version. This process continues in a loop until the criteria are satisfied.

![Evaluator Optimizer](images/evaluator_optimizer.png)

## Graphs, Nodes and Edges

- LangGraph represents workflows as a graph where each node is a task (a Python function) and edges determine the flow of execution

**Example**:

- The system generates an essay topic, collects the student's submission, and evaluates it in parallel on depth of analysis, language quality, and clarity of thought. Based on the combined score, it either gives feedback for imrovement or approves the essay.

![Example Workflow](images/example_flow.png)


**1. GenerateTopic**

- System generates a relevant UPSC-style essay topic and represents it to the student.

**2. CollectEssay**

- Student writes and submits the essay based on the generated topic.

**3. EvaluateEssay (Parallel Evaluation Block)**

- Three evaluation tasks run in parallel:
  - EvaluateDepth: Analyzes depth of analysis, argument strength, and critical thinking.
  - EvaluateLanguage: Checks grammer, vocabulary, fluency, and tone.
  - EvaluateClarity: Assesses coherence, logical flow, and clarity of thought.

**4. AggregateResults**

- Combines the three scores and generates a total score (e.g., out of 15).

**5. ConditionalRouting**

- Based on the total score:
  - If score meets threshold -> go to ShowSuccess
  - If score is below threshold -> go to GiveFeedback

**6. GiveFeedback**

- Provides targeted suggestions for improvement in weak areas.

**7. CollectRevision (optional loop)**

- Student resubmits the revised essay.
- Loop back to EvaluateEssay

**8. ShowSuccess**

- Congratulates the student and ends the flow.

## State

- In LangGraph, state is the shared memory (often a typed dictionary) that flows through your workflow - it holds all the data being passed between nodes as your graph runs.

```python
    essay_text: str
    topic: str
    depth_score: int
    language_score: int
    clarity_score: int
    total_score: int
    feedback: Anotated[list[str], add]
    evaluation_round: int
```

## Reducers

- Reducers in LangGraph define how updates from nodes are applied to the shared state — whether to replace, add, or merge data .
- Each key in the state can have its own reducer, which determines whether new data replaces, merges, or adds to thhe existing value.

```python
    essay_text: str
    topic: str
    depth_score: int
    language_score: int
    clarity_score: int
    total_score: int
    feedback: Anotated[list[str], add]
    evaluation_round: int
```

![Reducers](images/reducers.png)


## LangGraph Execution Model
- LangGraph manages execution through message passing and supersteps (grouping multiple parallel steps), ensuring that complex agentic flows run efficiently.

**1. Graph Definition**

You define:

- The state schema
- Nodes (functions that perform tasks)
- Edges (which node connects to which)

**2. Compilation**

- You call `.compile()` on the `StateGraph`
- This checks the graph structure and prepares it for execution.

**3. Invocation**

- You run the graph with `.invoke(initial_state)`
- LangGraph sends the initial state as a message to the entry nodes(s).

**4. Super-Steps Begin**

- Execution proceeds in rounds.
- In each round (super-step):
  - All active nodes (those that received messages run in parallel)
  - Each returns an update (message) to the state.

**5. Message Passing & Node Activation**

- The messages are passed to downstream nodes via edges.
- Nodes that receive messages become active for the next round.

**6. Halting Condition**

- Execution stops when:
  - No nodes are active, and
  - No messages are in transit
