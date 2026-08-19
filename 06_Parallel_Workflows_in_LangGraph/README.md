# Parallel Workflows in LangGraph

## What is a Parallel Workflow in LangGraph?

- A _parallel workflow_ in LangGraph is a workflow where multiple tasks, represented as nodes, can run simultaneously from the same starting point. It’s perfect for processes where independent tasks can be executed at the same time, such as analyzing data from multiple sources, generating different types of content, or performing multiple LLM calls.
- A parallel workflow allows multiple branches of a graph to execute concurrently before their results are combined or passed to the next step.
- The workflow uses a shared `State`, allowing parallel nodes to contribute their results to the overall context before the workflow continues.
- This approach is ideal for applications where tasks are independent and can run simultaneously, improving efficiency and reducing overall execution time.

![Parallel Workflow in LangGraph](images/parallel_workflow.png)

## Why Use Parallel Workflows?

Parallel workflows allow multiple tasks to happen at the same time, improving speed and efficiency.

**Benefits:**

- Faster execution (less waiting for steps to finish one by one)
- Clean separation of concerns (each path does one job)
- Scalable and modular (e.g., easily add/remove tasks)

**Use Cases:**

- Running multiple LLM tasks at once (summarization, translation, sentiment analysis)
- Performing parallel tool calls (e.g., calling API A and API B simultaneously)
- Comparing outputs side by side

## How LangGraph Implements Parallel Workflows?

LangGraph supports parallel execution through something called a “parallel edge.” You define a node that branches into multiple nodes at once. It waits for all those branches to return before moving forward.

### Here’s the basic idea:

```python
workflow = StateGraph(StateType)
workflow.add_node("split", splitter_fn)
workflow.add_node("summarize", summarize_fn)
workflow.add_node("translate", translate_fn)
workflow.add_node("join", join_fn)

workflow.add_edge("split", "summarize")
workflow.add_edge("split", "translate")
workflow.add_edge(["summarize", "translate"], "join")
```

It’s like saying:
→ Split the work
→ Run summarize and translate in parallel
→ Wait for both to finish
→ Join the results

Under the hood, LangGraph uses asynchronous execution to handle this.

### Real-Life Analogy

Imagine you’re preparing a meal:

- You (the chef) read the recipe (input)
- You tell your friend to chop veggies
- You start boiling water
- Your sibling sets the table

All these happen in parallel, and only when all are done do you serve the meal. That’s a parallel workflow.

## Example 1: Building a Batsman Stats Calculator Using LangGraph: A Step-by-Step Guide(without LLM)

### What We’re Building

In cricket, a batsman’s performance can be summarized using several metrics:

- Strike Rate (SR)
- Balls per Boundary (BPB)
- Boundary Percentage
- A short natural-language summary

We’ll build a LangGraph workflow that computes all these using separate “nodes” in a flowchart-like process.

LangGraph makes it easy to create workflows like this and helps manage the data between steps.

![Building a Batsman Stats Calculator Using LangGraph: A Step-by-Step Guide(without LLM)](images/parallel_workflow_without_llm.png)

### What This Diagram Shows (Explained)

**START**

- The entry point of the workflow. From here, the work splits into three independent tasks — a parallel branch.

**Parallel Tasks (executed simultaneously)**

- calculate_strike_rate
  → Computes (runs / balls) × 100
- calculate_balls_per_boundary
  → Calculates how many balls are faced for each boundary hit
- calculate_boundary_percent
  → Determines what percent of total runs came from boundaries

These run in parallel — they don’t depend on each other. This improves performance and allows modular processing.

**summary**

- Once all three calculations are done, they merge into the summary node. This node depends on the results of all three.
- It produces a natural-language summary using the strike rate, BPB, and boundary percentage.

**END**

- Workflow ends. The final output is returned to the caller.

### Why This Workflow Is “Parallel”?

- Because all three metric calculations begin immediately after start and run independently, none waits for the other. This is made possible by LangGraph’s ability to define multiple outgoing edges from START and converge them back into one node.

### 1. Import LangGraph and Define the State

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
```

```python
# create a state
class BatsmanState(TypedDict):

    runs: int
    balls: int
    fours: int
    sixes: int

    sr: float
    bpb: float
    boundary_percent: float
    summary: str
```

This defines the state we’ll pass around between nodes.

Think of a state as a dictionary where each node adds new values (like sr or summary).

### 2. Initialize the Graph

```python
# create a graph
graph = StateGraph(BatsmanState)
```

This creates a graph using the state structure you just defined.

### 3. Define Node Functions

Each of these is a function (called a “node”) that does a calculation and returns an updated state.

- **Strike Rate Node**

```python
def calculate_strike_rate(state: BatsmanState) -> BatsmanState:

    sr = (state['runs'] / state['balls']) * 100

    return {'sr': sr}
```

This calculates the strike rate: (runs / balls) ÷ 100 (usually it’s × 100 — more on this later)

- **Balls Per Boundary Node**

```python
def calculate_balls_per_boundary(state: BatsmanState) -> BatsmanState:

    bpb = state['balls'] / (state['fours'] + state['sixes'])

    return {'bpb': bpb}
```

How many balls, on average, does it take to hit a boundary (4 or 6)?

- **Boundary Percentage Node**

```python
def calculate_boundary_percent(state: BatsmanState) -> BatsmanState:

    boundary_percent = (((state['fours'] * 4) + (state['sixes'] * 6)) / state['runs'])*100

    return {'boundary_percent': boundary_percent}
```

This tells you what percentage of runs came from boundaries.

- **Summary Node**

```python
def summary(state: BatsmanState) -> BatsmanState:

    summary = f"""
        Strike Rate - {state['sr']} \n
        Balls per boundary - {state['bpb']} \n
        Boundary percent - {state['boundary_percent']}
    """

    return {'summary': summary}
```

This creates a human-readable summary string.

### 4. Add Nodes to the Graph

Each function becomes a node in the LangGraph flow:

```python
# add nodes
graph.add_node('calculate_strike_rate', calculate_strike_rate)
graph.add_node('calculate_balls_per_boundary', calculate_balls_per_boundary)
graph.add_node('calculate_boundary_percent', calculate_boundary_percent)
graph.add_node('summary', summary)
```

### 5. Connect the Nodes (Add Edges)

`START` → `calculate_strike_rate` → `calculate_balls_per_boundary` → `calculate_boundary_percent` → `summary` → `END`

These are the connections between the steps:

```python
# add edges
graph.add_edge(START, 'calculate_strike_rate')
graph.add_edge('calculate_strike_rate', 'calculate_balls_per_boundary')
graph.add_edge('calculate_balls_per_boundary', 'calculate_boundary_percent')
graph.add_edge('calculate_boundary_percent', 'summary')
graph.add_edge('summary', END)
```

### 6. Compile and Run the Workflow

```python
# compile graph
workflow = graph.compile()
```

We then pass the initial input to the workflow and execute it.

```python
# execute the graph
initial_state = {'runs': 100, 'balls': 50, 'fours': 6, 'sixes': 4}
final_state = workflow.invoke(initial_state)
print(final_state)
```

This runs the graph from START to END.

**Output**

```python
{'runs': 100,
 'balls': 50,
 'fours': 6,
 'sixes': 4,
 'sr': 200.0,
 'bpb': 5.0,
 'boundary_percent': 48.0,
 'summary': '\n        Strike Rate - 200.0 \n\n        Balls per boundary - 5.0 \n\n        Boundary percent - 48.0\n    '}
```

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Building a Batsman Stats Calculator Using LangGraph: A Step-by-Step Guide(without LLM) Graph](images/parallel_workflow_without_llm_graph.png)

## Example 2: Essay Evaluation Score Using LangGraph: A Step-by-Step Guide(with LLM)

### What Are We Building?

We’re building a smart essay evaluator using:

- A Large Language Model (LLM)
- LangGraph to organize the workflow
- Open Router to access the model
- A scoring system with multiple dimensions (language, analysis, clarity)
- Parallel nodes to evaluate simultaneously

This app will:

- Take an essay as input
- Run 3 evaluations at the same time:
  - Language quality
  - Depth of analysis
  - Clarity of thought

- Combine all 3 into a final score and feedback

![Essay Evaluation Score Using LangGraph: A Step-by-Step Guide(with LLM)](images/parallel_workflow_with_llm.png)

### Understanding Parallel Workflows in LangGraph: A Visual Breakdown

**START**

- The workflow begins here — this is the entry point where you provide the input data (in this case, the essay).

**What happens here?**

- LangGraph receives the input: a full essay (as a string).
- The state dictionary is initialized with the essay text and empty placeholders for the feedback and scores.
- Then, LangGraph immediately branches out to perform parallel tasks.

Parallel Branches (Executed Simultaneously)

From the start node, three evaluation paths are launched in parallel:

**lang → evaluate_language**
This node evaluates the linguistic quality of the essay.

**What does it check?**

- Grammar and sentence structure
- Vocabulary richness
- Fluency and coherence

**Output:**

- A textual feedback string (e.g., “The essay uses strong transitions and academic tone…”)
- A numerical score out of 10

**depth → evaluate_analysis**
This node measures the depth and thoughtfulness of the content.

**What does it check?**

- Are the arguments well-developed?
- Is there supporting evidence?
- Is there a strong thesis or conclusion?

**Output:**

- Feedback on the intellectual rigor of the essay
- A score out of 10

**thought → evaluate_thought**
This node assesses the clarity of the writer’s ideas.

**What does it check?**

- Logical flow of paragraphs
- Clarity in structure and expression
- Ease of understanding for the reader

**Output:**

- Clarity-based feedback
- Another score out of 10

> **Note**: All three branches run simultaneously. This saves time and allows modular, scalable evaluation logic.

**final_evaluation**
Once all three evaluation branches are complete, their results converge here.

**What happens in this final node?**

- The three feedback strings are combined into a summarized critique using the LLM.
- The three scores are averaged to calculate an overall grade.
- The entire result is structured and returned as a final state.

**Output:**

- Overall_feedback: a combined, human-readable summary
- avg_score: the average of the three scores
- individual_scores: a list of the three original scores
- Feedback for each category

**END**
This is where the workflow ends. At this point, all results have been calculated and returned.

You can now display the output to the user, log it, or send it to another system (like an education platform or evaluation dashboard).

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
import operator
```

- `StateGraph`, `START`, `END`: Core building blocks for LangGraph to create workflows.
- `ChatOpenAI`: LangChain wrapper (via `langchain-openai`) used to call an OpenAI‑compatible API endpoint.
- `ChatGoogleGenerativeAI`: LangChain wrapper (via `langchain-google-genai`) used to call an GoogleAI‑compatible API endpoint.
- `load_dotenv`: Required to configure the API base and key.

### 2: Configure Environment Variables

- `.env`

```python
OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

```python
load_dotenv()
```

### 3: Initialize LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- LangChain treats it just like an OpenAI model because it speaks the same API.

### 4: Define EvaluationSchema

```python
class EvaluationSchema(BaseModel):

    feedback: str = Field(description='Detailed feedbackfor the essay')
    score: int = Field(description='Score out of 10', ge=0, le=10)
```

This makes sure the model always returns:

- feedback (string)
- score (integer between 0 and 10)

### 5: Input Essay

You define an essay as a string. This is what the model will evaluate.

```python
essay = """
[LONG ESSAY CONTENT HERE...]
"""
```

### 6: Define the State (EssayEvalState)

LangGraph uses a shared dictionary called “state” that passes between nodes.

You define this structure:

```python
class EssayEvalState(TypedDict):

    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float
```

Individual_scores uses the operator.add — so LangGraph knows how to merge results from different branches.

### 7: Build the Graph

```python
graph = StateGraph(EssayEvalState)
```

Constructs a parallel workflow graph expecting the above state schema.

### 8: Define Your Workflow Nodes (Functions)

You define 4 nodes (functions):

- **evaluate_language**

```python
def evaluate_language(state : EssayEvalState) -> EssayEvalState:

    prompt = f'Evaluate the language quality of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)

    return {'language_feedback': output.feedback, 'individual_scores': [output.score]}
```

Returns feedback and score about the essay’s language.

- **evaluate_analysis**

```python
def evaluate_analysis(state: EssayEvalState) -> EssayEvalState:

    prompt = f'Evaluate the depth of analysis of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)

    return {'analysis_feedback': output.feedback, 'individual_scores': [output.score]}
```

Focuses on how deeply the essay explores its subject.

- **evaluate_thought**

```python
def evaluate_thought(state: EssayEvalState) -> EssayEvalState:

    prompt = f'Evaluate the clarity of thought of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)

    return {'clarity_feedback': output.feedback, 'individual_scores': [output.score]}
```

Measures the logical flow and clarity.

- **final_evaluation**

```python
def final_evaluation(state: EssayEvalState) -> EssayEvalState:

    # summary feedback
    prompt = f'Based on the following feedbacks create a summarized feedback \n language feedback - {state["language_feedback"]} \n depth of analysis feedback - {state["analysis_feedback"]} \n clarity of thought feedback - {state["clarity_feedback"]}'
    overall_feedback = model.invoke(prompt).content

    # avg calculate
    avg_score = sum(state['individual_scores'])/len(state['individual_scores'])

    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}
```

Merges all feedback + calculates the average score.

### 9: Build the LangGraph Workflow

Now you tell LangGraph how to connect the nodes:

```python
# add nodes
graph.add_node('evaluate_language', evaluate_language)
graph.add_node('evaluate_analysis', evaluate_analysis)
graph.add_node('evaluate_thought', evaluate_thought)
graph.add_node('final_evaluation', final_evaluation)
```

Then define the flow of execution:

```python
# add edges
graph.add_edge(START, 'evaluate_language')
graph.add_edge(START, 'evaluate_analysis')
graph.add_edge(START, 'evaluate_thought')
graph.add_edge('evaluate_language', 'final_evaluation')
graph.add_edge('evaluate_analysis', 'final_evaluation')
graph.add_edge('evaluate_thought', 'final_evaluation')
graph.add_edge('final_evaluation', END)
```

This is a true parallel graph: three evaluations run simultaneously and then merge into a single summary node.

### 10: Compile the Workflow

```python
# compile graph
workflow = graph.compile()
```

- We then pass the initial input to the workflow and execute it.

### 11. Execute the Workflow

```python
# invoke graph
initial_state = {'essay':essay}
final_output = workflow.invoke(initial_state)

print(final_output["overall_feedback"])
print("Average Score:", final_output["avg_score"])
```

You now get:

- 3 expert feedbacks (from different angles)
- A summarized overall feedback
- A numeric average score out of 10

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Essay Evaluation Score Using LangGraph: A Step-by-Step Guide(with LLM) Graph](images/parallel_workflow_with_llm_graph.png)

## Final Thoughts

By embracing parallel workflows:

- You speed up execution by handling tasks simultaneously
- You separate concerns, making each component easier to understand and maintain
- You gain flexibility to scale or modify parts of your workflow without breaking the whole system

Whether you’re building a cricket stats engine or a multi-dimensional essay evaluator with LLMs, parallel branches in LangGraph let you build workflows that are:

- Declarative (clear what happens at each step)
- Deterministic (you control the flow)
- Scalable (add more paths without restructuring everything)

As LLM-powered applications become more complex and multi-modal, tools like LangGraph help bring order, speed, and clarity to the chaos. Parallelism isn’t just an optimization — it’s a design philosophy.

So the next time you have multiple tasks that can run side-by-side, think in graphs, think in nodes, think in LangGraph.
