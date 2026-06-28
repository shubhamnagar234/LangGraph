# Sequential Workflows in LangGraph

## What Are Workflows?

- A workflow is simply a series of steps to get a task done. In LangGraph:
  - Each step = a node (function, agent, tool, etc.)
  - The logic = edges (how one node flows into another)

- A typical linear (sequence) workflow might be:
  - input → clean data → summarize → output

## What is a Sequential Workflow in LangGraph?

- A _sequential workflow_ in LangGraph is a linear sequence of tasks, each represented as a node, passing shared state along edges. It’s perfect for deterministic, step-by-step processes, such as form filling, data transformation, and content generation pipelines.
- A sequential workflow is a linear graph: nodes run one after another in a predefined order from `START` → … → `END`, with no parallel branches or loops.
- The workflow updates a shared `State` step-by-step, ensuring each node sees a consistent evolving context.
- This approach is ideal for deterministic application pipelines, such as processing prompts, annotating data, or chaining LLM prompts.

![Sequential Workflow in LangGraph](images/sequential_workflow.png)

## Core Concepts of LangGraph

### 1. State (Shared Memory)

- A structured, typed container that travels through each node.
- Defined using a `TypedDict` or Pydantic `BaseModel`. It holds all the variables your workflow requires (e.g., inputs, interim results, outputs)

### 2. StateGraph

- The main class to build sequential workflows.
- Parameterized by your state schema, e.g.:

```python
    graph = StateGraph(MyState)
```

- Provides methods to add nodes, edges, configure entry/exit, and compile the graph into a runnable object.

### 3. Nodes

- Individual units of logic — Python functions receiving the current `state`, performing computations (possibly calling an LLM), and returning an updated `state` dictionary.

### 4. Edges

Define flow control. In sequential workflows, nodes are connected in order via:

```python
    graph.add_edge(START, "node1")
    graph.add_edge("node1", "node2")
    …
    graph.add_edge("nodeN", END)
```

- `START` and `END` Reserved markers represent the beginning and end of the graph execution.

### 5. Entry & Exit Points

- `set_entry_point("node_name")` are where execution begins.
- `set_finish_point("node_name")` optionally declares where execution ends. Otherwise, the default edge structure is used.

## Example 1: BMI Calculator - Sequential workflow (without LLM)

### Introduction: What We’re Building

- We’ll create a simple BMI (Body Mass Index) calculator using a linear, step-by-step workflow:
  - Collect height & weight.
  - Calculate the BMI.
  - Derive the BMI category (Underweight, Normal, Overweight, Obese).

- This natural flow — input → computation → output — is ideal for a sequential workflow with no branches.

![BMI Calculator - Sequential workflow (without LLM)](images/sequential_workflow_without_llm.png)

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
```

`TypedDict` for **Shared State**

- Defines the shape of the data flowing through the workflow:

```python
class BMIState(TypedDict):
    height: float
    weight: float
    bmi: float
    category: str
```

- We define the input fields (`height`, `weight`)and output fields (`bmi`, `category`), ensuring clarity and type safety.

### 2. `StateGraph` To define the Workflow

- We instantiate the graph with the schema:

```python
graph = StateGraph(BMIState)
```

- This tells LangGraph what data to expect and pass around.

### 3. Nodes — Step Functions

- Each node performs a transformation on the shared state:
  - `calculate_bmi` **node** computes BMI using the formula `weight / height²` and updates the state.
  - `category` **node** checks the BMI value and labels it:

```python
def calculate_bmi(state: bmistate) -> bmistate:

    height = state["height"]
    weight = state["weight"]

    bmi = weight / (height ** 2)

    state["bmi"] = round(bmi, 2)

    return state
```

```python
def label_bmi(state: BMIState) -> BMIState:

    bmi = state['bmi']

    if bmi < 18.5:
        state["category"] = "Underweight"
    elif 18.5 <= bmi < 25:
        state["category"] = "Normal"
    elif 25 <= bmi < 30:
        state["category"] = "Overweight"
    else:
        state["category"] = "Obese"

    return state
```

- Each node accepts the `state`, modifies it, and returns it for the next step.

### 4. Edges & Linear Flow

- We connect the nodes in order using:

```python
# add nodes to the graph
graph.add_node('calculate_bmi', calculate_bmi)
graph.add_node('label_bmi', category)

# add edges to the graph
graph.add_edge(START, 'calculate_bmi')
graph.add_edge('calculate_bmi', 'label_bmi')
graph.add_edge('label_bmi', END)
```

- `START` indicates where execution begins.
- `END` marks workflow completion.

### 5. Compile & Run

```python
# compile the graph
workflow = graph.compile()

# execute the graph
weight_kg = float(input("Enter the weight in kilogram:"))
height_m = float(input("Enter the height in meters:"))
initial_state = {'weight': weight_kg, 'height': height_m}
final_state = workflow.invoke(initial_state)
print(final_state)
```

- LangGraph validates the graph has no missing nodes, compiles it, and executes the steps in order.

### Output

```python
{'height': 1.6, 'weight': 63.0, 'bmi': 24.61, 'category': 'Normal'}
```

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![BMI Calculator - Sequential workflow (without LLM) Graph](images/sequential_workflow_without_llm_graph.png)

## Example 2: Simple QA Chatbot - Sequential workflow (with LLM)

![Simple QA Chatbot - Sequential workflow (with LLM)](images/sequential_workflow_with_llm.png)

### 1. Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
```

- `StateGraph`, `START`, `END`: Core building blocks for LangGraph to create workflows.
- `ChatOpenAI`: LangChain wrapper (via `langchain-openai`) used to call an OpenAI‑compatible API endpoint.
- `ChatGoogleGenerativeAI`: LangChain wrapper (via `langchain-google-genai`) used to call an OpenAI‑compatible API endpoint.
- `load_dotenv`: Required to configure the API base and key.

### 2. Configure Environment Variables

- `.env`

```python
OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

### 3. Initialize LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- LangChain treats it just like an OpenAI model because it speaks the same API.

### 4. Define State Schema

```python
# create a state
class LLMState(TypedDict):

    question: str
    answer: str
```

The TypedDict defines a structured state, with:

- `question`: user input,
- `answer`: LLM's reply (note the typo answer aligns with the state later).

### 5. Build the Graph

```python
graph = StateGraph(LLMState)
```

Constructs a sequential workflow graph expecting the above state schema.

### 6. Node: llm_qa

```python
def llm_qa(state: LLMState) -> LLMState:

    # extract the question from state
    question = state['question']

    # form a prompt
    prompt = f'Answer the following question {question}'

    # ask that question to the LLM
    answer = model.invoke(prompt).content

    # update the answer in the state
    state['answer'] = answer

    return state
```

- Takes the incoming `state`, extracts the `question`.
- Builds the prompt with it and invokes the ChatOpenAI or ChatGoogleGenerativeAI model.
- Captures the model .content and updates `state['answer']`.

### 7. Add Node and Edges

```python
# add nodes
graph.add_node('llm_qa', llm_qa)

# add edges
graph.add_edge(START, 'llm_qa')
graph.add_edge('llm_qa', END)
```

- Registers the node under `"llm_qa"`.
- Sets up a simple workflow: `START` → `llm_qa` → `END`.

### 8. Compile Workflow

```python
workflow = graph.compile()
```

Validates that all nodes and edges exist, and builds a callable `workflow` object.

### 9. Execute the Workflow

```python
# execute
intial_state = {'question': 'How far is moon from the earth?'}

final_state = workflow.invoke(intial_state)

print(final_state['answer'])
```

- Prompts the user and packages input into the state.
- `invoke(...)` Runs the graph: calls ChatOpenAI or ChatGoogleGenerativeAI with the question, produces the answer.
- Prints out `final_state["answwer"]`.

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Simple QA Chatbot - Sequential workflow (with LLM) Graph](images/sequential_workflow_with_llm_graph.png)

### Summary Flow

- The user enters a question via console input.
- A node builds a prompt and calls ChatOpenAI or ChatGoogleGenerativeAI.
- The LLM’s reply is inserted into the state.
- Workflow returns the state containing `question + answwer`.
- Your script prints the answer.

### Why This Works

- LangGraph oversees ordering and state passing between nodes.
- ChatOpenAI or ChatGoogleGenerativeAI neatly abstracts the remote LLM behind familiar `invoke` calls.
- The architecture is modular, serial, and easily extendable with additional nodes (e.g., logging, validation, multiple steps).

## Example 3: Two-Stage Blog Generation in Sequencial Workflow using Prompt Chaining

### What Is Prompt Chaining?

- Prompt chaining involves linking multiple LLM prompts in a defined sequence. The output of one prompt becomes the input for the next, enabling complex tasks to be split into manageable steps

![Two-Stage Blog Generation in Sequencial Workflow using Prompt Chaining](images/sequential_workflow_using_prompt_chaining.png)

### 1. Setting Up

- **Imports & Environment**: You import LangGraph components, set up OpenRouter via environment variables, and configure ChatOpenAI or ChatGoogleGenerativeAI to generate responses.

- **State Schema**: The `TypedDict` defines:

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
```

- `.env`

```python
OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI()

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI()
```

```python
# Define State
class BlogState(TypedDict):

    title: str
    outline: str
    content: str
```

```python
# create graph
graph = StateGraph(BlogState)
```

### 2. Node 1: `create_outline`

- **Purpose**: Produce a concise outline from the `title`.
- **Process**:
  - Extract the title from the state.
  - Prompt: `generate a small outline for the title for blog. {title}`
  - Call DeepSeek-R1 to generate an outline.
  - Update `state['outline']` With the response.

```python
def create_outline(state: BlogState) -> BlogState:

    # fetch title
    title = state['title']

    # call llm gen outline
    prompt = f'Generate a detailed outline for a blog on the topic - {title}'
    outline = model.invoke(prompt).content

    # update state
    state['outline'] = outline

    return state
```

### 3. Node 2: `create_blog`

- **Purpose**: Generate a full blog post using the previously created outline.
- **Process**:
  - Extract `title` and `outline`.
  - Prompt: `generate a small blog of 1000 words for the title {updated_outline} using the following outline {updated_outline}`
  - Call DeepSeek-R1 to generate content.
  - Assign `state['content']` With the generated blog text.

```python
def create_blog(state: BlogState) -> BlogState:

    title = state['title']
    outline = state['outline']

    prompt = f'Write a detailed blog on the title - {title} using the follwing outline \n {outline}'

    content = model.invoke(prompt).content

    state['content'] = content

    return state
```

### 4. Building the Graph

You define the nodes and sequence:

```python
# nodes
graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)

# edges
graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', END)
```

This sets up a flow:
`START` → `create_outline` → `create_blog` → `END`

### 5. Compile & Execute

```python
# compile graph
workflow = graph.compile()

# execute the workflow
intial_state = {'title': 'Rise of AI in India'}

final_state = workflow.invoke(intial_state)

print(final_state)
```

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Two-Stage Blog Generation in Sequencial Workflow using Prompt Chaining Graph](images/sequential_workflow_using_prompt_chaining_graph.png)

### Why This is Effective

- **Modular Design**: Each node handles a specific step: outlining first, then blogging.
- **Manageable Prompts**: You reduce complexity by breaking generation into stages, improving control and quality.
- **State Passing**: Intermediate state (outline) feeds directly into the next node, ensuring continuity.
- **Validation & Extensibility**: You can later insert nodes for editing, summarizing, or logging without disrupting flow.

### How It Compares to Traditional Prompt Chaining

- This mirrors the “sequential chaining” pattern — output of one LLM call is cleanly piped into the next.

- LangGraph formalizes that with nodes and edges instead of ad-hoc code or LLMChain wrappers (common in LangChain), giving you graph‑structured clarity and validation.
