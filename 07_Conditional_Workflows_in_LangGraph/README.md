# Conditional Workflows in LangGraph

## What is a Conditional Workflow in LangGraph?

- A _conditional workflow_ in LangGraph is a workflow where the next step is determined dynamically based on the current `State`. It’s perfect for decision-making processes, such as routing user requests, validating data, or choosing different processing paths.
- A conditional workflow uses conditional edges to evaluate the current state and decide which node should run next.
- The workflow can follow different paths depending on the result of a condition, allowing the graph to adapt its execution flow dynamically.
- This approach is ideal for applications where the next action depends on data, user input, or the result of a previous node.

![Conditional Workflow in LangGraph](images/conditional_workflow.png)

## Why Conditional Workflows?

- Conditional workflows help us make decisions inside the workflow based on the data.
- It’s like asking: “If this happens, do this; otherwise, do that.”
- Conditional Workflow means running different steps depending on certain conditions or rules.
- This makes your workflow smart, because it can react differently to different inputs.
- They allow decision making inside workflows.
- We can handle different inputs differently.
- They are useful for both simple problems (like math) and complex AI tasks (like chatbots).

## Example 1: Solve a Quadratic Equation Using LangGraph: A Step-by-Step Guide(without LLM)

### What We’re Building

In this workflow, we will solve a quadratic equation of the form:

```bash
ax² + bx + c = 0
```

A quadratic equation can have two roots, and we find them using the **discriminant**:

```bash
D = b² — 4ac
```

![Solve a Quadratic Equation Using LangGraph: A Step-by-Step Guide(without LLM)](images/conditional_workflow_without_llm.png)

### What This Diagram Shows (Explained)

**START**

- The entry point of the workflow.

**show_equation & calculate_discriminant**

- **show_equation** -> Creates a readable string of the quadratic equation.
- **calculate_discriminant** -> Computes `D = b² — 4ac` and returns the discriminant to decide the next path.

**Conditional Edge (check_condition)**

- Evaluates the discriminant.
- If **D > 0** → routes to **real_roots**.
- If **D = 0** → routes to **repeated_roots**.
- If **D < 0** → routes to **no_real_roots**.

**real_roots / repeated_roots / no_real_roots**

- **real_roots** → Calculates two distinct real roots.
- **repeated_roots** → Calculates the single repeated root.
- **no_real_roots** → Returns a message saying no real roots exist.

**END**

- Workflow ends. The final output is returned to the caller.

### Why This Workflow Is “Conditional”?

- Because the path the workflow takes is not fixed. It dynamically chooses which node to execute next (real, repeated, or no real roots) based on the calculated discriminant.

### 1. Import LangGraph and Define the State

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
```

```python
# create a state
class QuadraticState(TypedDict):

    a : int
    b : int
    c : int

    discriminant: float
    equation: str
    result : str
```

- **Imports**: We import `StateGraph`, `START`, and `END` from `langgraph.graph` to structure the workflow. `TypedDict` and `Literal` are standard Python types used to enforce the structure of our state.
- **State Definition**: We define `QuadraticState` to hold all the variables our workflow will need to share across steps: the inputs (`a`, `b`, `c`), intermediate values (`discriminant`, `equation`), and the final output (`result`).

### 2. Initialize the Graph

```python
# create a graph
graph = StateGraph(QuadraticState)
```

- **Initialization**: We instantiate a `StateGraph` object, passing our `QuadraticState` class as its schema.
- **State Validation**: This ensures that every node in our graph will receive and return data that strictly adheres to the schema we defined.

### 3. Define Node Functions

Each of these is a function (called a “node”) that updates the state.

- **Show Equation Node**

```python
def show_equation(state: QuadraticState) -> QuadraticState:

    equation = f'{state["a"]}x2{state["b"]}x{state["c"]}'

    return {'equation':equation}
```

- **Functionality**: This node takes the current state and formats a readable string representing the quadratic equation.
- **State Update**: It returns only the `equation` key, which LangGraph automatically updates in the overall state.

- **Calculate Discriminant Node**

```python
def calculate_discriminant(state: QuadraticState) -> QuadraticState:

    discriminant = state["b"]**2 - (4*state["a"]*state["c"])

    return {'discriminant': discriminant}
```

- **Math Operation**: It computes the discriminant ($b^2 - 4ac$) using the coefficients provided in the state.
- **State Update**: Returns the computed `discriminant`, which will be crucial for our conditional routing in later steps.

- **Real Roots Node**

```python
def real_roots(state: QuadraticState) -> QuadraticState:

    root1 = (-state["b"] + state["discriminant"]**0.5)/(2*state["a"])
    root2 = (-state["b"] - state["discriminant"]**0.5)/(2*state["a"])

    result = f'The roots are {root1} and {root2}'

    return {'result': result}
```

- **Calculation**: Uses the quadratic formula to calculate two distinct real roots.
- **State Update**: Updates the `result` key in the state with a string describing both roots.

- **Repeated Roots Node**

```python
def repeated_roots(state: QuadraticState) -> QuadraticState:

    root = (-state["b"])/(2*state["a"])

    result = f'Only repeating root is {root}'

    return {'result': result}
```

- **Calculation**: Calculates the single repeated root (when the discriminant is exactly 0).
- **State Update**: Updates the `result` key with this single root.

- **No Real Roots Node**

```python
def no_real_roots(state: QuadraticState) -> QuadraticState:

    result = f'No real roots'

    return {'result': result}
```

- **Handling Negatives**: When the discriminant is less than zero, this node simply returns a message stating there are no real roots.

- **Conditional Function**

```python
def check_condition(state: QuadraticState) -> Literal["real_roots", "repeated_roots", "no_real_roots"]:

    if state['discriminant'] > 0:
        return "real_roots"
    elif state['discriminant'] == 0:
        return "repeated_roots"
    else:
        return "no_real_roots"
```

- **Routing Logic**: This is not a node, but a routing function. It inspects the `discriminant` in the state to decide what happens next.
- **Dynamic Execution**: Depending on the value, it returns a literal string corresponding to the name of the next node to execute (`"real_roots"`, `"repeated_roots"`, or `"no_real_roots"`).

### 4. Add Nodes to the Graph

```python
# add nodes
graph.add_node('show_equation', show_equation)
graph.add_node('calculate_discriminant', calculate_discriminant)
graph.add_node('real_roots', real_roots)
graph.add_node('repeated_roots', repeated_roots)
graph.add_node('no_real_roots', no_real_roots)
```

- **Registration**: We use `graph.add_node()` to register each of our python functions as a node in the graph.
- **Naming**: The first argument is the string name (which we use for routing), and the second is the function itself.

### 5. Connect the Nodes (Add Edges)

```python
# add edges
graph.add_edge(START, 'show_equation')
graph.add_edge('show_equation', 'calculate_discriminant')
graph.add_conditional_edges('calculate_discriminant', check_condition)

graph.add_edge('real_roots', END)
graph.add_edge('repeated_roots', END)
graph.add_edge('no_real_roots', END)
```

- **Standard Edges**: `graph.add_edge()` connects nodes sequentially. We connect `START` to `show_equation`, and `show_equation` to `calculate_discriminant`.
- **Conditional Edges**: `graph.add_conditional_edges()` takes a node and a routing function. After `calculate_discriminant` finishes, LangGraph calls `check_condition` to determine the next node.
- **End Edges**: We connect all three possible final nodes directly to `END`, so the workflow finishes after any of them complete.

### 6. Compile and Run the Workflow

```python
# compile graph
workflow = graph.compile()
```

- **Compilation**: `graph.compile()` finalizes the graph structure and creates a runnable `workflow` object.

We then pass the initial input to the workflow and execute it.

```python
# execute the graph
initial_state = {
    'a': 2,
    'b': 4,
    'c': 2
}

final_state = workflow.invoke(initial_state)
print(final_state)
```

- **Execution**: We call `workflow.invoke()` with an initial state containing our coefficients (`a`, `b`, `c`).
- **Result**: The workflow processes these inputs through the nodes and returns the fully updated final state.

**Output**

```python
{'a': 2,
 'b': 4,
 'c': 2,
 'discriminant': 0.0,
 'equation': '2x24x2',
 'result': 'Only repeating root is -1.0'}
```

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Solve a Quadratic Equation Using LangGraph: A Step-by-Step Guide(without LLM) Graph](images/conditional_workflow_without_llm_graph.png)

## Example 2: Customer Review Chatbot Using LangGraph: A Step-by-Step Guide(with LLM)

### What Are We Building?

We’re building a smart customer support system using:

- A Large Language Model (LLM)
- LangGraph to organize the workflow
- Pydantic for structured outputs

This app will:

- Take a **user review** as input.
- Evaluate **sentiment**: Positive or Negative (using LLM).
- Based on sentiment:
  - **Positive** → send **friendly positive response**.
  - **Negative** → first run **diagnosis** to understand issue type, tone, urgency, then send **negative response**.

![Customer Review Chatbot Using LangGraph: A Step-by-Step Guide(with LLM)](images/conditional_workflow_with_llm.png)

### Understanding Conditional Workflows in LangGraph: A Visual Breakdown

**START**

- The workflow begins here — this is the entry point where you provide the input data (the customer review).

**find_sentiment**

- The LLM checks if the review is positive or negative.
- It returns the sentiment in a structured JSON format.

**Conditional Edge (check_sentiment)**

- Checks the sentiment value.
- If `"positive"` → routes to **positive_response** node.
- If `"negative"` → routes to **run_diagnosis** node.

**positive_response**

- The LLM generates a friendly, warm thank you message for positive feedback.

**run_diagnosis**

- For negative reviews, the LLM evaluates the issue type, tone, and urgency.
- Returns a structured diagnosis to help formulate a proper response.

**negative_response**

- Based on the diagnosis, the LLM generates an empathetic and solution-oriented response.

**END**

- This is where the workflow ends. At this point, the final response has been generated and returned.

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
```

- **LLM Integration**: We import `ChatGoogleGenerativeAI` to power our chatbot.
- **Core Tools**: We pull in standard `langgraph` components and `pydantic` to enforce structured JSON outputs from our LLM.

### 2: Configure Environment Variables

- `.env`

```python
OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

```python
load_dotenv()
```

- **API Keys**: We define our API keys in a `.env` file (e.g. `GEMINI_API_KEY`).
- **Loading**: We use `dotenv.load_dotenv()` to securely load these credentials into our application's environment.

### 3: Initialize LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- **Model Selection**: We initialize the Gemini 2.5 Flash model using the `ChatGoogleGenerativeAI` class.
- **Instance**: This `model` instance will be used to generate responses and classifications throughout our workflow.

### 4: Define Schemas and Structured Output

```python
class SentimentSchema(BaseModel):

    sentiment: Literal["positive", "negative"] = Field(description='Sentiment of the review')
```

```python
class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')
```

```python
structured_model = model.with_structured_output(SentimentSchema)
structured_model2 = model.with_structured_output(DiagnosisSchema)
```

- **Pydantic Models**: We define `SentimentSchema` and `DiagnosisSchema` to specify exactly what fields the LLM should return.
- **Structured LLMs**: We create `structured_model` and `structured_model2` by calling `.with_structured_output()` on our base model. This guarantees the LLM will reply in a predictable JSON structure instead of free-text.

### 5: Define the State (ReviewState)

```python
class ReviewState(TypedDict):

    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str
```

- **State Tracking**: `ReviewState` holds the original review, the LLM-determined sentiment, any diagnosis dictionary, and the final response string.

### 6: Build the Graph

```python
graph = StateGraph(ReviewState)
```

- **Initialization**: Similar to Example 1, we start by creating a `StateGraph` object tied to our `ReviewState` schema.

### 7: Define Your Workflow Nodes (Functions)

- **find_sentiment**

```python
def find_sentiment(state: ReviewState) -> ReviewState:

    prompt = f'For the following review find out the sentiment \n {state["review"]}'
    sentiment = structured_model.invoke(prompt).sentiment

    return {'sentiment': sentiment}
```

- **Action**: Prompts the structured LLM to analyze the review and determine if it's positive or negative.
- **State Update**: Updates the `sentiment` field in the state with the result.

- **check_sentiment (Conditional Logic)**

```python
def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:

    if state['sentiment'] == 'positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'
```

- **Routing**: This conditional function looks at `state['sentiment']` to route to either `positive_response` or `run_diagnosis`.

- **positive_response**

```python
def positive_response(state: ReviewState) -> ReviewState:

    prompt = f"""Write a warm thank-you message in response to this review:
    \n\n\"{state['review']}\"\n
Also, kindly ask the user to leave feedback on our website."""

    response = model.invoke(prompt).content

    return {'response': response}
```

- **Action**: Uses the standard LLM (non-structured) to generate a warm, friendly thank-you message.
- **State Update**: Stores the generated message in the `response` field.

- **run_diagnosis**

```python
def run_diagnosis(state: ReviewState) -> ReviewState:

    prompt = f"""Diagnose this negative review:\n\n{state['review']}\n"
"Return issue_type, tone, and urgency.
"""
    response = structured_model2.invoke(prompt)

    return {'diagnosis': response.model_dump()}
```

- **Action**: Uses the second structured LLM to categorize the negative review by issue type, tone, and urgency.
- **State Update**: Dumps the structured Pydantic object into a dictionary and updates the `diagnosis` field.

- **negative_response**

```python
def negative_response(state: ReviewState) -> ReviewState:

    diagnosis = state['diagnosis']

    prompt = f"""You are a support assistant.
The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', and marked urgency as '{diagnosis['urgency']}'.
Write an empathetic, helpful resolution message.
"""
    response = model.invoke(prompt).content

    return {'response': response}
```

- **Action**: Takes the diagnosis details and uses the standard LLM to write an empathetic, customized resolution message.
- **State Update**: Stores the generated message in the `response` field.

### 8: Build the LangGraph Workflow

```python
# add nodes
graph.add_node('find_sentiment', find_sentiment)
graph.add_node('positive_response', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_response', negative_response)
```

- **Nodes**: We register all our Python functions as nodes.

```python
# add edges
graph.add_edge(START, 'find_sentiment')
graph.add_conditional_edges('find_sentiment', check_sentiment)
graph.add_edge('positive_response', END)
graph.add_edge('run_diagnosis', 'negative_response')
graph.add_edge('negative_response', END)
```

- **Edges**: We set up the standard flow from `START` to `find_sentiment`, the conditional edge out of `find_sentiment`, and the paths to `END`.

### 9: Compile the Workflow

```python
# compile graph
workflow = graph.compile()
```

- **Compilation**: Prepares the graph for execution, locking in the nodes and edges.

### 10: Execute the Workflow

```python
initial_state={
    'review': "I’ve been trying to log in for over an hour now, and the app keeps freezing on the authentication screen. I even tried reinstalling it, but no luck. This kind of bug is unacceptable, especially when it affects basic functionality."
}
final_output = workflow.invoke(initial_state)
print(final_output)
```

- **Invocation**: We pass a sample negative review into `workflow.invoke()`.
- **Result**: The workflow dynamically routes through the diagnosis and negative response nodes, printing the fully updated state at the end.

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Customer Review Chatbot Using LangGraph: A Step-by-Step Guide(with LLM) Graph](images/conditional_workflow_with_llm_graph.png)

## Conclusion

- In this tutorial, we learned about **conditional workflows** in LangGraph.
- Conditional workflows let us **choose different paths** based on input or state.
- We first built a workflow to **solve quadratic equations** using discriminant conditions.
- This workflow automatically decided whether roots were **real, repeated, or non-existent**.
- Then, we created an **LLM-based customer support workflow**.
- The workflow analyzed **user reviews** and checked their **sentiment**.
- Positive reviews received **friendly automated responses** immediately.
- Negative reviews were **diagnosed** for issue type, tone, and urgency.
  Based on the diagnosis, the system generated **empathetic and issue-specific replies**.
- Overall, conditional workflows make LangGraph s**mart, dynamic, and capable of handling multiple scenarios automatically**.
