# Iterative Workflows in LangGraph

## What is an Iterative Workflow in LangGraph?

- An _iterative workflow_ (or looping workflow) in LangGraph is a workflow where two or more nodes keep looping until a certain condition becomes true.
- You can think of it like a cycle that continues until you get the result you want.
- Until now, we have learned three types of workflows: Sequential (one after another), Parallel (at the same time), and Conditional (branching based on conditions). Iterative workflows add the ability to repeat steps.
- This approach is ideal for applications where an AI agent needs to continually refine its output, such as generating content and evaluating it until it meets a quality threshold.

![Iterative Workflow in LangGraph](images/iterative_workflow.png)

## Why Iterative Workflows?

- Iterative workflows help us build self-correcting agents that improve their own work.
- It’s like asking: "Is this output good enough? If not, improve it and check again."
- Iterative Workflow means running a set of steps in a cycle until a specific criteria or rule is met.
- This makes your workflow autonomous, because it can evaluate and refine its own outputs without manual intervention.
- They allow for continuous improvement inside workflows.
- We can handle tasks that require multiple drafts, edits, or feedback loops.
- They are especially useful for content creation, code generation, and complex AI tasks where the first attempt is rarely perfect.

## Example 1: Auto-Generate Tweets Using LangGraph: A Step-by-Step Guide(with LLM)

To understand this workflow easily, let’s take a real example.
Imagine you are a busy person and don’t have time to write tweets every day.
So you create an **AI agent** that generates tweets for you automatically.

But sometimes the tweet it generates is not good enough.
Maybe:

- It is too long
- It is not clear
- It does not match the topic
- It needs improvement

So we create a loop:

**User → Tweet Generator → Evaluator → (Approve or Improve) → Tweet Generator → Evaluator … until approved**

![Auto-Generate Tweets Using LangGraph: A Step-by-Step Guide(with LLM)](images/iterative_workflow_with_llm.png)

## How the Workflow Works

Here’s what happens step-by-step:

**1. User gives a topic**
The user will enter a topic like:

- Benefits of AI in education
- Healthy lifestyle tips
- Motivation for students

**2. Tweet Generator node**
This node generates a tweet/post based on the topic.

Example output:

```bash
AI is changing education by making learning faster and smarter.
```

**3. Tweet Evaluator node**
This node checks the generated tweet and gives feedback based on rules like:

- Is it clear?
- Is it short enough?
- Is it meaningful?
- Will it perform well on social media?

Evaluator also returns:

- **status = approved**
  or
- **status = needs_improvement**

**4. If status = approved → END**
Tweet is good → workflow stops.

**5. If status = needs_improvement → Go to Optimizer node**
Optimizer takes the evaluator feedback and creates a **better, improved version** of the tweet.

Then the improved tweet goes **back to the Evaluator**, and the loop continues until the evaluator approves it.

## Why This Workflow Is Useful?

Because in real life, content creation always needs improvement.
This workflow allows the AI to **refine its output** again and again until it meets your quality standards.

This is the true power of **Agentic AI**:
AI behaves like an agent that improves its own work without you doing anything manually.

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph,START, END
from typing import TypedDict, Literal, Annotated
from langchain_core.messages import SystemMessage, HumanMessage
import operator
from dotenv import load_dotenv
```

- **LLM Integration**: We import `ChatGoogleGenerativeAI` to power our tweet generator and evaluator.
- **Core Tools**: We pull in standard `langgraph` components and standard Python types to structure our workflow state.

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
# generator_llm = ChatOpenAI(model='gpt-4o-mini')
# evaluator_llm = ChatOpenAI(model='gpt-4o-mini')
# optimizer_llm = ChatOpenAI(model='gpt-4o-mini')

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
generator_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
evaluator_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
optimizer_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- **Model Selection**: We initialize three instances of the Gemini 2.5 Flash model for generation, evaluation, and optimization.
- **Modularity**: Separating these instances allows us to potentially swap out different models for different tasks later.

### 4: Define Schemas and Structured Output

```python
from pydantic import BaseModel, Field

class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the tweet.")
```

```python
structured_evaluator_llm = evaluator_llm.with_structured_output(TweetEvaluation)
```

- **Pydantic Models**: We define `TweetEvaluation` to specify exactly what fields the evaluator LLM should return (status and feedback).
- **Structured LLMs**: We create `structured_evaluator_llm` to guarantee the LLM will reply in a predictable JSON structure instead of free-text.

### 5: Define the State (TweetState)

```python
class TweetState(TypedDict):

    topic: str
    tweet: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int

    tweet_history: Annotated[list[str], operator.add]
    feedback_history: Annotated[list[str], operator.add]
```

- **State Tracking**: `TweetState` holds the topic, the generated tweet, the evaluation status, feedback, and current iteration count.
- **History Tracking**: The `Annotated[list[str], operator.add]` fields automatically append new tweets and feedback to a list rather than overwriting them, which is critical for loops!

### 6: Build the Graph

```python
graph = StateGraph(TweetState)
```

- **Initialization**: We start by creating a `StateGraph` object tied to our `TweetState` schema.

### 7: Define Your Workflow Nodes (Functions)

- **generate_tweet**

```python
def generate_tweet(state: TweetState) -> TweetState:

    # prompt
    messages = [
        SystemMessage(content="You are a funny and clever Twitter/X influencer."),
        HumanMessage(content=f"""
Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

Rules:
- Do NOT use question-answer format.
- Max 280 characters.
- Use observational humor, irony, sarcasm, or cultural references.
- Think in meme logic, punchlines, or relatable takes.
- Use simple, day to day english
""")
    ]

    # send generator_llm
    response = generator_llm.invoke(messages).content

    # return response
    return {'tweet': response, 'tweet_history': [response]}
```

- **Action**: Uses the `generator_llm` to draft a funny tweet based on the topic provided in the state.
- **State Update**: Updates the `tweet` string and appends it to the `tweet_history`.

- **evaluate_tweet**

```python
def evaluate_tweet(state: TweetState) -> TweetState:

    # prompt
    messages = [
    SystemMessage(content="You are a ruthless, no-laugh-given Twitter critic. You evaluate tweets based on humor, originality, virality, and tweet format."),
    HumanMessage(content=f"""
Evaluate the following tweet:

Tweet: "{state['tweet']}"

Use the criteria below to evaluate the tweet:

1. Originality – Is this fresh, or have you seen it a hundred times before?
2. Humor – Did it genuinely make you smile, laugh, or chuckle?
3. Punchiness – Is it short, sharp, and scroll-stopping?
4. Virality Potential – Would people retweet or share it?
5. Format – Is it a well-formed tweet (not a setup-punchline joke, not a Q&A joke, and under 280 characters)?

Auto-reject if:
- It's written in question-answer format (e.g., "Why did..." or "What happens when...")
- It exceeds 280 characters
- It reads like a traditional setup-punchline joke
- Dont end with generic, throwaway, or deflating lines that weaken the humor (e.g., “Masterpieces of the auntie-uncle universe” or vague summaries)

### Respond ONLY in structured format:
- evaluation: "approved" or "needs_improvement"
- feedback: One paragraph explaining the strengths and weaknesses
""")
]

    response = structured_evaluator_llm.invoke(messages)

    return {'evaluation':response.evaluation, 'feedback': response.feedback, 'feedback_history': [response.feedback]}
```

- **Action**: The `structured_evaluator_llm` acts as a strict critic, checking the tweet against rules and returning structured JSON.
- **State Update**: Updates the `evaluation` string, the `feedback` string, and appends the feedback to `feedback_history`.

- **optimize_tweet**

```python
def optimize_tweet(state: TweetState) -> TweetState:

    messages = [
        SystemMessage(content="You punch up tweets for virality and humor based on given feedback."),
        HumanMessage(content=f"""
Improve the tweet based on this feedback:
"{state['feedback']}"

Topic: "{state['topic']}"
Original Tweet:
{state['tweet']}

Re-write it as a short, viral-worthy tweet. Avoid Q&A style and stay under 280 characters.
""")
    ]

    response = optimizer_llm.invoke(messages).content
    iteration = state['iteration'] + 1

    return {'tweet': response, 'iteration': iteration, 'tweet_history': [response]}
```

- **Action**: Takes the feedback from the evaluator and rewrites the tweet to be funnier and more viral.
- **State Update**: Replaces the `tweet`, increments the `iteration` count, and appends the new tweet to the history.

- **route_evaluation (Conditional Logic)**

```python
def route_evaluation(state: TweetState) -> Literal["approved", "needs_improvement"]:

    if state['evaluation'] == 'approved' or state['iteration'] >= state['max_iteration']:
        return 'approved'
    else:
        return 'needs_improvement'
```

- **Routing**: This function determines if we break the loop (`approved`) or send the tweet to the optimizer (`needs_improvement`).
- **Loop Protection**: It also checks if `iteration >= max_iteration` to prevent the workflow from looping forever!

### 8: Build the LangGraph Workflow

```python
graph.add_node('generate', generate_tweet)
graph.add_node('evaluate', evaluate_tweet)
graph.add_node('optimize', optimize_tweet)
```

- **Nodes**: We register our generator, evaluator, and optimizer functions into the graph.

```python
graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')

graph.add_conditional_edges('evaluate', route_evaluation, {'approved': END, 'needs_improvement': 'optimize'})
graph.add_edge('optimize', 'evaluate')
```

- **Edges**: We set the initial sequence `START` -> `generate` -> `evaluate`.
- **The Loop**: We use `add_conditional_edges` to route to either `END` or `optimize`. If routed to `optimize`, it sends it back to `evaluate`, creating the loop!

### 9: Compile the Workflow

```python
workflow = graph.compile()
```

- **Compilation**: Prepares the graph for execution, locking in the nodes and edges.

### 10: Execute the Workflow

```python
initial_state = {
    "topic": "Working From Home",
    "iteration": 1,
    "max_iteration": 5
}
result = workflow.invoke(initial_state)
```

- **Invocation**: We pass an initial state with a topic and start at iteration 1.
- **Result**: The loop runs, and the workflow stops when the tweet is approved or hits 5 iterations.

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Auto-Generate Tweets Using LangGraph: A Step-by-Step Guide(with LLM) Graph](images/iterative_workflow_with_llm_graph.png)

## Conclusion

Here, we learned how to build an iterative or looping workflow in Agentic AI. We understood that this type of workflow is useful when we need to improve an output again and again until it becomes good enough.

- We took a real-world example of generating a tweet when someone is busy and cannot write one manually. First, the generator creates a tweet, and then the evaluator checks it. If the tweet is good, the workflow ends. If it is not good, the evaluator sends it to the optimizer, which improves the tweet and sends it back for evaluation again.
- This loop continues until the tweet meets our criteria. With this, you now understand how iterative workflows help in refining content step by step and creating better final results.
