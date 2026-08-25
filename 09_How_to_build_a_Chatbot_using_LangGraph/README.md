# How to build a Chatbot using LangGraph

We will build a basic chatbot using LangGraph, and we will also add memory so the chatbot can remember the conversation.

## Example: Question-Answering Chatbot With Memory

We are building a simple question-answering chatbot using LangGraph.
We also add memory, so the chatbot remembers previous messages even after multiple turns.
This is very important because without memory, every time the loop runs, the chatbot forgets the old conversation.

![Question-Answering Chatbot With Memory](images/question_answering_chatbot_with_memory.png)

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
```

- **LLM Integration**: We import `ChatOpenAI` or `ChatGoogleGenerativeAI` to power our chatbot interactions.
- **Core Tools**: We pull in standard `langgraph` components like `StateGraph`, `START`, and `END` to structure our workflow state.
- **Memory Tools**: `MemorySaver` and `add_messages` are imported to handle conversation history and persistence.

### 2: Define the State (ChatState)

```python
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]
```

- **State Definition**: We define `ChatState` which strictly expects a list of `BaseMessage` objects.
- **Message Appending**: `Annotated[..., add_messages]` is a LangGraph-specific pattern that tells the state to _append_ new messages to the existing list, rather than overwriting it entirely.
- **Memory Foundation**: This single field holds the entire conversation history, serving as the chatbot's memory.

### 3: Initialize LLM and Define Chat Node

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

def chat_node(state: ChatState):

    # take user query from state
    messages = state['messages']

    # send to llm
    response = llm.invoke(messages)

    # response store state
    return {'messages': [response]}
```

- **Model Selection**: We initialize the Gemini 2.5 Flash model using the `ChatGoogleGenerativeAI` class.
- **Node Action**: The `chat_node` function takes the entire message history from the state and sends it to the LLM.
- **State Update**: It returns the LLM's response. Because we used `add_messages` in our state definition, LangGraph automatically appends this new response to the conversation history!

### 4: Build and Compile the Graph (With Memory)

```python
graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

checkpointer = MemorySaver()
chatbot = graph.compile(checkpointer=checkpointer)
```

- **Initialization & Structure**: We create the `StateGraph`, add our single `chat_node`, and define the simple `START` -> `chat_node` -> `END` workflow.
- **Memory Checkpointer**: We instantiate a `MemorySaver()` which stores conversation snapshots locally in memory.
- **Compilation**: We compile the graph, explicitly passing `checkpointer=checkpointer`. This enables the persistence layer so the chatbot can remember interactions!

### 5: Execute the Workflow (Initial Test)

```python
initial_state = {
    'messages': [HumanMessage(content='What is the capital of india')]
}

config = {'configurable': {'thread_id': '1'}}
chatbot.invoke(initial_state, config=config)['messages'][-1].content
```

- **Configuration**: We define a `config` dictionary with a `thread_id`. This ID is crucial—it's how LangGraph knows which specific conversation to pull from memory.
- **Invocation**: We pass an initial user question and the configuration to the chatbot.
- **Result**: The chatbot processes the question and outputs the correct answer, storing both the question and answer under `thread_id: '1'`.

### 6: Running the Chatbot Loop

```python
thread_id = '1'
while True:
    user_message = input("Type here")
    print("User: " , user_message)
    if user_message.strip().lower() in ['exit','quit','bye']:
        break
    config = {'configurable': {'thread_id': thread_id}}
    response = chatbot.invoke({'messages': [HumanMessage(content = user_message)]}, config=config)
    print('AI: ', response['messages'][-1].content)
```

- **Continuous Conversation**: We set up a simple `while` loop to take continuous terminal input from the user.
- **Consistent Thread**: By keeping the `thread_id` the same, every new message is appended to the _same_ conversation history.
- **Intelligent Memory**: Because the LLM receives the full accumulated history on each turn, it can answer follow-up questions accurately!

### Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Question-Answering Chatbot With Memory Graph](images/question_answering_chatbot_with_memory_graph.png)

## Conclusion

Here is what your code does in simple words:

- You created a chatbot using LangGraph.
- The chatbot can answer any question using the LLM.
- You added **memory**, so the chatbot remembers your old messages.
- Even inside a loop, the chatbot doesn’t forget your state.
- `MemorySaver()` saves the whole conversation using a `thread_id`.
- The workflow is extremely simple: `User` → `LLM` → `Response` → `Memory` → `Repeat`
