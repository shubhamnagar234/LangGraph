# Streaming in LangGraph

## What is Streaming?

- In LLMs, **streaming** means the model starts sending tokens (words) as soon as they're generated, instead of waiting for the entire response to be ready before returning it.
- Instead of a blank screen, you get a real-time, typewriter-like effect where text appears word-by-word.

## Why Streaming?

Streaming is crucial for building responsive and user-friendly LLM-based applications. It significantly improves the user experience by mimicking a human-like conversation and preventing the app from appearing frozen during long wait times

- **Standard Response (The Problem)**: When the chatbot is asked to write a long blog post (e.g., 500 words on cricket), the screen stays blank for several seconds while the LLM generates the entire text, then displays it all at once. This creates a poor user experience as the user must wait and the block of text is harder to read immediately.

- **Streaming Response (The Solution)**: In the upgraded version with streaming enabled, the chatbot generates and displays the response in a token-by-token typewriter effect. The text appears on the screen in real-time as it is being produced, which is more readable and feels much faster to the user.

### Key benefits include:

- **Faster Perceived Response Time**: You don’t wait for the complete answer. The reply appears instantly as the model begins generating.
- **Human-Like Conversation**: It feels natural, alive, and more interactive.
- **Better UX for Long Outputs**: When generating long text (e.g., 500-word essays, code), streaming keeps the user engaged and makes it easier to read.
- **Cost & Control**: If the user changes their mind or sees the output is wrong, they can stop the generation midway, saving tokens and time.

> **Generator**: In Python, a generator is a special type of iterator that allows you to generate values on the fly, one at a time, using the yield keyword instead of return.

## Chat Interface in Streamlit (with Streaming)

Building a chat interface in Streamlit with Streaming involves a primary component:

- **Chat Write (`st.write_stream()`)**: Utilizes Streamlit's built-in `st.write_stream()` helper to handle the typewriter effect automatically.

![Chat-Interface in Streamlit (with Streaming)](images/chat_interface_in_streamlit_with_streaming.png)

## Project Architecture

### Plan of Action

- **Back-End (`langgraph_backend.py`)**: Remains largely the same. It defines the state, the LLM node, and the LangGraph workflow. LangGraph natively supports streaming out-of-the-box.
- **Front-End (`streamlit_frontend_streaming.py`)**: We will update the frontend to use Streamlit's `st.write_stream()` method. We will transition from using the backend's `.invoke()` method to the `.stream()` method.

![ Project Architecture (Plan of Action) with Streaming](images/project_architecture_plan_of_action_with_streaming.png)

### Execution Steps:

- **Understand the Change**: Learn how `chatbot.stream()` differs from `chatbot.invoke()`.
- **Implement Generator**: Create a generator that extracts tokens from the LangGraph stream.
- **UI Rendering**: Use Streamlit's `st.write_stream` to automatically render the typewriter effect on the screen.
- **Maintain Memory**: Ensure the fully assembled response is still saved to `st.session_state` after the stream completes.

## Step-by-Step Guide

## 1. Building the Backend (`langgraph_backend.py`)

### What We're Building

We are reusing the stateful chatbot backend from the previous tutorial. It uses:

- A Large Language Model (LLM)
- LangGraph to organize the conversational workflow
- `InMemorySaver` for persistence (checkpointing) to remember chat history

The backend natively supports streaming without requiring structural changes to the graph itself.

![Building a Chatbot with UI in LangGraph and Streamlit with Streaming: A Step-by-Step Guide(with LLM) Code Workflow](images/building_a_chatbot_with_ui_in_langgraph_and_streamlit_with_streaming_code_workflow.png)

### Understanding the Workflow: A Visual Breakdown

**START**

- The workflow begins here — the entry point where the user's message history is received.

**chat_node**

- Extracts the current list of messages from the state.
- Passes the messages to the LLM to generate a response.
- When requested via `.stream()`, this node will yield chunks of the AI's response in real-time.

**END**

- The workflow concludes once the entire response has been streamed and the final state is updated.

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
```

- **Essential Imports**: We import necessary modules from LangGraph, LangChain, and Python typing for our state definition.
- **LLM Integration**: We import `ChatGoogleGenerativeAI` to power our joke generator and explainer.
- **Core Tools**: We pull in standard `langgraph` components to structure the workflow graph.
- **Persistence**: We import `InMemorySaver` from `langgraph.checkpoint.memory` — this is the checkpointer that saves state in RAM.

### 2: Configure Environment Variables

```python
load_dotenv()
```

- **API Keys**: We define our API keys in a `.env` file (e.g. `GEMINI_API_KEY`, `OPENAI_API_KEY`).
- **Environment Setup**: `load_dotenv()` loads the API keys from the environment to authenticate with Google GenAI.

### 3: Initialize the LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- **Model Initialization**: We initialize the `ChatGoogleGenerativeAI` model (`gemini-2.5-flash`) that will act as the brain of our chatbot.
- **Flexibility**: The commented-out OpenAI alternative makes it easy to switch providers.

### 4: Define the State (ChatState)

```python
# Define the state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

- **State Schema**: `ChatState` holds a list of messages. The `add_messages` annotation ensures new messages are appended to the history rather than overwriting it.
- **Shared Memory**: Every node in the workflow reads from and writes to this state, passing data forward automatically.

### 5: Build the Graph

```python
graph = StateGraph(ChatState)
```

- **Initialization**: We start by creating a `StateGraph` object tied to our `ChatState` schema.

### 6: Define Your Workflow Nodes (Functions)

- **`chat_node`**:

```python
def chat_node(state: ChatState) -> ChatState:
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}
```

- **Node Function**: `chat_node` extracts the current message list, passes it to the LLM, and returns the LLM's response to be added to the state.
- **Seamless Processing**: This node forms the core logic where user queries are processed and answered by the AI.

### 7: Build and Compile the Graph

```python
# Checkpointer
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
```

- **Nodes**: We register our two functions as nodes in the graph.
- **Edges**: We define the sequential flow: `START` → `chat_node` → `END`.
- **Memory Setup**: `InMemorySaver` is initialized as our checkpointer, giving our graph short-term memory across interactions.
- **Compilation**: The graph is compiled into a runnable `chatbot` object, ready to be imported by the frontend.

### 8: Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Building a Chatbot with UI in LangGraph and Streamlit with Streaming: A Step-by-Step Guide(with LLM) Graph](images/building_a_chatbot_with_ui_in_langgraph_and_streamlit_with_streaming_graph.png)

## 2. Building the Frontend (`streamlit_frontend_streaming.py`)

This is where the magic happens. We will update the Streamlit UI to handle the stream.

### 1: Importing Required Libraries

```python
import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

# Configuration for thread memory
CONFIG = {'configurable': {'thread_id': 'thread-1'}}
```

- **Streamlit**: Imports the `streamlit` library which creates our UI.
- **Backend**: Imports the compiled `chatbot` workflow from our backend.

### 2: Creating a Place to Store Messages (Session State)

```python
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []
```

- **Session State**: `st.session_state` works like temporary memory for the frontend.
- **Initialization**: If `message_history` doesn't exist, we create an empty list to store chat messages.

### 3: Displaying Previous Messages

```python
# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])
```

- **Iteration**: We loop through all saved messages to rebuild the chat UI every time the app refreshes.
- **Rendering**: `st.chat_message()` draws the appropriate chat bubble based on the role.

### 4: Getting User Input

```python
user_input = st.chat_input('Type here')
```

- **Chat Input Box**: Creates the message box at the bottom where the user types.

### 5: If User Sends a Message → Show It + Save It

```python
if user_input:
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)
```

- **Save to History**: We append the user's message to `message_history`.
- **Instant Display**: We immediately draw a user chat bubble and show the text on the screen.

### 6: Streaming the AI Response

This is the major change. Instead of `chatbot.invoke()`, we use `chatbot.stream()` and pass it to Streamlit's `st.write_stream()`.

```python
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            )
        )
```

- **`st.write_stream`**: This Streamlit function takes a generator, receives text chunks one-by-one, and writes them live to the UI (creating the typewriter effect).
- **`chatbot.stream()`**: We request a stream from LangGraph. The `stream_mode='messages'` flag tells it to stream chunks of the LLM's message token-by-token.
- **Generator Comprehension**: `message_chunk.content for message_chunk...` extracts just the text content from each token chunk and feeds it to `write_stream`.

### 7: Saving the Assembled Assistant Reply

```python
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
```

- **Final Value**: When `st.write_stream` finishes typing, it returns the full, final assembled string. This is captured in `ai_message`.
- **Save to History**: We save this complete final answer to our `st.session_state` so the frontend remembers it for the next chat turn.

![Chat-Interface in Streamlit (with Streaming)](images/chat_interface_in_streamlit_with_streaming.png)

## Conclusion

- In this tutorial, we significantly upgraded the user experience of our LangGraph chatbot by introducing **streaming**.
- Streaming provides a much more engaging, human-like interaction by displaying text token-by-token, completely eliminating the "frozen screen" wait time.
- The backend required zero structural changes—LangGraph natively supports streaming through the `.stream()` method.
- On the frontend, Streamlit makes streaming incredibly simple with the `st.write_stream()` function, perfectly complimenting LangGraph's streaming capabilities.
