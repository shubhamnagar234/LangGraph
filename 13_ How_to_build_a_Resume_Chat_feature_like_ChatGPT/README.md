# How to Build a Resume Chat Feature Like ChatGPT

## Overview

- **Resume Chat** means your chatbot can remember previous messages even after you refresh or close the page, and allows you to seamlessly switch between multiple different conversations.
- Without this feature, every time you start the chat, the conversation starts fresh and previous messages are lost.
- This tutorial upgrades our Streamlit UI by adding a sidebar that stores and retrieves multiple separate conversation threads, making it function exactly like ChatGPT's sidebar.

## Why Add Resume Chat?

- **Better User Experience**: Users don’t have to repeat themselves. They can jump back into an old task anytime.
- **Continuity**: Conversations feel natural, just like talking to a human.
- **Multi-Tasking**: You can have a coding task in one thread and a blog post draft in another without the contexts mixing.

![How to Build a Resume Chat Feature Like ChatGPT(with Streaming)](images/streamlit_resume_chat_1.png)

![How to Build a Resume Chat Feature Like ChatGPT (with Streaming)](images/streamlit_resume_chat_2.png)

## Project Architecture

### Plan of Action

- **Back-End (`langgraph_backend.py`)**: Remains completely unchanged. The LangGraph backend already uses `InMemorySaver`, which natively supports restoring state if we pass it the correct `thread_id`.
- **Front-End (`streamlit_frontend_threading.py`)**: We will significantly upgrade our Streamlit frontend to generate unique `uuid` thread IDs, manage a list of historical threads, and build a sidebar UI to allow users to switch between them.

### Execution Steps:

- **Utility Functions**: Create helper functions to generate IDs, start new chats, and load conversations from the backend.
- **Session Setup**: Upgrade `st.session_state` to store not just the current `message_history`, but also the `thread_id` and a list of all `chat_threads`.
- **Sidebar UI**: Build a sidebar with a "New Chat" button and a list of historical conversation buttons.
- **Main UI**: Display the active conversation and handle user input, streaming the AI response just like before.

![How to Build a Resume Chat Feature Like ChatGPT (Plan of Action)](images/project_architecture_plan_of_action_resume_chat.png)

## Step-by-Step Guide

## 1. Building the Backend (`langgraph_backend.py`)

### What We're Building

We are reusing the exact same stateful chatbot backend from the previous tutorials. It uses:

- A Large Language Model (LLM)
- LangGraph to organize the conversational workflow
- `InMemorySaver` for persistence (checkpointing) to remember chat history

Because we built it properly with `InMemorySaver`, the backend is already fully capable of resuming old chats—it just needs the frontend to remember and send back the correct `thread_id`!

![How to Build a Resume Chat Feature Like ChatGPT Code Workflow](images/how_to_build_a_resume_chat_feature_like_chatgpt_code_workflow.png)


### Understanding the Workflow: A Visual Breakdown

**START**

- The workflow begins here — the entry point where the user's message history and `thread_id` are received.

**chat_node**

- Extracts the current list of messages from the state.
- Passes the messages to the LLM to generate a response.
- Yields chunks of the AI's response in real-time.

**END**

- The workflow concludes and the backend checkpointer saves the entire conversation state against the active `thread_id`.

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

![How to Build a Resume Chat Feature Like ChatGPT Graph ](images/how_to_build_a_resume_chat_feature_like_chatgpt_graph.png)

## 2. Building the Frontend (`streamlit_frontend_threading.py`)

### 1: Imports and Utility Functions

```python
import streamlit as st
from langgraph_tool_backend import chatbot
from langchain_core.messages import HumanMessage, AIMessage
import uuid

def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])
```

- **Imports**: We import `uuid` to generate unique random IDs for our chat sessions.
- **`reset_chat`**: Generates a new `thread_id` and clears the frontend message history to start a fresh chat.
- **`load_conversation`**: Fetches historical messages directly from LangGraph's checkpointer using the specific `thread_id`.

### 2: Session Setup

```python
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

add_thread(st.session_state['thread_id'])
```

- **State Initialization**: We now store the active `thread_id` and a list of all `chat_threads` in `st.session_state`, alongside our standard `message_history`.

### 3: Sidebar UI

```python
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role': role, 'content': msg.content})

        st.session_state['message_history'] = temp_messages
```

- **New Chat**: A button that resets the chat area and generates a new thread ID.
- **History List**: We loop through all saved `chat_threads` in reverse order (newest first). Each thread ID becomes a clickable button.
- **Resuming**: When a user clicks a historical thread button, we set it as the active `thread_id`, fetch its messages from the LangGraph backend, and overwrite the frontend `message_history` so the UI instantly updates to show the old chat!

### 4: Main Chat UI & Handling Input

```python
# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
```

- **Display**: Loops through the active history and draws the chat bubbles.
- **Dynamic Config**: We dynamically pass the current active `thread_id` from `st.session_state` to the LangGraph `config`. This ensures the backend checkpointer always saves the new response to the correct thread!
- **AI Streaming Filter**: We use a helper generator (`ai_only_stream`) to filter the stream and yield only tokens belonging to `AIMessage`. This prevents backend tool messages from accidentally leaking into the UI stream.

![How to Build a Resume Chat Feature Like ChatGPT(with Streaming)](images/streamlit_resume_chat_1.png)

![How to Build a Resume Chat Feature Like ChatGPT (with Streaming)](images/streamlit_resume_chat_2.png)

## Conclusion

- In this tutorial, we successfully transformed our chatbot from a single-session tool into a multi-threaded assistant, exactly like ChatGPT.
- By managing a list of `uuid` thread IDs in Streamlit's `st.session_state`, we created a sidebar that allows users to seamlessly switch contexts.
- We leveraged LangGraph's `InMemorySaver` and its built-in `get_state()` method to pull historical conversations on demand.
- Our chatbot now remembers every conversation, even after starting new ones, making it highly robust and user-friendly!
