# Building a Chatbot with UI in LangGraph and Streamlit

## Overview

- This tutorial moves beyond terminal-based output and integrates a professional, visual web interface for your LangGraph agent using Streamlit.
- It transforms a backend logic flow into a real chatbot that users can interact with in real-time.
- The project is split into two parts: a backend that handles LLM logic using LangGraph, and a frontend that manages user interaction and chat history using Streamlit.

## Chat Interface in Streamlit

- **End-User Experience**: A Jupyter Notebook or terminal is not suitable for regular users. A UI makes the chatbot accessible and easy to use.
- **Conversation Continuity**: A proper chat interface visually represents the conversation history, distinguishing between User and AI responses.
- **State Management**: It provides a practical way to manage short-term memory (session state) on the client side, complementing the backend checkpointer.

![Chat-Interface in Streamlit](images/chat_interface_in_streamlit.png)

## Chat Interface in Streamlit (Components)

Building a chat interface in Streamlit involves two primary components:

- **Chat Message (`st.chat_message`)**: This is the container for displaying messages from the user or the assistant. It automatically formats the UI with appropriate icons based on the role.
- **Chat Input (`st.chat_input`)**: This component creates the input field at the bottom of the interface where users can type their messages.

![Chat-Interface in Streamlit (Components)](images/chat_interface_in_streamlit_components.png)

### Key Implementation Logic:

- **Managing State**: Because Streamlit reruns the entire script on every interaction, you must use st.session_state to store the message history. This prevents previous conversation turns from disappearing every time the user hits "Enter".
- **Displaying History**: Before processing a new input, loop through the st.session_state list to render the full chat history onto the screen.
- **Updating History**: After receiving user input and generating an AI response, both messages must be appended to the session state list to ensure they persist in the UI.

## Project Architecture

### Plan of Action

- The plan to build a UI for the LangGraph chatbot involves dividing the project into two main components: Back-End and Front-End.

- **Back-End (`langgraph_backend.py`)**: Contains the LangGraph workflow logic. It defines the state, the LLM node, the graph, and uses an in-memory checkpointer to maintain the conversation flow.
- **Front-End (`streamlit_frontend.py`)**: Contains the Streamlit user interface code. It interacts with the backend to send user inputs and display the chat messages using Streamlit's `session_state`.
- **Integration**: The front-end calls the back-end's `invoke` method, passing a `thread_id` to ensure the chatbot remembers past context.

![ Project Architecture (Plan of Action)](images/project_architecture_plan_of_action.png)

### Execution Steps:

- Learn Streamlit Basics: Understand how to build chat interfaces in Streamlit before connecting it to the chatbot.
- Setup Code: Organize the project into two separate files: one for the back-end logic and one for the front-end UI.
- Interface Components: Implement the core UI elements, specifically the chat message box and the user input box.
- Handle State: Use Streamlit's session state to manage conversation history effectively without losing data during script re-executions.
- Final Integration: Connect the LangGraph backend invoke function to the front-end to enable intelligent, context-aware responses.

## Step-by-Step Guide

## 1. Building the Backend (`langgraph_backend.py`)

### What We're Building

We're building a stateful chatbot backend using:

- A Large Language Model (LLM)
- LangGraph to organize the conversational workflow
- `InMemorySaver` for persistence (checkpointing) to remember chat history

This backend will:

- Take a **user message** as input and append it to the chat history.
- Pass the conversation context to the LLM to generate an **AI response**.
- Save the entire conversation as persistent state under a `thread_id`.
- Serve as the brain for our Streamlit frontend to power a real-time chat interface.

![Building a Chatbot with UI in LangGraph and Streamlit: A Step-by-Step Guide(with LLM) Code Workflow](images/building_a_chatbot_with_ui_in_langgraph_and_streamlit_code_workflow.png)

### Understanding the Workflow: A Visual Breakdown

**START**

- The workflow begins here — this is the entry point where the user's message history is received.

**chat_node**

- Extracts the current list of messages from the state.
- Passes the messages to the LLM to generate a response.
- Returns the updated list containing the new AI response, which is appended to the state.

**END**

- This is where the workflow ends. At this point, the final response is generated and returned to the frontend.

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

### 4: Workflow Graph

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

![Building a Chatbot with UI in LangGraph and Streamlit: A Step-by-Step Guide(with LLM) Graph](images/building_a_chatbot_with_ui_in_langgraph_and_streamlit_graph.png)

## 2. Building the Frontend (`streamlit_frontend.py`)

### 1: Importing Required Libraries

```python
import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

# Configuration for thread memory
CONFIG = {'configurable': {'thread_id': 'thread-1'}}
```

- **Streamlit**: Imports the `streamlit` library which creates our UI.
- **Backend**: Imports the compiled `chatbot` workflow we created in LangGraph.
- **HumanMessage**: Used to format the user's input before sending it to the backend.

### 2: Creating a Place to Store Messages (Session State)

```python
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []
```

- **Session State**: `st.session_state` works like temporary memory for the frontend.
- **Initialization**: We check if `message_history` exists; if not, we create an empty list.
- **Memory Retention**: This list stores all chat messages (both user and AI), ensuring the chat interface remembers the conversation across app refreshes.

### 3: Displaying Previous Messages

```python
# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])
```

- **Iteration**: We loop through all saved messages to rebuild the entire chat every time the app refreshes.
- **Roles and Bubbles**: Each message has a `role` (user or assistant). `st.chat_message()` draws the appropriate chat bubble.
- **Rendering**: `st.text()` prints the actual message content inside the chat bubble.

### 4: Getting User Input

```python
user_input = st.chat_input('Type here')
```

- **Chat Input Box**: Creates the message box at the bottom where the user types.
- **Capture**: When the user presses enter, their message is saved in `user_input`.

### 5: If User Sends a Message → Show It + Save It

```python
if user_input:
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)
```

- **Save to History**: We append the user's message to `message_history`.
- **Instant Display**: We immediately draw a user chat bubble and show the text on the screen, so it appears instantly.

### 6: Sending the User Message to LangGraph Backend

```python
    # Invoke backend
    response = chatbot.invoke({'messages': [HumanMessage(content=user_input)]}, config=CONFIG)
```

- **Backend Invocation**: We send the user message to our LangGraph chatbot using `.invoke()`.
- **Persistence Configuration**: We pass `CONFIG` which contains `thread_id='thread-1'`. This enables the backend to remember previous messages and save context.

### 7: Extracting the AI's Last Message

```python
    ai_message = response['messages'][-1].content
```

- **Message List**: The backend returns the entire updated list of messages.
- **Extracting Reply**: We slice `[-1]` to get the last message, which contains the new AI reply.

### 8: Saving and Showing the Assistant Reply

```python
    # add the AI response to message_history
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
    with st.chat_message('assistant'):
        st.text(ai_message)
```

- **Save AI Reply**: We append the new AI message to our frontend chat history.
- **Display**: We use the assistant message bubble to display the AI's response on the screen.

![Chat-Interface in Streamlit (with Memory)](images/chat_interface_in_streamlit_with_memory.png)

## Conclusion

- In this tutorial, we bridged the gap between backend AI logic and frontend user experience.
- We separated our concerns by maintaining LangGraph code in one file and Streamlit UI code in another.
- We learned how to use Streamlit's `st.chat_message` and `st.chat_input` components to build a professional interface.
- Crucially, we synced Streamlit's `session_state` with LangGraph's `checkpointer` (via `thread_id`), resulting in a chatbot that accurately remembers the context of the conversation.
