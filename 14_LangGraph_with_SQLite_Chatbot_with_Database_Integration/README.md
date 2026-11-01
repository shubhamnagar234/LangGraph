# LangGraph + SQLite | Chatbot with Database Integration

## Overview

- In the previous chapter, we built a multi-threaded chatbot using LangGraph's `InMemorySaver`. While it worked seamlessly during the session, **in-memory storage is volatile**: as soon as the server restarts or the app reloads, all historical conversations are completely lost.
- In this tutorial, we upgrade our chatbot to use **true persistent database storage** powered by **SQLite** (`SqliteSaver`).
- All conversation threads, user interactions, and LLM responses are automatically written to a local SQLite database (`chatbot.db`). Even after shutting down the server, restarting your computer, or refreshing the browser, your conversations remain intact and ready to be resumed.
- Additionally, we enhance the Streamlit sidebar to display **meaningful chat titles** (derived dynamically from the user's first prompt, e.g., _"Hello! My name is Shubham"_) rather than cryptic UUID strings.

## Why Database Persistence? (SQLite Integration)

- **Permanent Long-Term Storage**: Checkpoints are written to disk in `chatbot.db`. Closing the app or restarting the server never deletes your data.
- **Dynamic Thread Discovery**: Using `checkpointer.list(None)`, the backend inspects the database to retrieve every historical conversation thread ID, automatically populating the sidebar on launch.
- **Human-Readable Chat Titles**: Instead of generic UUID numbers, chat titles dynamically display the first 25 characters of the user's initial prompt (e.g., _"Hello! My name is Aarav"_), creating an authentic ChatGPT-style experience.
- **Thread Isolation & Context Integrity**: Each conversation has its own distinct `thread_id` persisted in SQLite tables, preventing cross-talk and context contamination between topics.
- **Real-Time Streaming with Persistence**: Tokens stream live to the UI as they are generated, and the complete state is safely checkpointed to SQLite once generation finishes.

![LangGraph + SQLite Chatbot with Database Integration](images/sqlite_chatbot_with_db_1.png)

![LangGraph + SQLite Chatbot Switching Conversations](images/sqlite_chatbot_with_db_2.png)

## Project Architecture

### Plan of Action

- **Back-End (`langgraph_database_backend.py`)**:
  - Connect to a local SQLite database (`chatbot.db`) with `check_same_thread=False` to ensure thread safety across Streamlit's runtime.
  - Replace `InMemorySaver` with `SqliteSaver` from `langgraph.checkpoint.sqlite`.
  - Expose a `retrieve_all_threads()` function to extract all distinct thread IDs stored in SQLite checkpoints.
- **Front-End (`streamlit_frontend_database.py`)**:
  - On startup, call `retrieve_all_threads()` to populate the sidebar with all conversations stored in the database.
  - Automatically derive and cache readable titles (`chat_titles`) by inspecting the first human message in each thread (`user_input[:25]`).
  - Provide a "New Chat" button to start fresh conversations with new UUIDs.
  - Stream AI responses token-by-token using `chatbot.stream()` and Streamlit's `st.write_stream()`.

### Execution Steps:

- **Database Connection & Checkpointer**: Initialize SQLite and attach `SqliteSaver` to our LangGraph state graph.
- **Thread Extraction**: Use `checkpointer.list(None)` to discover all unique conversation threads.
- **Session & Title Hydration**: Initialize `st.session_state` with threads and human-friendly titles fetched from SQLite.
- **Sidebar UI**: Render clickable buttons for each historical conversation and a "New Chat" creator.
- **Main Chat & Token Streaming**: Render message histories and stream responses in real-time.

![LangGraph + SQLite Chatbot with Database Integration (Plan of Action)](images/project_architecture_plan_of_action_langraph_sqlite_chatbot_with_database_integration.png)

---

## Step-by-Step Guide

## 1. Building the Backend (`langgraph_database_backend.py`)

### What We're Building

Our backend constructs a stateful conversational workflow using:

- **LLM**: Google Gemini (`gemini-2.5-flash`) via `langchain-google-genai` (with optional OpenAI support).
- **LangGraph**: Orchestrating the conversation graph (`START` → `chat_node` → `END`).
- **SQLite Checkpointer (`SqliteSaver`)**: Persisting checkpoint state into a local disk database (`chatbot.db`).
- **Thread Discovery (`retrieve_all_threads`)**: Querying the checkpointer to return all saved session threads.

![LangGraph with SQLite Chatbot Code Workflow](images/langgraph_with_sqlite_chatbot_with_database_integration_workflow.png)

### Understanding the Workflow: A Visual Breakdown

**START**

- The entry point where the user's message input and thread configuration (`thread_id`) enter the graph.

**chat_node**

- Extracts the message history from the state.
- Passes messages to the LLM to generate the next response.
- Appends the assistant's reply back to the message state.

**END**

- Execution concludes, and `SqliteSaver` commits the updated state snapshot to `chatbot.db`.

---

### 1: Import & Setup

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3
```

- **Core LangGraph & LangChain**: Imports `StateGraph`, `START`, `END`, `BaseMessage`, and `add_messages`.
- **Database Persistence**: We import `sqlite3` and `SqliteSaver` from `langgraph.checkpoint.sqlite`.
- **Environment Management**: `load_dotenv` handles loading API keys securely.

### 2: Configure Environment Variables

```python
load_dotenv()
```

- Loads your `GEMINI_API_KEY` (or `OPENAI_API_KEY`) from the `.env` file into the environment.

### 3: Initialize the LLM

```python
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

- We initialize `ChatGoogleGenerativeAI` configured with `gemini-2.5-flash`.
- An optional OpenAI `ChatOpenAI(model="gpt-4o-mini")` setup is provided for easy switching.

### 4: Define the State (ChatState)

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

- **`ChatState`**: Holds the conversation messages.
- **`add_messages` Reducer**: Appends new human and AI messages to the existing list rather than overwriting previous history.

### 5: Define the Workflow Node (`chat_node`)

```python
def chat_node(state: ChatState) -> ChatState:
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}
```

- Receives the accumulated conversation history from `state['messages']`.
- Invokes the LLM to generate a response.
- Returns a dictionary with the new `response` wrapped in a list.

### 6: Configure SQLite Database & Checkpointer

```python
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn=conn)
```

- **`sqlite3.connect`**: Connects to or creates the local `chatbot.db` database file.
- **`check_same_thread=False`**: Critical for web frameworks like Streamlit where different user interactions or streaming loops execute across distinct worker threads.
- **`SqliteSaver(conn=conn)`**: Acts as our persistence engine, automatically serializing and saving state checkpoints into SQLite tables.

### 7: Build and Compile the Graph

```python
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
```

- **Node Registration**: Registers `chat_node`.
- **Edge Routing**: Routes execution from `START` → `chat_node` → `END`.
- **Compilation**: Compiles the graph with `checkpointer=checkpointer`, producing the executable `chatbot` runnable.

### 8: Retrieve Stored Threads (`retrieve_all_threads`)

```python
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)
```

- **`checkpointer.list(None)`**: Queries all checkpoint records saved in the SQLite database.
- **Thread Extraction**: Pulls the unique `thread_id` from each checkpoint's configurable dictionary and returns them as a list to the frontend.

### 9: Workflow Graph

```python
from IPython.display import Image
Image(chatbot.get_graph().draw_mermaid_png())
```

![LangGraph with SQLite Chatbot with Database Integration Graph](images/langgraph_with_sqlite_chatbot_with_database_integration_graph.png)

---

## 2. Building the Frontend (`streamlit_frontend_database.py`)

### 1: Imports and Utility Functions

```python
import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# **************************************** utility functions *************************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []
    st.session_state['chat_titles'][thread_id] = "New Chat"

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get('messages', [])
```

- **`generate_thread_id`**: Creates a new random UUID for distinct chat sessions.
- **`reset_chat`**: Generates a new thread, registers it in `chat_threads`, clears the active message display, and defaults its title to `"New Chat"`.
- **`add_thread`**: Appends the thread ID to our session thread list if not already present.
- **`load_conversation`**: Calls `chatbot.get_state()` with the `thread_id` to retrieve historical messages directly from SQLite.

### 2: Session Setup & Database Thread Hydration

```python
# **************************************** Session Setup ******************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

# Populate chat titles for threads loaded from SQLite database
for tid in st.session_state['chat_threads']:
    if tid not in st.session_state["chat_titles"]:
        messages = load_conversation(tid)
        first_user_msg = next((m.content for m in messages if isinstance(m, HumanMessage)), None)
        st.session_state["chat_titles"][tid] = first_user_msg[:25] if first_user_msg else "New Chat"

add_thread(st.session_state['thread_id'])

if st.session_state['thread_id'] not in st.session_state["chat_titles"]:
    st.session_state["chat_titles"][st.session_state['thread_id']] = "New Chat"
```

- **Database Hydration**: `st.session_state['chat_threads']` is populated directly by `retrieve_all_threads()`, loading all previously persisted conversations on startup.
- **Dynamic Title Generation**: For each thread loaded from the database, we fetch its messages via `load_conversation(tid)`, find the first `HumanMessage`, and take its first 25 characters (`first_user_msg[:25]`). If empty, it defaults to `"New Chat"`.

### 3: Sidebar UI & Thread Switching

```python
# **************************************** Sidebar UI *********************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    chat_title = st.session_state["chat_titles"].get(thread_id, "New Chat")
    if st.sidebar.button(chat_title, key=f"chat_{thread_id}"):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})

        st.session_state['message_history'] = temp_messages
```

- **"New Chat" Button**: Clears the conversation area and prepares a fresh thread.
- **Reverse Chronological List**: Renders conversation buttons in reverse order (`[::-1]`), putting the newest conversations at the top.
- **Readable Labels**: Buttons display `chat_title` instead of raw UUIDs.
- **Thread Switching**: Clicking any conversation button retrieves its historical messages from SQLite and populates `st.session_state['message_history']`, immediately rendering the old conversation.

### 4: Main Chat UI & Real-Time Token Streaming

```python
# **************************************** Main UI ************************************

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:

    # If chat only has default title → set first message as the title
    if st.session_state["chat_titles"].get(st.session_state['thread_id'], "New Chat") == "New Chat":
        st.session_state["chat_titles"][st.session_state['thread_id']] = user_input[:25]

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn",
    }

    # assistant response with token streaming
    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    # yield only assistant tokens
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
```

- **Message Rendering**: Displays historical dialogue using `st.chat_message`.
- **First-Message Title Assignment**: When the user sends their first message in a new conversation, the title is automatically updated from `"New Chat"` to `user_input[:25]`.
- **Configurable `thread_id`**: Injects the active `thread_id` into `CONFIG`, telling LangGraph and `SqliteSaver` where to commit the new checkpoint.
- **Token Streaming Filter (`ai_only_stream`)**: Filters out non-assistant stream chunks and yields tokens to `st.write_stream()` for a real-time typewriter effect.
- **State Synchronization**: Once streaming finishes, the complete AI message is added to `st.session_state['message_history']`.

---

## Testing & Application Walkthrough

### 1. Starting a New Conversation

Clicking **"New Chat"** instantly creates a clean conversation canvas:

![Creating a New Chat](images/sqlite_chatbot_with_db_3.png)

### 2. Multi-Threaded Persistence in Action

When chatting across different sessions (e.g., Shubham asking for a palindrome program and Aarav asking for an anagram program), both conversations and their respective states are saved permanently in `chatbot.db`:

![Shubham Conversation Saved](images/sqlite_chatbot_with_db_4.png)

![Aarav Conversation Saved](images/sqlite_chatbot_with_db_5.png)

---

## SQLite Database Under the Hood

When `SqliteSaver` is initialized, it automatically creates and manages internal SQLite tables inside `chatbot.db`:

- **`checkpoints`**: Stores serialized snapshots of graph state for every thread and execution step.
- **`checkpoint_blobs`**: Stores larger payloads and serialized objects.
- **`checkpoint_writes`**: Tracks pending writes and intermediate channel updates.

Because everything is committed to disk, restarting the Streamlit server or turning off your machine does not wipe out your conversations!

---

## Installation & Running the Application

### 1. Install Required Packages

Make sure you have installed the required dependencies, including `langgraph-checkpoint-sqlite`:

```bash
pip install langgraph langgraph-checkpoint-sqlite langchain-google-genai streamlit python-dotenv
```

### 2. Configure Your API Key

Create a `.env` file in the root of your project:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the Streamlit Application

Launch the Streamlit app from your terminal:

```bash
streamlit run .\streamlit_frontend_database.py
```

---

## Conclusion

- In this tutorial, we transitioned our chatbot from volatile in-memory persistence to **production-ready SQLite database persistence**.
- With **`SqliteSaver`**, conversation histories are permanently stored on disk in `chatbot.db`, surviving app restarts, server redeployments, and page refreshes.
- By leveraging **`checkpointer.list(None)`**, the application dynamically discovers and loads all previous threads on startup.
- We upgraded the user interface with **dynamic, human-friendly conversation titles** and **real-time token streaming**, delivering a robust, ChatGPT-caliber chatbot experience.
