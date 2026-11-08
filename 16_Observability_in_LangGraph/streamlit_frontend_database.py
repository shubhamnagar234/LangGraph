import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage
from langsmith import uuid7

# **************************************** utility functions *************************


def generate_thread_id():
    # LangSmith recommends using UUID v7 for time-ordered thread tracking
    return str(uuid7())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(st.session_state["thread_id"])
    st.session_state["message_history"] = []
    st.session_state["chat_titles"][thread_id] = "New Chat"


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])


# **************************************** Session Setup ******************************
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

# Populate chat titles for threads loaded from SQLite database
for tid in st.session_state["chat_threads"]:
    if tid not in st.session_state["chat_titles"]:
        messages = load_conversation(tid)
        first_user_msg = next(
            (m.content for m in messages if isinstance(m, HumanMessage)), None
        )
        st.session_state["chat_titles"][tid] = (
            first_user_msg[:25] if first_user_msg else "New Chat"
        )

add_thread(st.session_state["thread_id"])

if st.session_state["thread_id"] not in st.session_state["chat_titles"]:
    st.session_state["chat_titles"][st.session_state["thread_id"]] = "New Chat"


# **************************************** Sidebar UI *********************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    chat_title = st.session_state["chat_titles"].get(thread_id, "New Chat")
    if st.sidebar.button(chat_title, key=f"chat_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            temp_messages.append({"role": role, "content": msg.content})

        st.session_state["message_history"] = temp_messages


# **************************************** Main UI ************************************

# loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:

    # If chat only has default title → set first message as the title
    if (
        st.session_state["chat_titles"].get(st.session_state["thread_id"], "New Chat")
        == "New Chat"
    ):
        st.session_state["chat_titles"][st.session_state["thread_id"]] = user_input[:25]

    # first add the message to message_history
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

    # LangSmith thread grouping configuration:
    # Requires thread_id or session_id in metadata to track multi-turn conversations
    current_thread_id = str(st.session_state["thread_id"])
    CONFIG = {
        "configurable": {"thread_id": current_thread_id},
        "metadata": {
            "thread_id": current_thread_id,
            "session_id": current_thread_id,
        },
        "run_name": "chat_turn",
    }

    # assistant response with token streaming
    with st.chat_message("assistant"):

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage):
                    # yield only assistant tokens
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
