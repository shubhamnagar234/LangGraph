# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig
from dotenv import load_dotenv
from pathlib import Path
import sqlite3

# Load environment variables from the local directory
load_dotenv(Path(__file__).parent / ".env")

# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState, config: RunnableConfig) -> ChatState:
    messages = state["messages"]
    # Explicitly propagate config to ensure child LLM runs inherit thread metadata
    response = llm.invoke(messages, config=config)
    return {"messages": [response]}


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])

    return list(all_threads)
