# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAIs
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities.duckduckgo_search import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import tool
from dotenv import load_dotenv
from pathlib import Path
import os
import sqlite3
import requests

os.environ["LANGSMITH_PROJECT"] = "LangGraph Tool"

# Load environment variables
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path if _env_path.exists() else None)
load_dotenv()  # Fallback to parent/working directory .env if present

# -------------------
# 1. LLM
# -------------------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# -------------------
# 2. Tools
# -------------------
# Tools
search_wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=search_wrapper, handle_tool_error=True)


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    try:
        api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "POGTOQA5IH5IO6FY")
        url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
        r = requests.get(url, timeout=10)
        return r.json()
    except Exception as e:
        return {"error": f"Failed to retrieve stock quote for {symbol}: {str(e)}"}


tools = [search_tool, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)


# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 4. Nodes
# -------------------
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools, handle_tool_errors=True)

# -------------------
# 5. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Helper
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
