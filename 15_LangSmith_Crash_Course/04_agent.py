import os
import requests

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.tools import tool
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools import DuckDuckGoSearchRun

# Corrected import
from langchain_classic.agents import create_react_agent, AgentExecutor

# from langchain import hub
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()

search_tool = DuckDuckGoSearchRun()

os.environ["LANGCHAIN_PROJECT"] = "ReAct Agent"


@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches the current weather data for a given city.
    """
    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {"appid": os.getenv("OPENWEATHER_API_KEY"), "q": city, "units": "metric"}

    response = requests.get(url, params=params, timeout=15)

    return response.text


# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

parser = StrOutputParser()

# Step 2: Pull the ReAct prompt from LangChain Hub
# prompt = hub.pull(
#     "hwchase17/react",
#     dangerously_pull_public_prompt=True
# )

client = Client()

prompt = client.pull_prompt("hwchase17/react", dangerously_pull_public_prompt=True)

# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm, tools=[search_tool, get_weather_data], prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent, tools=[search_tool, get_weather_data], verbose=True, max_iterations=5
)

# What is the release date of Avengers: Doomsday?
# What is the current temperature of Delhi?
# Identify the birthplace city of Mahatma Gandhi (search) and give its current temperature.

# Step 5: Invoke
response = agent_executor.invoke({"input": "Identify the birthplace city of Mahatma Gandhi (search) and give its current temperature."})

print(response)
print(response["output"])
