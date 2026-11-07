# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

os.environ["LANGSMITH_PROJECT"] = "Sequential LLM App"

load_dotenv()

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}", input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text \n {text}",
    input_variables=["text"],
)


# If using ChatOpenAI
# Initialize ChatOpenAI
# model1 = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
# model2 = ChatOpenAI(model="gpt-4o", temperature=0.5)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
model2 = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.5)

parser = StrOutputParser()

# chain1 = prompt1 | model1 | parser
# chain2 = prompt2 | model2 | parser

# chain = chain1 | chain2

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config = {
    "run_name": "Sequential Chain",
    "tags": ["llm app", "report generation", "summarization"],
    "metadata": {
        # "model1": "gpt-4o-mini",
        # "model1": "gpt-4o",
        "model1": "gemini-2.5-flash",
        "model2": "gemini-3.6-flash",
        "model1_temperature": 0.7,
        "model2_temperature": 0.5,
        "parser": "StrOutputParser",
    },
}

result = chain.invoke({"topic": "Generative AI"}, config=config)

print(result)
