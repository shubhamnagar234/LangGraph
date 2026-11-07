# LangSmith Crash Course | LangSmith Tutorial for Beginners | Observability in GenAI

## Why do we need LangSmith?

- LangSmith is primarily used for observability in GenAI applications. As systems become more complex—such as LLM workflows, agents, or RAG systems—it becomes difficult to debug issues like increased latency or unintended costs.
- LangSmith allows you to trace and inspect every step of your application's execution, making it an essential tool for debugging, monitoring, and optimizing performance.

## Undestands LangSmith with Examples

### Example 1: AI Job Application Assistant

This example involves an AI-powered job application assistant to explain the need for tools like LangSmith.

**The Problem Scenario:**

- A startup identifies a common struggle for graduating students who are job hunting.
- Students often manually search job boards like naukri.com, filter through listings, study Job Descriptions (JDs), and then modify their resumes to match those specific requirements.
- An automated system can handle this process, but as the workflow becomes complex—involving multi-step stages or branches—it creates a "black box" that is difficult to debug if performance drops or latency increases.

![AI Job Application Assistant Workflow Steps](images/00_general_and_definition/example_1_ai_job_application_assistant_1.png)
_Figure 1: High-level 5-stage workflow of the AI Job Application Assistant: Reading the Job Description (JD) from a link or PDF, searching user portfolio and resume, matching relevant skills, generating tailored cover letter, and proofreading for grammar and tone._

![AI Job Application Assistant Workflow](images/00_general_and_definition/example_1_ai_job_application_assistant_2.png)
_Figure 2: High-level architectural diagram of the multi-step AI Job Application Assistant integrated with LangSmith observability and debugging: tracing each step across external platforms (Naukri, LinkedIn, Wellfound) to identify latency bottlenecks, debug failures, and monitor performance._

![AI Job Application Assistant 5-Step Pipeline](images/00_general_and_definition/example_1_ai_job_application_assistant_3.png)
_Figure 3: Granular 5-stage breakdown of the Job Application Assistant pipeline (JD Text Extraction → User Portfolio Search → Skill Matching → Cover Letter Generation → Proofread & Refine), showing the sub-components where silent failures can occur._

### Example 2: AI Research Assistant Agent

The second example presented in the video is an AI-powered Research Assistant agent designed to streamline the academic research process.

**How it works:**

- Input: A researcher provides a topic (e.g., 'Solar Energy').
- Data Gathering: The agent automatically fetches relevant academic research papers from databases like Google Scholar or arXiv.org.
- Analysis & Extraction: It studies each paper and extracts key insights and points.
- Reporting: It summarizes all findings into a structured, final report, which the user can then query for specific questions.

![AI Research Assistant Step-by-Step Flow](images/00_general_and_definition/example_2_ai_research_assistant_agent_1.png)
_Figure 4: Step-by-step workflow of the AI Research Assistant agent: query intake, searching academic sources (Google Scholar, arXiv.org), reading papers and extracting key points, generating summaries with citations, and handling user follow-up questions._

![AI Research Assistant Expected Workflow and Architecture](images/00_general_and_definition/example_2_ai_research_assistant_agent_2.png)
_Figure 5: Expected linear workflow for the AI Research Assistant alongside system overview, step-by-step mechanism, and problem description (cost & loop issues caused by prompt instructions to keep refining until perfection)._

**The Problem (Cost & Loop Issues):**

- The narrator explains a scenario where an update to the agent’s system prompt—specifically adding an instruction to keep refining the report until it reaches 'perfection'—caused an unintended loop.
- Instead of stopping after a good draft, the agent would re-run the entire retrieval and summary process repeatedly if it felt the quality wasn't 'perfect,' leading to uncontrolled costs and inefficient resource usage.

![AI Research Assistant Loop and Cost Spike](images/00_general_and_definition/example_2_ai_research_assistant_agent_3.png)
_Figure 6: Prompt engineering bug causing an autonomous agent loop—illustrating how repeated retrieval and generation cycles cause unexpected token costs and latency._

### Example 3: RAG Based Assistant

The third example described in the video is a RAG (Retrieval-Augmented Generation) chatbot designed for large organizations like TCS to handle employee queries about company policies.

**How it works:**

- Input: New employees (freshers) ask questions about complex internal rules, such as leave policies, notice periods, or health insurance.
- Retrieval: The system retrieves relevant chunks of information from the company's knowledge base and provides them to an LLM (Large Language Model) alongside the user's question.
- Generation: The LLM combines the question and the retrieved context to generate a precise answer.

![RAG Based Assistant Conversational Flow](images/00_general_and_definition/example_3_rag_based_assistant_1.png)
_Figure 7: Standard conversational flow of the RAG-based assistant: user query intake, knowledge base document retrieval, LLM answer generation from context, and conversational delivery to the user._

![RAG Based Assistant Architecture and Enterprise Overview](images/00_general_and_definition/example_3_rag_based_assistant_2.png)
_Figure 8: Architecture and operation of the HR Policy RAG assistant at enterprise scale (TCS), detailing query intake, knowledge base retrieval, generation, and common production issues (retriever errors vs generator errors)._

**The Problem (Quality & Retrieval Issues):**

- In production, users often complain about poor answer quality.
- This is typically caused by retriever errors, where the system fails to fetch the correct, relevant information from the knowledge source for a given question.
- LangSmith helps developers debug these RAG systems by tracing the flow of data, helping them identify exactly where the retrieval process fails.

![TCS HR Policy RAG Failure Analysis](images/00_general_and_definition/example_3_rag_based_assistant_3.png)
_Figure 9: Debugging RAG systems in production—differentiating between Retriever Errors (fetching irrelevant knowledge chunks from company docs) and Generator Errors (model hallucination or context misuse)._

### What LangSmith Brings to the Table

- LangSmith helps turn this "black box" into a "white box" by providing observability into every step of the agentic process, allowing developers to identify exactly which component is causing delays or failures.

## Observability

- Observability is the ability to understand a system's internal state by examining it's external outputs, like logs, metrics, and traces.
- It allows you to diagnose issues, understand performance, and improve reliability by analyzing data generated by the system.
- Essentially, it's about being able to answer "why" something is happening within a system, even if you didn't anticipate the problem.

### Why is Observability Important?

- In the context of GenAI, observability refers to gaining deep, internal visibility into complex systems like LLM workflows, agents, and RAG applications.

- As these applications grow in complexity, they often behave like "black boxes"—making it difficult to debug issues such as unexpected latency, high costs, or poor output quality.

### Key benefits of observability with LangSmith:

- **Turning "Black Box" into "White Box":** It provides a step-by-step view of what happens within every component during an execution, allowing developers to see exactly what is happening under the hood.

- **Deep Tracing:** Every single execution (or "trace") is recorded, capturing inputs, outputs, and intermediate states for every component.

- **Pinpointing the Culprit:** By visualizing the execution path, developers can quickly identify specific bottlenecks or failures—whether it's a prompt issue, a retrieval error in a RAG system, or an infinite loop in an agent.

- **Comprehensive Monitoring:** Beyond tracing, it allows for tracking key system metrics such as token usage, cost, latency, and error rates over time, which is essential for production-level applications.

## What is LangSmith?

- LangSmith is a unified observability & evaluation platform where teams can debug, test, and monitor AI app performance.

## What does LangSmith Trace?

LangSmith provides deep observability by tracing the entire execution path of your GenAI application, transforming it from a "black box" into a "white box". Specifically, it captures the following during every execution:

- Input and Output
- All the intermediate steps
- Latency
- Token usage
- Cost
- Error
- Tags
- Metadata
- Feedback

- **Inputs and Outputs**: Every user request (input) and the final response (output) are recorded, allowing you to see exactly what triggered the system and what it returned.
- **Intermediate States & Steps**: It logs every step and transition within your workflow, which is crucial for systems like RAG (retrieval-augmented generation) or agentic workflows.
- **Component-Level Execution**: You can inspect how individual components, such as retrievers, prompt templates, or specific LLM calls, behave during an execution.
- **Performance Metrics**: For every trace, LangSmith captures vital data including:
  - **Latency**: The total time taken for an execution and individual component delays.
  - **Token Usage**: Monitoring how many tokens are consumed, which helps in understanding and managing operational costs.
  - **Error Rates**: Identifying where a failure occurs if a request doesn't complete successfully.
    By tracking these elements, you can pinpoint the specific component causing a bottleneck or error, whether it is a faulty retrieval step, an inefficient prompt, or an unexpected LLM behavior.

## Setup Environment for LangSmith

To enable observability and automated tracing in your Python environment for LangChain, LangGraph, and Google Gemini / OpenAI models:

1. **Install dependencies:**
   ```bash
   pip install -U langsmith langchain langchain-google-genai langchain-openai python-dotenv
   ```
2. **Configure your `.env` file:**
   ```env
   LANGSMITH_TRACING=true
   LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
   LANGSMITH_API_KEY="lsv2_pt_your_api_key_here"
   LANGSMITH_PROJECT="default"
   GOOGLE_API_KEY="your_google_api_key"
   # OPENAI_API_KEY="your_openai_api_key"
   ```

![LangSmith Sign Up & Login](images/00_langsmith_setup/00_langsmith_setup_1.png)
_Figure 10: Signing up and logging into the LangSmith platform via GitHub or Google._

![LangSmith Onboarding Workspace Setup](images/00_langsmith_setup/00_langsmith_setup_2.png)
_Figure 11: LangSmith onboarding screen after initial sign-in: selecting between integrating an existing agent or starting fresh to configure your workspace._

![Settings API Keys Dashboard](images/00_langsmith_setup/00_langsmith_setup_3.png)
_Figure 12: Navigating to Settings → API Keys in LangSmith to manage personal workspace credentials and initialize API key creation._

![Create LangSmith API Key](images/00_langsmith_setup/00_langsmith_setup_4.png)
_Figure 13: Generating a personal LangSmith API key (`lsv2_pt_...`) under Settings → API Keys for authenticating application traces.\_

## Core Concepts of LangSmith

LangSmith is built on three fundamental concepts that help organize and debug Generative AI applications:

- **Project**: This represents your entire LLM-based application. Any time you build a new AI tool or workflow, it is categorized as a unique project in LangSmith.
- **Trace**: A trace corresponds to one single, end-to-end execution of your project. Every time a user interacts with your application and it runs from start to finish, LangSmith records that specific execution as a trace.
- **Run**: Within every trace, your application uses multiple components (such as prompt templates, LLMs, or output parsers). Each of these individual component executions is called a "run." By tracking every run, you gain granular visibility into how each part of your system performs

![Core Concepts: Project, Trace, Run](images/00_general_and_definition/core_concepts_of_langsmith.png)
_Figure 14: Core LangSmith Concepts hierarchy: Projects organize applications, Traces track end-to-end executions, and Runs represent individual steps._

## Hands-on Implementations & Tracing

### 1. Simple LLM Call Tracing (`01_simple_llm_call.py`)

In `01_simple_llm_call.py`, we construct a basic LCEL chain: `prompt | model | parser` querying _"What is the capital of India?"_ using `gemini-2.5-flash`:

```python
# If using ChatOpenAI
# from langchain_openai import ChatOpenAI
# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini")

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model | parser

# Run it
result = chain.invoke({"question": "What is the capital of India?"})
print(result)
```

Because `LANGSMITH_TRACING=true` is set, LangSmith automatically intercepts and logs the complete trace.

#### Complete Code Explanation & Architecture

The `01_simple_llm_call.py` script illustrates the fundamental building blocks of LangChain Expression Language (LCEL) and LangSmith's zero-configuration auto-tracing:

1. **Environment Setup & Tracing Activation (`load_dotenv()`)**:
   - `load_dotenv()` reads `.env` variables into the process environment.
   - When `LANGSMITH_TRACING="true"` and `LANGSMITH_API_KEY` are present in `.env`, LangChain's internal callback manager automatically registers the LangSmith tracer globally. No explicit decorator or SDK instrumentation is needed for standard LangChain runnables.
2. **Prompt Template Construction (`PromptTemplate.from_template`)**:
   - `prompt = PromptTemplate.from_template("{question}")` builds a runnable template with a dynamic `{question}` parameter. When passed a dictionary `{"question": "..."}`, it formats and emits a structured `PromptValue`.
3. **Model & Output Parser Initialization**:
   - `model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")` initializes Google's Gemini 2.5 Flash model interface.
   - `parser = StrOutputParser()` converts the model's complex `AIMessage` response object into a clean, human-readable Python string.
4. **LCEL Composition with Pipe Operator (`|`)**:
   - `chain = prompt | model | parser` constructs a `RunnableSequence`. Data flows automatically: `input dict -> prompt formatting -> model token generation -> string parsing`.
5. **Execution & Traced Invocation**:
   - `result = chain.invoke({"question": "What is the capital of India?"})` executes the entire pipeline synchronously.

#### Observability & LangSmith Tracing Connection

- **Trace Initialization in Dashboard**: LangSmith catches the `RunnableSequence` invocation and creates a root trace (**Figure 15**), logging overall execution latency (1.43s), status, and token consumption.
- **Latency, Token & Cost Breakdown**: The metadata tooltip (**Figure 16**) details input prompt tokens, output tokens, reasoning tokens, and provides an automatic real-time dollar cost breakdown.
- **Granular Multi-Query Logging**: Running subsequent queries (e.g., querying France vs India) records distinct entries in the project run table (**Figure 17**), allowing instant comparison of execution times (1.39s vs 1.89s).
- **Exact Input/Output Visibility**: Inspecting the individual run details (**Figure 18**) shows the raw JSON payload passed into each step and the exact text stream returned by Gemini.

![Simple LLM Call Trace in Project Runs](images/01_simple_llm_call/01_simple_llm_call_1.png)
_Figure 15: Project runs dashboard recording the execution latency (1.43s), status, and token consumption for the simple LLM call._

- **Step Progression & Context**: Executing `01_simple_llm_call.py` triggers a basic prompt-model-parser chain. LangSmith immediately intercepts this call via environment variables and logs this initial root run in the project table, recording an overall 1.43s round-trip latency and a successful status.

![Token and Cost Breakdown Tooltip](images/01_simple_llm_call/01_simple_llm_call_2.png)
_Figure 16: Real-time latency, token usage, and cost breakdown tooltip for the Gemini LLM call (showing input tokens, output tokens, reasoning tokens, and execution time of 1.45s)._

- **Follow-up from Figure 15 to Figure 16**: Continuing from the initial run in Figure 15, hovering over the execution badges exposes this detailed cost and token metric tooltip. It provides an immediate audit of prompt tokens, completion tokens, reasoning tokens, and calculated dollar expenditure without leaving the dashboard.

![Project Runs Multi-Query Table](images/01_simple_llm_call/01_simple_llm_call_3.png)
_Figure 17: Project runs table logging multiple sequential queries (`What is the capital of France?` and `What is the capital of India?`), comparing execution latencies (1.39s vs 1.89s) and success statuses side-by-side._

- **Follow-up from Figure 16 to Figure 17**: Moving from single-query telemetry in Figure 16, executing additional prompts in succession (querying both France and India) populates this comparative table. This allows developers to instantly compare latencies (1.39s vs 1.89s) and confirm reliable execution across different inputs.

![LLM Call Detailed Input and Output](images/01_simple_llm_call/01_simple_llm_call_4.png)
_Figure 18: Detailed run inspection showing exact input variables sent to the model and the response returned._

- **Follow-up from Figure 17 to Figure 18**: Selecting the India query from the table in Figure 17 opens this dedicated run drilldown panel. It reveals the exact formatted dictionary payload sent to Gemini and displays the verbatim generated string output alongside raw message structures.

---

### 2. Sequential Chains with Custom Tags & Metadata (`02_sequential_chain.py`)

In `02_sequential_chain.py`, we execute a multi-step sequential workflow: generating a comprehensive report on Generative AI and subsequently feeding that report into a second LLM to produce a 5-pointer executive summary:

```python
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
```

#### Complete Code Explanation & Architecture

The `02_sequential_chain.py` script demonstrates how to construct multi-stage generative pipelines where outputs of one model feed directly into another, alongside custom project routing, tags, and execution metadata:

1. **Dedicated Project Routing (`os.environ["LANGSMITH_PROJECT"]`)**:
   - Setting `os.environ["LANGSMITH_PROJECT"] = "Sequential LLM App"` ensures that traces from this script are routed into a distinct, dedicated workspace project in LangSmith rather than the default container.
2. **Two-Stage Prompt Templates**:
   - `prompt1`: Accepts `{topic}` and requests a full-length, detailed report.
   - `prompt2`: Accepts `{text}` (the report output from stage 1) and instructs the model to extract a 5-point executive summary.
3. **Multi-Model Orchestration with Different Hyperparameters**:
   - `model1`: Configured with `gemini-2.5-flash` at `temperature=0.7` to encourage rich, exploratory prose for the initial report generation.
   - `model2`: Configured with `gemini-3.6-flash` at `temperature=0.5` to prioritize conciseness, discipline, and factual precision during summarization.
4. **Linear Pipeline Composition (`|`)**:
   - `chain = prompt1 | model1 | parser | prompt2 | model2 | parser` connects the six runnables into a single seamless `RunnableSequence`. The string output produced by the first `parser` directly fulfills the `{text}` variable expected by `prompt2`.
5. **Runtime Configuration Dictionary (`config`)**:
   - `"run_name": "Sequential Chain"` overrides the default generic `"RunnableSequence"` label in the LangSmith dashboard.
   - `"tags": ["llm app", "report generation", "summarization"]` indexes the run with searchable taxonomic keywords for rapid filtering.
   - `"metadata": {...}` attaches arbitrary key-value pairs (`model1`, `model2`, temperatures, parser type) directly to the trace payload for auditability and experiment tracking.

#### Observability & LangSmith Tracing Connection

- **Project Isolation & Dashboard Overview**: In the LangSmith Projects dashboard (**Figure 19**), executions are partitioned cleanly into the `"Sequential LLM App"` project workspace, displaying trace counts and latency metrics.
- **Traces Table & Custom Run Naming**: Opening the project runs table (**Figure 20**) showcases the explicit custom run name `"Sequential Chain"`, assigned tags, and error status tracking.
- **End-to-End Waterfall Execution**: The waterfall timeline view (**Figure 21**) unpacks overall latency (4.19s), showing the exact duration and token usage of each individual LLM invocation across both pipeline stages.
- **Stage 1 LLM Execution Drilldown**: Drilling down into Stage 1 (**Figure 22**) reveals detailed metrics for `gemini-2.5-flash` generating the comprehensive topic report, with prompt/completion token consumption and cost breakdown.
- **Stage 2 Attributes & Step Tags**: Opening Stage 2's run attributes (**Figure 23**) reveals granular step tags (`seq:step:5`) and model hyperparameters for the concise summarization pass.
- **Global Custom Tags & Metadata Drawer**: Opening the parent trace attributes drawer (**Figure 24**) confirms that all custom Python metadata keys (`model1`, `model2`, `temperature`) and tags (`summarization`, `llm app`, `report generation`) configured in code are captured and indexed inside LangSmith.

![LangSmith Projects Dashboard Showing Sequential LLM App](images/02_sequential_chain/02_sequential_chain_1.png)
_Figure 19: LangSmith Projects dashboard displaying isolated telemetry for the "Sequential LLM App" project with real-time trace counts and recent execution timestamps._

- **Step Progression & Context**: Running `02_sequential_chain.py` configures a multi-stage sequential pipeline isolated into its own project. In the LangSmith Projects dashboard, the `"Sequential LLM App"` workspace displays active trace counts and execution timestamps separate from other applications.

![Sequential Chain Traces List](images/02_sequential_chain/02_sequential_chain_5.png)
_Figure 20: Traces table showcasing the explicit custom run name "Sequential Chain", assigned tags, and error status tracking._

- **Follow-up from Figure 19 to Figure 20**: Clicking into the "Sequential LLM App" project seen in Figure 19 opens this project traces table. Here, our custom run name `"Sequential Chain"` is clearly displayed alongside assigned tags and execution health indicators.

![Sequential Chain Waterfall Execution](images/02_sequential_chain/02_sequential_chain_6.png)
_Figure 21: Waterfall execution trace breaking down overall latency (4.19s), prompt & completion token consumption, and child step latency across both LLM stages._

- **Follow-up from Figure 20 to Figure 21**: Clicking on the "Sequential Chain" trace from Figure 20 expands this execution waterfall. It breaks down the 4.19s total latency into two sequential LLM stages, displaying the duration, prompt tokens, and completion tokens for both Stage 1 and Stage 2.

![Stage 1 LLM Execution Drilldown in LangSmith](images/02_sequential_chain/02_sequential_chain_3.png)
_Figure 22: Granular trace drilldown of Stage 1 (gemini-2.5-flash) generating the comprehensive topic report, showing exact input prompt tokens, output completion tokens, latency, and cost calculation._

- **Follow-up from Figure 21 to Figure 22**: Drilling down from the waterfall overview into Stage 1 (`gemini-2.5-flash`), this inspection view details the initial research report generation. It tracks the exact prompt inputs, generated response text, and token cost before passing output to Stage 2.

![Stage 2 Attributes and Tag Inspection](images/02_sequential_chain/02_sequential_chain_4.png)
_Figure 23: Run attributes and metadata inspection drawer for Stage 2 (gemini-2.5-flash summary generation), displaying run ID, custom tag hierarchy (seq:step:5), model hyperparameters, and runtime metadata._

- **Follow-up from Figure 22 to Figure 23**: Following the handoff from Stage 1, opening the attributes panel for Stage 2 highlights how custom step-level tags (`seq:step:5`) and model hyperparameters were captured during the concise summarization pass.

![Custom Tags and Metadata in Attributes Panel](images/02_sequential_chain/02_sequential_chain_7.png)
_Figure 24: Attributes panel proving how custom Python tags (`summarization`, `llm app`, `report generation`) and metadata dictionaries (`model1`, `model2`, `temperature`) configured in code appear directly inside LangSmith._

- **Follow-up from Figure 23 to Figure 24**: Transitioning from step-level details to the parent root span, opening the top-level attributes drawer confirms that all custom Python metadata dictionaries (model configurations, temperatures) and global tags configured in code are fully indexed in LangSmith.

---

## Tracing RAG App

RAG apps have two big failure modes:

- Retriever errors: wrong/irrelevant docs retrieved
- Generator errors: model hullucinate or misuses context

In production, it's often unclear where the failure happened. Was the retriever bad, or did the LLM ignore the docs?

- LangSmith automatically records"
  - User query
  - Retrieved documents
  - LLM prompt (with inserted docs)
  - LLM response

- For retriever errors, inspect the retrieved documents to see if they were relevant.
- For generator errors, inspect the LLM prompt and response to see if the model understood the context.

**How to use LangSmith to achieve observability in a RAG (Retrieval-Augmented Generation) application.**
By default, LangSmith tracks LangChain 'runnables', but you can gain deeper insights by tracing your entire pipeline.

**Key takeaways for tracing RAG applications:**

- **Handling Partial Tracing**: If your application involves custom Python functions (like loading PDFs, document splitting, or embedding) that aren't native LangChain runnables, they won't be traced automatically. You can use the traceable decorator from LangSmith to manually wrap and trace these functions.
- **End-to-End Visibility**: By using traceable, you can ensure your entire workflow, from document ingestion to query response, is captured in one view.
- **Debugging Latency and Costs**: Tracing allows you to identify which specific components (e.g., retrieval versus generation) are responsible for high latency or excessive token usage.
- **Adding Metadata**: You can attach custom tags and metadata to specific components to track details like the model name, embedding dimensions, or loader types, which helps in analyzing performance across different runs.

![Tracing RAG Application Architecture](images/00_general_and_definition/tracing_rag_app.png)
_Figure 25: Tracing a RAG application workflow in LangChain and LangSmith: the user question branches into direct question passthrough and retriever context lookup, which merge into the prompt template, followed by LLM invocation and output parsing._

- **RAG Architecture & Observability Overview**: Before exploring individual RAG iterations, this diagram visualizes the dual-branch dataflow in a traceable LangChain RAG pipeline: the user question splits into direct passthrough and vectorstore similarity search, merging into the prompt template for LLM generation and string parsing.

### RAG v1: Identifying Retrieval vs Generator Errors (`03_rag_v1.py`)

In `03_rag_v1.py`, we implement a standard RAG pipeline indexing sections of `islr.pdf`. When we run a query like _"What is GLM?"_, the model returns _"I don't know"_. LangSmith lets us instantly inspect the retrieved documents to verify whether the retriever or the generator was at fault:

```python
# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()  # expects GOOGLE_API_KEY / OPENAI_API_KEY in .env

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # <-- change to your PDF filename

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
all_docs = loader.load()  # one Document per page

# Load Title pages (1-5 for Authors) + GLM chapter (pages 150-162 for GLM)
docs = (
    all_docs[:5] + all_docs[150:162]
)  # ~17 pages, ~30 chunks (stays well under the 100 RPM limit)

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
splits = splitter.split_documents(docs)
print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")


# 3) Embed + index
# If using OpenAIEmbeddings
# Initialize OpenAIEmbeddings
# emb = OpenAIEmbeddings(model="text-embedding-3-small")

# If using ChatGoogleGenerativeAI
# Initialize GoogleGenerativeAIEmbeddings
emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vs = FAISS.from_documents(splits, emb)
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

# 5) Chain
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


parallel = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

chain = parallel | prompt | llm | StrOutputParser()

# 6) Ask questions
print("PDF RAG ready. Ask a question (or type 'exit' / Ctrl+C to exit).")
while True:
    try:
        q = input("\nQ: ")
        if not q or q.strip().lower() in ["exit", "quit", "q"]:
            break
        ans = chain.invoke(q.strip())
        print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break
```

#### Complete Code Explanation & Architecture

The `03_rag_v1.py` script constructs a classic RAG (Retrieval-Augmented Generation) pipeline over an academic textbook (_An Introduction to Statistical Learning_ - `islr.pdf`):

1. **Selective Document Ingestion (`PyPDFLoader`)**:
   - Loads pages using `PyPDFLoader`. To avoid overwhelming free-tier API rate limits (100 RPM limit) while maintaining semantic focus, it slices title pages (`all_docs[:5]`) and the Generalized Linear Models (GLM) chapter (`all_docs[150:162]`).
2. **Text Chunking (`RecursiveCharacterTextSplitter`)**:
   - `splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)` splits pages into manageable chunks while preserving paragraph boundaries and sentence flow across overlaps.
3. **Dense Vector Indexing (`FAISS` + `GoogleGenerativeAIEmbeddings`)**:
   - Converts text chunks into vector embeddings via `models/gemini-embedding-001` and indexes them in an in-memory `FAISS` vector database.
   - `vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})` exposes a retriever interface that fetches the top 4 most semantically similar chunks for any user question.
4. **Strict Grounding System Prompt**:
   - System instructions enforce strict grounding: `"Answer ONLY from the provided context. If not found, say you don't know."` This deliberately prohibits the LLM from using its parametric pre-trained knowledge to answer questions outside the retrieved text.
5. **LCEL Parallel Assembly (`RunnableParallel`)**:
   - Uses `RunnableParallel` to execute the retriever branch (`retriever | RunnableLambda(format_docs)`) and the query passthrough branch (`RunnablePassthrough()`) concurrently before passing both into `prompt | llm | StrOutputParser()`.
6. **Interactive CLI Loop**:
   - Continuously prompts the user for questions until `'exit'` is entered.

#### Observability & LangSmith Tracing Connection

- **Project Workspace & Trace Ingestion**: In the LangSmith dashboard (**Figure 26**), all runs are ingested into the dedicated `"RAG Chatbot"` project workspace.
- **Validating Expected Retrieval with Author Query**: In terminal testing (**Figure 27**), asking _"Who is the author of the book?"_ correctly retrieves the title pages and generates the accurate author list.
- **Traces Table Verification**: LangSmith logs the successful author query trace (**Figure 28**), showing a clean execution in 3.34s with zero errors.
- **Successful Retrieval Waterfall Drilldown**: Expanding the trace waterfall (**Figure 29**) separates the 0.70s vector retriever span from the 2.51s `gemini-2.5-flash` synthesis span.
- **Comparative Side-by-Side Analysis**: LangSmith's comparative runs view (**Figure 30**) places the failed GLM query (3.53s) alongside the author query (3.34s) to contrast retriever behaviors.
- **Detecting Retrieval Failure at Runtime**: Running the unindexed query _"What is the full form of GLM?"_ produces the terminal response: `"A: I don't know. The full form of GLM is not provided in the context."` (**Figure 31**).
- **End-to-End Pipeline Visualization**: LangSmith records the full execution trace (**Figure 32**), tracking the parallel context retrieval and generation steps.
- **Root Cause Isolation (Retriever vs Generator)**: Inspecting the retrieved documents inside the `map:key:context` span (**Figure 33**) reveals that the retrieved pages discussed linear regression formulas rather than the GLM definition page. This immediately proves a **Retriever Error** (the knowledge chunks were missing or ranked lower) rather than a **Generator Error** (the model correctly followed instructions and refused to hallucinate).
- **Environment Reproducibility**: LangSmith logs complete runtime telemetry (**Figure 34**), capturing Python versions, dependencies, and OS platform details to enable effortless debugging across environments.

![LangSmith Projects Dashboard for RAG Chatbot](images/03_rag_v1/03_rag_v1_2.png)
_Figure 26: LangSmith Projects dashboard displaying the "RAG Chatbot" project workspace tracking all document retrieval and question-answering runs._

- **Step Progression & Context**: Launching the RAG chatbot tutorial partitions document indexing and QA runs into the dedicated `"RAG Chatbot"` workspace. In the Projects dashboard, the workspace shows 7 recorded traces tracking retrieval and generation attempts.

![Terminal Output for Successful RAG Author Query](images/03_rag_v1/03_rag_v1_1.png)
_Figure 27: Terminal console executing 03_rag_v1.py for a successful query: "Who is the author of the book?", correctly retrieving textbook title pages and listing Gareth James, Daniela Witten, Trevor Hastie, and Robert Tibshirani._

- **Follow-up from Figure 26 to Figure 27**: Inside the local terminal, executing `03_rag_v1.py` for a known indexed topic ("Who is the author of the book?") successfully retrieves the title pages and prints the correct author names (Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani).

![Traces Table for Successful RAG Author Query](images/03_rag_v1/03_rag_v1_3.png)
_Figure 28: Traces table in LangSmith recording the successful author query trace (ChatGoogleGenerativeAI execution lasting 3.34s) with zero errors._

- **Follow-up from Figure 27 to Figure 28**: Transitioning from the local console in Figure 27 to LangSmith, the traces table records this successful author query as a clean root run lasting 3.34s with zero operational errors.

![Successful RAG Query Waterfall Trace](images/03_rag_v1/03_rag_v1_5.png)
_Figure 29: Trace waterfall drilldown for the successful author query, dissecting context retrieval via VectorStoreRetriever (0.70s) and subsequent synthesis in gemini-2.5-flash (2.51s)._

- **Follow-up from Figure 28 to Figure 29**: Clicking the author query trace from Figure 28 opens this waterfall drilldown. It isolates the 0.70s vector retriever lookup from the 2.51s `gemini-2.5-flash` synthesis span, verifying healthy latency distribution across components.

![Comparative Traces View: Failed GLM vs Successful Author Query](images/03_rag_v1/03_rag_v1_7.png)
_Figure 30: Side-by-side comparative traces view in LangSmith contrasting the failed GLM query (3.53s) against the successful author query (3.34s), allowing rapid disparity diagnosis._

- **Follow-up from Figure 29 to Figure 30**: Moving to the multi-run comparative table, LangSmith places this successful author query (3.34s) directly adjacent to a failed GLM query (3.53s), setting up an investigation into why one succeeded while the other failed.

![Terminal Output for Failed RAG Query](images/03_rag_v1/03_rag_v1_6.png)
_Figure 31: Terminal console showing the failed query: `Q: What is the full form of GLM?` returning `A: I don't know. The full form of GLM is not provided in the context.`—prompting an inspection into LangSmith to diagnose whether retrieval or generation failed._

- **Follow-up from Figure 30 to Figure 31**: Turning to the failed GLM query identified in Figure 30, the terminal output reveals the model answering "I don't know. The full form of GLM is not provided in the context.", prompting an inspection into whether retrieval or generation was at fault.

![RAG v1 Pipeline Trace Waterfall](images/03_rag_v1/03_rag_v1_4.png)
_Figure 32: End-to-end RunnableSequence trace capturing the document retriever and LLM prompt generation steps._

- **Follow-up from Figure 31 to Figure 32**: Opening the trace for this failed query in LangSmith reveals the complete RunnableSequence execution tree, tracking parallel context retrieval and LLM invocation.

![RAG v1 Context Debugging for Failed Query](images/03_rag_v1/03_rag_v1_8.png)
_Figure 33: Debugging the failure in `map:key:context`: inspecting the retrieved chunks reveals irrelevant pages were fetched, confirming a retrieval error._

- **Follow-up from Figure 32 to Figure 33**: Drilling into the `map:key:context` retriever span from Figure 32 uncovers the root cause: the retrieved chunks contained Linear Regression formulas instead of GLM pages. This definitively proves a Retriever Error rather than an LLM hallucination.

![Automated Runtime and Environment Metadata](images/03_rag_v1/03_rag_v1_9.png)
_Figure 34: Automated runtime environment tracking in LangSmith: capturing system metadata (OS platform, Python runtime version 3.14, LangChain core versions, and SDK release) alongside every run for reproducibility._

- **Follow-up from Figure 33 to Figure 34**: Concluding the diagnosis from Figure 33, opening the trace attributes drawer confirms the runtime environment (Python 3.14, Windows 11, LangChain Core 1.7.4), ensuring full reproducibility across development and production.

---

### RAG v2: Pinpointing Latency Bottlenecks with `@traceable` (`03_rag_v2.py`)

Custom Python helper functions (like loading PDFs, splitting text, or creating embeddings) are not native LangChain runnables and are invisible in default traces. In `03_rag_v2.py`, we decorate setup steps with `@traceable(name="load_pdf")`, `@traceable(name="split_documents")`, and `@traceable(name="build_vectorstore")`:

```python
# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import os
from dotenv import load_dotenv

from langsmith import traceable  # <-- key import

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

# --- LangSmith env (make sure these are set) ---
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=...
# LANGCHAIN_PROJECT=pdf_rag_demo

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # change to your file


# ---------- traced setup steps ----------
@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    all_docs = loader.load()  # list[Document]
    # Load Title pages (1-3 for Authors) + Chapter 3 (pages 68-84 for Linear Regression)
    docs = all_docs[:3] + all_docs[68:84]  # ~19 pages (stays well under 100 RPM limit)
    return docs


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1500, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")
    return splits


@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model="text-embedding-3-small")

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # FAISS.from_documents internally calls the embedding model:
    vs = FAISS.from_documents(splits, emb)
    return vs


# You can also trace a “setup” umbrella span if you want:
@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vs = build_vectorstore(splits)
    return vs


# ---------- pipeline ----------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# Build the index under traced setup
vectorstore = setup_pipeline(PDF_PATH)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parallel = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

chain = parallel | prompt | llm | StrOutputParser()

# ---------- run a query (also traced) ----------
print("PDF RAG ready. Ask a question (or type 'exit' / Ctrl+C to exit).")
while True:
    try:
        q = input("\nQ: ")
        if not q or q.strip().lower() in ["exit", "quit", "q"]:
            break
        config = {"run_name": "pdf_rag_query"}
        ans = chain.invoke(q.strip(), config=config)
        print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break
```

#### Complete Code Explanation & Architecture

The `03_rag_v2.py` script introduces the powerful `@traceable` decorator from `langsmith` to bring custom Python functions into the observability fold:

1. **The `@traceable` Decorator Import (`from langsmith import traceable`)**:
   - By default, LangChain only traces native runnables (`PromptTemplate`, `ChatModel`, `VectorStoreRetriever`). Custom helper functions (reading files from disk, invoking regex, building data structures) operate as invisible blind spots.
   - Decorating standard Python functions with `@traceable(name="...")` instructs LangSmith to automatically record their invocation, function arguments, execution time, return values, and any exceptions thrown.
2. **Modular Instrumentation of Ingestion Stages**:
   - `@traceable(name="load_pdf")`: Tracks document reading from disk via `PyPDFLoader`.
   - `@traceable(name="split_documents")`: Measures the CPU execution time required to chunk text documents.
   - `@traceable(name="build_vectorstore")`: Traces API network calls to `GoogleGenerativeAIEmbeddings` and local vector index population via `FAISS.from_documents()`.
3. **Umbrella Setup Function (`@traceable(name="setup_pipeline")`)**:
   - Groups `load_pdf`, `split_documents`, and `build_vectorstore` under a single parent span named `setup_pipeline`.
4. **Explicit Query Trace Configuration**:
   - During query execution, passing `config={"run_name": "pdf_rag_query"}` gives the LCEL runnable chain a clear human-readable name in LangSmith.

#### Observability & LangSmith Tracing Connection

- **Terminal Execution & Chunking**: Running `03_rag_v2.py` locally (**Figure 35**) loads 19 textbook pages, creates 32 chunks, indexes them with Gemini embeddings, and executes the Linear Regression query.
- **Unveiling Latency Asymmetry**: In the LangSmith project dashboard (**Figure 36**), the trace reveals that `setup_pipeline` took **69.18s**, while the actual generation query `pdf_rag_query` took only **3.75s**.
- **Pinpointing the True Bottleneck**: Inspecting the child runs inside `setup_pipeline` (**Figure 37**) reveals that `load_pdf` consumed **64.96s** (over 93% of the total pipeline duration). This diagnostic insight proves that the model and embedding APIs were not the bottleneck; the slow step was PDF disk I/O and text extraction, highlighting exactly where optimization was required.
- **Build Vectorstore Span Drilldown**: Drilling into `build_vectorstore` (**Figure 38**) details document chunk vectorization and FAISS indexing across embedding batches.
- **Query Execution Waterfall**: Tracing the user-facing `pdf_rag_query` (**Figure 39**) reveals that document retrieval completes in 0.83s and `gemini-2.5-flash` completes in 2.91s.
- **Context Inspection in Prompt Drawer**: Opening the prompt inspection drawer (**Figure 40**) confirms that relevant Chapter 3 Linear Regression textbook excerpts retrieved by FAISS were correctly injected into the LLM context.

![Terminal Output Running 03_rag_v2.py for Linear Regression](images/03_rag_v2/03_rag_v2_1.png)
_Figure 35: Terminal console executing 03_rag_v2.py: loading 19 pages, splitting into 32 chunks, indexing with Gemini embeddings, and querying "What is Linear Regression?"._

- **Step Progression & Context**: Running `03_rag_v2.py` locally tests setup instrumentation with `@traceable`. The terminal prints page loading (19 pages), text splitting (32 chunks), Gemini embedding generation, and returns a verified answer for "What is Linear Regression?".

![Setup vs Query Latency Breakdown](images/03_rag_v2/03_rag_v2_2.png)
_Figure 36: Pinpointing the bottleneck: setup_pipeline took 69.18s, while the actual question-answering query pdf_rag_query took only 3.75s._

- **Follow-up from Figure 35 to Figure 36**: Transitioning from the local terminal into LangSmith, the project dashboard exposes a severe latency asymmetry: `setup_pipeline` consumed 69.18s of total runtime, whereas the user-facing generation query `pdf_rag_query` completed in just 3.75s.

![Internal Setup Steps Trace Waterfall](images/03_rag_v2/03_rag_v2_3.png)
_Figure 37: Diving into the setup_pipeline trace tree: pinpointing the exact bottleneck where load_pdf consumed 64.96s of the total 69.18s setup time._

- **Follow-up from Figure 36 to Figure 37**: Expanding the `setup_pipeline` span from Figure 36 into its `@traceable` child functions pinpoints the bottleneck: `build_vectorstore` consumed 64.96s (93% of setup time), whereas PDF loading and chunk splitting took only ~3.3s combined.

![Build Vectorstore Node Drilldown with Gemini Embeddings](images/03_rag_v2/03_rag_v2_4.png)
_Figure 38: Granular trace drilldown of the build_vectorstore function execution under setup_pipeline (4.04s for 32 chunks), detailing document chunk vectorization and FAISS index construction._

- **Follow-up from Figure 37 to Figure 38**: Drilling into the `build_vectorstore` span identified in Figure 37 reveals the exact vectorization process: 32 chunks being embedded and indexed into FAISS, proving that remote embedding API calls represent the primary latency bottleneck.

![PDF RAG Query Execution Drilldown](images/03_rag_v2/03_rag_v2_5.png)
_Figure 39: Trace view for the user-facing query pdf_rag_query (3.75s), highlighting the sub-second retriever execution (0.83s) and subsequent gemini-2.5-flash synthesis (2.91s)._

- **Follow-up from Figure 38 to Figure 39**: In contrast to the heavy setup step in Figure 38, inspecting the downstream `pdf_rag_query` trace demonstrates that runtime similarity search was virtually instantaneous (0.83s) followed by 2.91s of LLM generation.

![Linear Regression Textbook Context Inspection in Prompt Drawer](images/03_rag_v2/03_rag_v2_6.png)
_Figure 40: Prompt input inspection panel in LangSmith verifying that relevant Chapter 3 Linear Regression textbook excerpts retrieved by FAISS were correctly formatted and injected into the LLM context._

- **Follow-up from Figure 39 to Figure 40**: Opening the prompt input inspection drawer for the query in Figure 39 confirms that relevant Chapter 3 textbook chunks retrieved by FAISS were correctly formatted into the prompt template and passed to Gemini.

---

### RAG v3: Unified Nested Trace Hierarchy (`03_rag_v3.py`)

In `03_rag_v3.py`, we wrap the entire end-to-end process in a root `@traceable(name="pdf_rag_full_run")` function. This groups setup steps and query execution under a single nested parent trace, decorated with custom tags and loader metadata:

```python
# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import os
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"
os.environ["LANGSMITH_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # <- change to your file


# ----------------- helpers (not traced individually) -----------------
@traceable(name="load_pdf", tags=["pdf", "loader"], metadata={"loader": "PyPDFLoader"})
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    all_docs = loader.load()  # list[Document]
    # Title pages (1-3 for Authors) + Chapter 4 (pages 142-158 for Logistic Regression)
    docs = (
        all_docs[:3] + all_docs[142:158]
    )  # ~19 pages (stays well under 100 RPM limit)
    return docs


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1500, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")
    return splits


@traceable(
    name="build_vectorstore",
    tags=["embedding", "vectorstore"],
    metadata={"embedding-model": "models/gemini-embedding-001", "vectorstore": "FAISS"},
)
def build_vectorstore(splits):
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model="text-embedding-3-small")

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.from_documents(splits, emb)


# ----------------- parent setup function (traced) -----------------
@traceable(name="setup_pipeline", tags=["setup"])
def setup_pipeline(pdf_path: str, chunk_size=1500, chunk_overlap=150):
    # ✅ These three steps are “clubbed” under this parent function
    docs = load_pdf(pdf_path)
    splits = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vs = build_vectorstore(splits)
    return vs


# ----------------- model, prompt, and run -----------------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# ----------------- one top-level (root) run -----------------
@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(pdf_path: str, question: str):
    # Parent setup run (child of root)
    vectorstore = setup_pipeline(pdf_path, chunk_size=1500, chunk_overlap=150)

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )

    chain = parallel | prompt | llm | StrOutputParser()

    # This LangChain run stays under the same root (since we're inside this traced function)
    lc_config = {"run_name": "pdf_rag_query"}
    return chain.invoke(question, config=lc_config)


# ----------------- CLI -----------------
if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
    try:
        q = input("\nQ: ").strip()
        if q:
            ans = setup_pipeline_and_query(PDF_PATH, q)
            print("\nA:", ans)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
```

#### Complete Code Explanation & Architecture

The `03_rag_v3.py` script eliminates "trace fragmentation" by creating a single unified root span that encapsulates the entire application lifecycle from data preparation to answer generation:

1. **Rich Spans with Tags & Metadata**:
   - Decorates `load_pdf` with `@traceable(name="load_pdf", tags=["pdf", "loader"], metadata={"loader": "PyPDFLoader"})`.
   - Decorates `build_vectorstore` with `@traceable(name="build_vectorstore", tags=["embedding", "vectorstore"], metadata={"embedding-model": "models/gemini-embedding-001", "vectorstore": "FAISS"})`.
2. **Encapsulated Ingestion Function (`setup_pipeline`)**:
   - Combines document loading, splitting, and vectorstore indexing under a traced function tagged with `"setup"`.
3. **Root Orchestration Wrapper (`@traceable(name="pdf_rag_full_run")`)**:
   - `def setup_pipeline_and_query(pdf_path: str, question: str)` serves as the top-level entry point.
   - Because Python's execution context maintains active trace context variables, invoking both `setup_pipeline(...)` and `chain.invoke(question)` inside this single outer function makes them direct siblings under `pdf_rag_full_run`.

#### Observability & LangSmith Tracing Connection

- **CLI Execution for Logistic Regression**: Running `03_rag_v3.py` locally (**Figure 41**) demonstrates the full pipeline orchestrating PDF loading, indexing, and answering _"What is Logistic Regression?"_.
- **Single Coordinated Root Run in Projects Table**: In the project traces table (**Figure 42**), the unified root run `pdf_rag_full_run` (88.72s) captures end-to-end latency in a single record.
- **Unified Parent-Child Hierarchy**: Instead of scattering separate entries in the dashboard, LangSmith consolidates the entire run under `pdf_rag_full_run` (**Figure 43**).
- **Nested Setup Pipeline Spans Waterfall Drilldown**: Expanding `setup_pipeline` (**Figure 44**) reveals nested child spans: `load_pdf` (1.30s), `split_documents` (1.70s), and `build_vectorstore` (78.81s) with exact millisecond timings.
- **Context Inspection for Chapter 4**: Inspecting the `gemini-2.5-flash` prompt input (**Figure 45**) confirms that Chapter 4 Logistic Regression text chunks were accurately retrieved and formatted into the prompt template.
- **Runtime Environment & Dependency Logging**: Opening the trace attributes drawer (**Figure 46**) records runtime telemetry, Python 3.14 environment details, and LangChain core versions.

![Terminal Execution of 03_rag_v3.py for Logistic Regression](images/03_rag_v3/03_rag_v3_1.png)
_Figure 41: Terminal execution of 03_rag_v3.py querying "What is Logistic Regression?", displaying full pipeline orchestration and synthesized response._

- **Step Progression & Context**: Executing `03_rag_v3.py` runs an end-to-end coordinated pipeline for "What is Logistic Regression?". The terminal shows the unified execution orchestrating document parsing, vector indexing, and final answer synthesis.

![Traces Table with Unified Root Run pdf_rag_full_run](images/03_rag_v3/03_rag_v3_2.png)
_Figure 42: Traces table in LangSmith displaying the unified parent root run pdf_rag_full_run (88.72s), grouping ingestion setup and question-answering under a single coordinated trace._

- **Follow-up from Figure 41 to Figure 42**: Switching to LangSmith, the project runs table logs the entire execution under a single top-level root run named `pdf_rag_full_run` lasting 88.72s, eliminating fragmented or orphaned spans.

![Unified Parent Trace Hierarchy in LangSmith](images/03_rag_v3/03_rag_v3_3.png)
_Figure 43: Unified parent trace grouping setup_pipeline and pdf_rag_query under a single root run with custom tags and loader metadata._

- **Follow-up from Figure 42 to Figure 43**: Opening `pdf_rag_full_run` from Figure 42 displays the unified parent-child hierarchy, cleanly grouping `setup_pipeline` and `pdf_rag_query` under one coordinated trace.

![Nested Setup Pipeline Spans Waterfall Drilldown](images/03_rag_v3/03_rag_v3_4.png)
_Figure 44: Waterfall drilldown of setup_pipeline (81.81s) revealing nested child spans: load_pdf (1.30s), split_documents (1.70s), and build_vectorstore (78.81s)._

- **Follow-up from Figure 43 to Figure 44**: Expanding the nested `setup_pipeline` span from Figure 43 reveals millisecond-level timings for all custom helper functions: `load_pdf` (1.30s), `split_documents` (1.70s), and `build_vectorstore` (78.81s).

![ChatGoogleGenerativeAI Prompt Input with Chapter 4 Context](images/03_rag_v3/03_rag_v3_5.png)
_Figure 45: Input inspection of gemini-2.5-flash inside pdf_rag_query verifying the formatted prompt template and Chapter 4 Logistic Regression textbook context retrieved by the vectorstore._

- **Follow-up from Figure 44 to Figure 45**: Drilling into the sister query span `pdf_rag_query`, the input drawer verifies that Chapter 4 Logistic Regression textbook context retrieved by the vectorstore was correctly injected into the prompt.

![Attributes and Runtime Environment Panel for RAG v3](images/03_rag_v3/03_rag_v3_6.png)
_Figure 46: Attributes and runtime panel for the root run, recording Python 3.14 execution environment, langchain_core 1.7.4 versioning, and latency metrics._

- **Follow-up from Figure 45 to Figure 46**: Concluding the trace analysis, opening the root attributes drawer documents runtime dependencies, library versions, and latency percentiles for the complete unified run.

---

### RAG v4: Vectorstore Disk Caching & Latency Optimization (`03_rag_v4.py`)

To eliminate the 70+ second overhead of re-parsing and embedding the PDF on every single run, `03_rag_v4.py` implements disk-backed FAISS caching with content fingerprinting.

- **It triggers the build path in exactly these cases:**
  - No cache exists yet means First-ever run
  - PDF content changes
  - PDF file metadata (for e.g. size) changes
  - Chunking params change -> chunk size or chunk overlap
  - Embedding model name change -> e.g., from "text-embedding-3-small" to "text-embedding-3-large" or "gemini-embedding-001" to "gemini-embedding-2"

```python
# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

# If using ChatOpenAI and OpenAIEmbeddings
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# If using ChatGoogleGenerativeAI and GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import os
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "RAG Chatbot"

PDF_PATH = "islr.pdf"  # change to your file
INDEX_ROOT = Path(".indices")
INDEX_ROOT.mkdir(exist_ok=True)


# ----------------- helpers (traced) -----------------
@traceable(name="load_pdf")
def load_pdf(path: str):
    all_docs = PyPDFLoader(path).load()  # list[Document]
    # Pages 1-3 (Authors) + Pages 68-84 (Chapter 3: Linear Regression)
    docs = all_docs[:3] + all_docs[68:84]  # ~19 pages (stays well under 100 RPM limit)
    return docs


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1500, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(splits)} chunks. Indexing with Gemini...")
    return splits


@traceable(name="build_vectorstore")
def build_vectorstore(splits, embed_model_name: str):
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model=embed_model_name)

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model=embed_model_name)
    return FAISS.from_documents(splits, emb)


# ----------------- cache key / fingerprint -----------------
def _file_fingerprint(path: str) -> dict:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "sha256": h.hexdigest(),
        "size": p.stat().st_size,
        "mtime": int(p.stat().st_mtime),
    }


def _index_key(
    pdf_path: str, chunk_size: int, chunk_overlap: int, embed_model_name: str
) -> str:
    meta = {
        "pdf_fingerprint": _file_fingerprint(pdf_path),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embed_model_name,
        "format": "v1",
    }
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()


# ----------------- explicitly traced load/build runs -----------------
@traceable(name="load_index", tags=["index"])
def load_index_run(index_dir: Path, embed_model_name: str):
    print("Loading cached vectorstore from disk...")
    # If using OpenAIEmbeddings
    # emb = OpenAIEmbeddings(model=embed_model_name)

    # If using ChatGoogleGenerativeAI
    emb = GoogleGenerativeAIEmbeddings(model=embed_model_name)
    return FAISS.load_local(str(index_dir), emb, allow_dangerous_deserialization=True)


@traceable(name="build_index", tags=["index"])
def build_index_run(
    pdf_path: str,
    index_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str,
):
    print("Building new vectorstore index...")
    docs = load_pdf(pdf_path)  # child
    splits = split_documents(
        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )  # child
    vs = build_vectorstore(splits, embed_model_name)  # child
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(index_dir))
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "pdf_path": os.path.abspath(pdf_path),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "embedding_model": embed_model_name,
            },
            indent=2,
        )
    )
    return vs


# ----------------- dispatcher (not traced) -----------------
def load_or_build_index(
    pdf_path: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
    embed_model_name: str = "models/gemini-embedding-001",
    force_rebuild: bool = False,
):
    key = _index_key(pdf_path, chunk_size, chunk_overlap, embed_model_name)
    index_dir = INDEX_ROOT / key
    cache_hit = index_dir.exists() and not force_rebuild
    if cache_hit:
        return load_index_run(index_dir, embed_model_name)
    else:
        return build_index_run(
            pdf_path, index_dir, chunk_size, chunk_overlap, embed_model_name
        )


# ----------------- model, prompt, and pipeline -----------------
# If using ChatOpenAI
# Initialize ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer ONLY from the provided context. If not found, say you don't know.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


@traceable(name="setup_pipeline", tags=["setup"])
def setup_pipeline(
    pdf_path: str,
    chunk_size=1500,
    chunk_overlap=150,
    embed_model_name="models/gemini-embedding-001",
    force_rebuild=False,
):
    return load_or_build_index(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model_name=embed_model_name,
        force_rebuild=force_rebuild,
    )


@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(
    pdf_path: str,
    question: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
    embed_model_name: str = "models/gemini-embedding-001",
    force_rebuild: bool = False,
):
    vectorstore = setup_pipeline(
        pdf_path, chunk_size, chunk_overlap, embed_model_name, force_rebuild
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )
    chain = parallel | prompt | llm | StrOutputParser()

    return chain.invoke(
        question,
        config={"run_name": "pdf_rag_query", "tags": ["qa"], "metadata": {"k": 4}},
    )


# ----------------- CLI -----------------
if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or type 'exit' / Ctrl+C to exit).")
    while True:
        try:
            q = input("\nQ: ").strip()
            if not q or q.lower() in ["exit", "quit", "q"]:
                break
            ans = setup_pipeline_and_query(PDF_PATH, q)
            print("\nA:", ans)
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
```

#### Complete Code Explanation & Architecture

The `03_rag_v4.py` script delivers a production-grade optimization by implementing persistent FAISS index caching on disk combined with deterministic multi-factor content fingerprinting:

1. **SHA-256 Content Fingerprinting (`_file_fingerprint`)**:
   - Streams the target PDF file in 1MB chunks to calculate an exact SHA-256 hash, while also recording file size and filesystem modification time (`mtime`).
2. **Multi-Factor Cache Key Generation (`_index_key`)**:
   - Hashes a serialized dictionary containing the PDF file fingerprint, `chunk_size`, `chunk_overlap`, and `embedding_model` name into a unique key string. Any change to the source document or chunking/embedding hyperparameters automatically produces a new key, invalidating stale cache indices safely.
3. **Dual Traced Execution Paths**:
   - `build_index_run`: Traced function triggered on a cache miss. It loads the PDF, splits chunks, creates embeddings, saves the FAISS index to `.indices/<key>/`, and writes a `meta.json` audit file.
   - `load_index_run`: Traced function triggered on a cache hit. It loads the pre-computed index directly from disk using `FAISS.load_local()`.
4. **Intelligent Dispatcher (`load_or_build_index`)**:
   - Checks if `index_dir = INDEX_ROOT / key` exists on disk. If found and `force_rebuild=False`, it immediately executes `load_index_run`; otherwise, it builds the index afresh.
5. **Production Query Execution**:
   - Executes the LCEL query chain with explicit run naming, tags (`"qa"`), and metadata (`{"k": 4}`).

#### Observability & LangSmith Tracing Connection

- **Cold Start Index Build**: When running without an existing index (**Figure 47**), `03_rag_v4.py` builds the FAISS index from scratch and serializes it to disk.
- **Uncached Run Traces Table**: In LangSmith (**Figure 48**), the initial uncached root run `pdf_rag_full_run` records a total runtime of **78.28s**.
- **Cold Run Waterfall Breakdown**: Expanding the cold run trace (**Figure 49**) shows that `setup_pipeline` (75.34s) is dominated by `build_index` (75.28s).
- **Setup Pipeline Parameter Inspection**: Inspecting input parameters (**Figure 50**) verifies chunk size (1500), chunk overlap (150), and embedding model hyperparameters.
- **Index Serialization Verification**: Inspecting `build_index` span telemetry (**Figure 51**) confirms the local disk cache path `.indices/<hash>/`.
- **Cold Run Generation Span**: The generation step (**Figure 52**) executes smoothly in 2.76s after index construction completes.
- **Ingestion vs Query Timeline Disparity**: Collapsing the cold run waterfall (**Figure 53**) visualizes the massive disparity between initial setup (75.34s) and actual query synthesis (2.76s).
- **Warm Start Cached Execution**: Running a subsequent query (**Figure 54**) displays `"Loading cached vectorstore from disk..."`, yielding instant startup.
- **Dramatic Latency Reduction (78.28s → 4.71s)**: Comparing runs side-by-side in LangSmith (**Figure 55**) proves that cached queries execute over 16x faster than cold builds.
- **Setup Pipeline Collapsing to 1.18s**: In the cached trace waterfall (**Figure 56**), `setup_pipeline` latency drops to **1.18s**, with `load_index` taking **1.11s**.
- **Complete Ingestion Bypass**: Inspecting cached child spans (**Figure 57**) confirms that PDF loading, text splitting, and remote embedding calls are 100% bypassed.
- **Cache Hit Attributes & Telemetry**: Inspecting `load_index` attributes (**Figure 58**) records cache hit tags and fingerprint validation.
- **Cached Query Verification**: Inspecting prompt inputs and outputs (**Figure 59**) verifies complete answer accuracy with sub-second retrieval.

![Cold Start Terminal Execution Building Persistent Index](images/03_rag_v4/03_rag_v4_1.png)
_Figure 47: Cold start terminal execution of 03_rag_v4.py: detecting missing index cache on disk, parsing PDF, splitting chunks, and saving persistent FAISS vectorstore to .indices/<hash>/._

- **Step Progression & Context**: Running `03_rag_v4.py` for the first time triggers a cold start because no pre-computed vectorstore exists. The terminal logs chunk creation and saves the newly generated FAISS index to disk under `.indices/<hash>/.`

![Traces Table Showing Initial Uncached Root Run](images/03_rag_v4/03_rag_v4_2.png)
_Figure 48: Traces table showing the initial uncached root run pdf_rag_full_run (78.28s), capturing the heavy one-time computational cost of index generation._

- **Follow-up from Figure 47 to Figure 48**: In the LangSmith traces table, this initial cold start run is recorded as an uncached `pdf_rag_full_run` requiring 78.28s to complete index construction and answer generation.

![Waterfall Drilldown of Uncached Cold Start Execution](images/03_rag_v4/03_rag_v4_3.png)
_Figure 49: Waterfall drilldown of the uncached run highlighting setup_pipeline (75.34s) dominated by the build_index span (75.28s) during initial vector database generation._

- **Follow-up from Figure 48 to Figure 49**: Opening the cold start trace from Figure 48 confirms that `setup_pipeline` consumed 75.34s, dominated entirely by the `build_index` function (75.28s) creating vector embeddings.

![Setup Pipeline Input Parameter Inspection](images/03_rag_v4/03_rag_v4_4.png)
_Figure 50: Input parameters inspection for setup_pipeline, displaying chunk size (1500), chunk overlap (150), embedding model name, and cache invalidation settings._

- **Follow-up from Figure 49 to Figure 50**: Inspecting the input parameters for `setup_pipeline` reveals the chunk size (1500), chunk overlap (150), and embedding model parameters used to generate the deterministic cache key.

![Build Index Span Inspection and On-Disk Persistence Path](images/03_rag_v4/03_rag_v4_5.png)
_Figure 51: Span inspection of build_index revealing the local disk persistence directory path (.indices/<hash>/) and embedding throughput._

- **Follow-up from Figure 50 to Figure 51**: Selecting the `build_index` span details the disk serialization step, confirming the local index storage path and recording file metadata.

![LLM Generation Span in Cold Start Run](images/03_rag_v4/03_rag_v4_6.png)
_Figure 52: Span inspection of ChatGoogleGenerativeAI within the cold start run (2.76s), showing prompt evaluation and generated answer._

- **Follow-up from Figure 51 to Figure 52**: Following index creation in Figure 51, inspecting the downstream `ChatGoogleGenerativeAI` span verifies that the query completed in 2.76s once the vectorstore was ready.

![High-Level Timeline Contrasting Ingestion vs Query Latency](images/03_rag_v4/03_rag_v4_7.png)
_Figure 53: Collapsed trace waterfall view contrasting initial ingestion overhead (setup_pipeline 75.34s) with lightweight query latency (pdf_rag_query 2.76s)._

- **Follow-up from Figure 52 to Figure 53**: Collapsing the cold start timeline illustrates the extreme disparity between one-time index construction (75.34s) and actual query synthesis (2.76s), highlighting the necessity of on-disk caching.

![Warm Start Terminal Execution Loading Cached Vectorstore](images/03_rag_v4/03_rag_v4_8.png)
_Figure 54: Warm start terminal execution for query "What is Linear Regression?": displaying instant startup with "Loading cached vectorstore from disk...", completely bypassing document parsing._

- **Follow-up from Figure 53 to Figure 54**: Demonstrating the solution to the disparity in Figure 53, executing a subsequent query ("What is Linear Regression?") outputs "Loading cached vectorstore from disk...", bypassing document indexing entirely.

![RAG v4 Latency Comparison Caching Proof](images/03_rag_v4/03_rag_v4_9.png)
_Figure 55: Optimization proof in LangSmith traces: initial uncached build took 78.28s, whereas cached query executions complete in just 4.71s (over a 16x latency improvement)._

- **Follow-up from Figure 54 to Figure 55**: In the LangSmith project dashboard, comparing the cold run (78.28s) against the cached run (4.71s) provides definitive proof of a 16x latency reduction.

![Cached Run Internal Waterfall Collapsing Setup Latency](images/03_rag_v4/03_rag_v4_10.png)
_Figure 56: Detailed trace waterfall of the cached execution: setup_pipeline dropped to 1.18s because load_index loaded the pre-computed vectorstore from disk in just 1.11s._

- **Follow-up from Figure 55 to Figure 56**: Expanding the cached run waterfall reveals that `setup_pipeline` collapsed from over 75s down to just 1.18s, with `load_index` restoring the vectorstore from disk in 1.11s.

![Cached Run Trace Drilldown Bypassing Ingestion](images/03_rag_v4/03_rag_v4_11.png)
_Figure 57: Trace drilldown of cached execution confirming complete bypass of load_pdf, split_documents, and remote embedding API calls._

- **Follow-up from Figure 56 to Figure 57**: Drilling into the cached execution tree confirms that expensive PDF parsing, text chunking, and embedding API calls were 100% bypassed.

![Load Index Run Attributes and Cache Hit Telemetry](images/03_rag_v4/03_rag_v4_12.png)
_Figure 58: Detailed run attributes for load_index, confirming cache hit tags, fingerprint verification, and local filesystem read performance._

- **Follow-up from Figure 57 to Figure 58**: Opening the `load_index` attributes panel highlights cache hit tags, fingerprint validation checks, and fast local filesystem read performance.

![Cached Query Prompt Input and Token Breakdown](images/03_rag_v4/03_rag_v4_13.png)
_Figure 59: Prompt input, output, and token cost breakdown for the cached query, proving full fidelity and retrieval accuracy._

- **Follow-up from Figure 58 to Figure 59**: Finally, inspecting the prompt input and token breakdown for the cached query proves that retrieval fidelity and answer accuracy remained completely intact despite the sub-second setup time.

---

## Tracing ReAct Agents (`04_agent.py`)

Agents operate in dynamic loops—deciding which tools to call, analyzing observations, and iterating until completion. `04_agent.py` sets up a ReAct Agent (`ReAct Agent` project) equipped with DuckDuckGo web search and OpenWeatherMap weather lookup tools.

```python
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
```

#### Complete Code Explanation & Architecture

The `04_agent.py` script implements an autonomous ReAct (Reasoning + Acting) Agent capable of multi-step problem solving with dynamic tool dispatch:

1. **Multi-Tool Integration**:
   - `DuckDuckGoSearchRun()`: Standard community tool for querying live web search results.
   - `@tool def get_weather_data(city: str)`: A custom decorated tool querying the OpenWeatherMap REST API to retrieve real-time meteorological JSON data for a specified city.
2. **LangSmith Prompt Hub Integration (`client.pull_prompt`)**:
   - Pulls the standardized `"hwchase17/react"` prompt directly from the LangChain Hub / LangSmith prompt registry via `client = Client(); prompt = client.pull_prompt("hwchase17/react", dangerously_pull_public_prompt=True)`. This demonstrates production prompt versioning and centralization.
3. **ReAct Agent Construction (`create_react_agent`)**:
   - Pairs Google Gemini (`gemini-2.5-flash`), the tool definitions list, and the pulled ReAct prompt to create an agent runnable adhering to the `Thought -> Action -> Action Input -> Observation` loop.
4. **Execution Harness (`AgentExecutor`)**:
   - Configured with `verbose=True` and `max_iterations=5` to prevent infinite execution loops and enforce safety guardrails.
5. **Multi-Hop Query Execution**:
   - Query: `"Identify the birthplace city of Mahatma Gandhi (search) and give its current temperature."`
   - The agent cannot answer in a single pass. It first reasons that it must search for Gandhi's birthplace, executes `duckduckgo_search`, discovers Porbandar, reasons that it now needs weather for Porbandar, invokes `get_weather_data("Porbandar")`, and synthesizes the final comprehensive answer.

#### Observability & LangSmith Tracing Connection

##### Query 1: Single-Tool Web Search (Avengers: Doomsday Release Date)

- **Terminal Execution for Query 1**: In the local console (**Figure 60**), asking _"What is the release date of Avengers: Doomsday?"_ triggers the ReAct agent, invoking DuckDuckGo search and returning December 18, 2026.
- **ReAct Agent Project Partitioning**: The LangSmith Projects dashboard (**Figure 61**) records runs under the dedicated `"ReAct Agent"` project workspace.
- **Traces Table Verification**: The traces table (**Figure 62**) displays the `AgentExecutor` root run (7.61s) with input and output.
- **Structured Action Parsing**: The waterfall drilldown (**Figure 63**) shows `ReActSingleInputOutputParser` transforming model text into `AgentAction(tool='duckduckgo_search')`.
- **Search Tool Span Execution**: Inspecting the `duckduckgo_search` span (**Figure 64**, 3.69s) reveals search query parameters and retrieved snippets.
- **Parsing AgentFinish**: The concluding parser invocation (**Figure 65**) converts the model's final thought into an `AgentFinish` object.
- **Trace Attributes Drawer**: The root trace attributes drawer (**Figure 66**) details execution metadata, dependencies, and environment platform info.

##### Query 2: Custom Function Tool API (Current Temperature of Delhi)

- **Terminal Execution for Query 2**: Running the Delhi weather query (**Figure 67**) demonstrates autonomous selection of the custom `get_weather_data` tool, returning 25.01°C.
- **Multi-Run Traces Table**: In LangSmith (**Figure 68**), successive agent executions are logged with latency and status tracking.
- **Delhi Weather Waterfall Trace**: The execution waterfall (**Figure 69**) details the two LLM reasoning iterations (1.49s and 1.39s) flanking the tool invocation (0.53s).
- **Weather Tool Action Parsing**: Inspecting the first parser run (**Figure 70**) confirms proper extraction of action `get_weather_data` and input `"Delhi"`.
- **Weather API Tool Span**: Inspecting the `get_weather_data` span (**Figure 71**) shows the raw JSON payload returned by OpenWeatherMap.
- **Synthesizing Weather Output**: The second parser run (**Figure 72**) formats the final response: `"The current temperature of Delhi is 25.01°C."`
- **Trace Attributes Panel**: The attributes panel (**Figure 73**) captures runtime metadata and latency percentiles.

##### Query 3: Multi-Hop Multi-Tool Reasoning (Gandhi Birthplace & Weather)

- **Terminal Output for Multi-Hop Query**: In terminal testing (**Figure 74**), asking for Mahatma Gandhi's birthplace and its current temperature triggers a sequential multi-hop execution across both tools.
- **Multi-Hop Trace in Table**: In the traces table (**Figure 75**), the complex multi-hop trace executes end-to-end in 11.81s.
- **Step 1 Action Parsing**: The parser (**Figure 76**) isolates the initial search action `duckduckgo_search` for `"birthplace of Mahatma Gandhi"`.
- **Step 1 Tool Waterfall**: The tool waterfall (**Figure 77**) tracks the web search latency and query parameters.
- **Step 1 Tool Output Span**: Inspecting the DuckDuckGo search span (**Figure 78**, 5.49s) reveals the retrieved biographical text identifying Porbandar.
- **Step 2 Action Parsing**: Grounded in the search observation, the parser (**Figure 79**) triggers the second hop: `get_weather_data("Porbandar")`.
- **Step 2 Tool Execution**: The weather tool span (**Figure 80**, 0.53s) returns Porbandar's live weather (30.99°C).
- **Step 3 Final Synthesis**: The final parser span (**Figure 81**) emits `AgentFinish` combining both hops seamlessly.
- **Multi-Tool ReAct Loop Trace Waterfall**: The complete multi-tool trace waterfall (**Figure 82**) illustrates the full iterative thought → action → observation progression.
- **Fully Expanded Execution Tree**: The hierarchical execution tree (**Figure 83**) reveals all nested cycles, tool parameters, prompt token counts, and latency breakdowns.

![Terminal Output for Query 1: Avengers Doomsday Release Date](images/04_agent/04_agent_1.png)
_Figure 60: Terminal output executing Query 1 ("What is the release date of Avengers: Doomsday?"), showing AgentExecutor invoking duckduckgo_search and producing the final answer._

- **Step Progression & Context**: Running `04_agent.py` begins with Query 1 ("What is the release date of Avengers: Doomsday?"). The terminal displays the ReAct agent entering its execution loop, calling `duckduckgo_search`, and returning December 18, 2026.

![LangSmith Projects Dashboard Showing ReAct Agent Project](images/04_agent/04_agent_2.png)
_Figure 61: LangSmith Projects dashboard displaying the "ReAct Agent" project recording agentic traces._

- **Follow-up from Figure 60 to Figure 61**: Transitioning from terminal execution into LangSmith, the Projects dashboard organizes agent runs under the dedicated `"ReAct Agent"` workspace, tracking autonomous reasoning iterations.

![Traces Table for Avengers Doomsday Query](images/04_agent/04_agent_3.png)
_Figure 62: Traces table in LangSmith showing the AgentExecutor root run (7.61s) for the Avengers release date query._

- **Follow-up from Figure 61 to Figure 62**: Opening the project workspace displays the `AgentExecutor` root trace for Query 1, capturing the overall 7.61s execution duration and success state.

![Output Parser Structuring DuckDuckGo Tool Action](images/04_agent/04_agent_5.png)
_Figure 63: Trace drilldown of ReActSingleInputOutputParser parsing the LLM reasoning output into a structured AgentAction for duckduckgo_search._

- **Follow-up from Figure 62 to Figure 63**: Drilling into the trace waterfall from Figure 62 highlights `ReActSingleInputOutputParser` parsing the model's text thought into a structured `AgentAction` targeting `duckduckgo_search`.

![DuckDuckGo Search Tool Execution Span for Query 1](images/04_agent/04_agent_6.png)
_Figure 64: duckduckgo_search tool execution span (3.69s) capturing search query input and returned text snippets confirming the December 18, 2026 theatrical release._

- **Follow-up from Figure 63 to Figure 64**: Following action parsing in Figure 63, inspecting the `duckduckgo_search` tool span (3.69s) shows the search query parameters and retrieved snippet confirming the December 18, 2026 release date.

![Final Parser Span Concluding Query 1 with AgentFinish](images/04_agent/04_agent_7.png)
_Figure 65: Final ReActSingleInputOutputParser invocation detecting the conclusion of the ReAct loop and producing an AgentFinish object with the final response._

- **Follow-up from Figure 64 to Figure 65**: Fed with the search observation from Figure 64, the final parser run detects that reasoning is complete and formats an `AgentFinish` object with the final response.

![AgentExecutor Root Trace Attributes and Environment Metadata](images/04_agent/04_agent_8.png)
_Figure 66: Attributes panel for Query 1 root trace, displaying revision ID, LangChain core 1.7.4 runtime, and platform telemetry._

- **Follow-up from Figure 65 to Figure 66**: Concluding Query 1, opening the root trace attributes drawer verifies execution metadata, dependency versions, and runtime platform parameters.

![Terminal Output for Query 2: Delhi Weather Query](images/04_agent/04_agent_9.png)
_Figure 67: Terminal execution for Query 2 ("What is the current temperature of Delhi?"), demonstrating autonomous selection and invocation of the custom get_weather_data tool._

- **Follow-up from Figure 66 to Figure 67**: Transitioning to Query 2 ("What is the current temperature of Delhi?"), the terminal shows the agent autonomously choosing the custom Python function tool `get_weather_data` rather than web search, outputting 25.01°C.

![Traces Table Logging Multiple ReAct Agent Runs](images/04_agent/04_agent_10.png)
_Figure 68: Traces table logging multiple agent execution runs under the ReAct Agent project, tracking query latencies and status._

- **Follow-up from Figure 67 to Figure 68**: In LangSmith, the traces table records this new execution alongside previous runs, allowing side-by-side comparison of agent decision latency (3.50s).

![Delhi Weather Trace Waterfall Overview](images/04_agent/04_agent_11.png)
_Figure 69: Waterfall overview of the Delhi weather query (AgentExecutor lasting 3.50s), detailing the initial LLM thought sequence (1.49s), weather tool call (0.53s), and final synthesis sequence (1.39s)._

- **Follow-up from Figure 68 to Figure 69**: Expanding the Delhi weather trace waterfall details the two LLM reasoning iterations (1.49s and 1.39s) surrounding the single `get_weather_data` tool call (0.53s).

![Output Parser Selecting Weather Tool for Delhi](images/04_agent/04_agent_12.png)
_Figure 70: ReActSingleInputOutputParser extracting action get_weather_data with action input "Delhi" from the initial model thought._

- **Follow-up from Figure 69 to Figure 70**: Drilling into the first sequence from Figure 69, the output parser successfully extracts the action `get_weather_data` with argument "Delhi".

![Custom get_weather_data Tool Execution Span](images/04_agent/04_agent_13.png)
_Figure 71: get_weather_data tool execution span (0.53s) returning raw JSON weather data payload with temperature 25.01°C from OpenWeatherMap._

- **Follow-up from Figure 70 to Figure 71**: Following parser extraction, inspecting the `get_weather_data` tool execution span reveals the raw JSON payload returned from OpenWeatherMap containing 25.01°C.

![Final Parser Span for Delhi Weather Query](images/04_agent/04_agent_14.png)
_Figure 72: Final ReActSingleInputOutputParser producing AgentFinish containing the formatted output: "The current temperature of Delhi is 25.01°C."_

- **Follow-up from Figure 71 to Figure 72**: Passing the weather JSON observation to the model, the final parser run converts the response into an `AgentFinish` structure delivering the synthesized temperature answer.

![Delhi Weather Trace Attributes and Metadata](images/04_agent/04_agent_15.png)
_Figure 73: Attributes and runtime drawer for the Delhi weather trace, recording execution timestamps, dependencies, and environment attributes._

- **Follow-up from Figure 72 to Figure 73**: Opening the attributes panel for this query logs the execution timestamp, session parameters, and runtime environment.

![Terminal Output for Multi-Hop Gandhi Query](images/04_agent/04_agent_16.png)
_Figure 74: Terminal execution of the multi-tool ReAct agent showing the iterative thought-action loop: executing DuckDuckGo search for Gandhi's birthplace, then querying OpenWeatherMap for Porbandar's temperature, and synthesizing the final answer._

- **Follow-up from Figure 73 to Figure 74**: Moving to Query 3, the agent is given a complex multi-hop prompt: finding Mahatma Gandhi's birthplace and determining its weather. The terminal shows the multi-step chain: searching for the birthplace, extracting Porbandar, calling the weather tool, and answering.

![Traces Table Showing Multi-Hop Agent Run](images/04_agent/04_agent_17.png)
_Figure 75: Traces table in LangSmith displaying the complex multi-hop agent run ("Identify the birthplace city of Mahatma Gandhi...") completing in 11.81s._

- **Follow-up from Figure 74 to Figure 75**: In LangSmith, the traces table displays this multi-hop run completing in 11.81s across multiple tool invocations.

![Step 1 Parser: Selecting Search for Gandhi Birthplace](images/04_agent/04_agent_19.png)
_Figure 76: Step 1 action parsing: ReActSingleInputOutputParser parsing model thought into AgentAction(tool='duckduckgo_search', tool_input='birthplace of Mahatma Gandhi')._

- **Follow-up from Figure 75 to Figure 76**: Drilling into the trace from Figure 75, Step 1 shows `ReActSingleInputOutputParser` deciding to search DuckDuckGo for "birthplace of Mahatma Gandhi".

![Step 1 Tool Execution Waterfall for DuckDuckGo Search](images/04_agent/04_agent_4.png)
_Figure 77: Tracing an individual tool execution (DuckDuckGo search) with input parameters and retrieved snippet confirming Porbandar._

- **Follow-up from Figure 76 to Figure 77**: Expanding the Step 1 execution waterfall tracks the search tool invocation and parameter passing.

![Step 1 DuckDuckGo Search Tool Output Span](images/04_agent/04_agent_20.png)
_Figure 78: duckduckgo_search execution span (5.49s) returning rich biographical search results identifying Porbandar as Mahatma Gandhi's birthplace._

- **Follow-up from Figure 77 to Figure 78**: Inspecting the search span output (5.49s) reveals biographical text explicitly identifying Porbandar as the birthplace.

![Step 2 Parser: Selecting Weather Tool for Porbandar](images/04_agent/04_agent_21.png)
_Figure 79: Step 2 action parsing: ReActSingleInputOutputParser utilizing previous search observation to invoke get_weather_data with input "Porbandar"._

- **Follow-up from Figure 78 to Figure 79**: Armed with the Porbandar observation from Figure 78, the parser in Step 2 dynamically selects the weather tool with action input "Porbandar".

![Step 2 Weather Tool Execution for Porbandar](images/04_agent/04_agent_22.png)
_Figure 80: get_weather_data execution span (0.53s) fetching live weather for Porbandar, India, returning temperature 30.99°C._

- **Follow-up from Figure 79 to Figure 80**: Inspecting the Step 2 weather tool span (0.53s) shows live weather data fetched for Porbandar, India, recording 30.99°C.

![Step 3 Final Parser: Multi-Hop AgentFinish Synthesis](images/04_agent/04_agent_23.png)
_Figure 81: Step 3 final synthesis: ReActSingleInputOutputParser generating AgentFinish combining both hops: "Mahatma Gandhi was born in Porbandar, India. The current temperature in Porbandar is 30.99°C."_

- **Follow-up from Figure 80 to Figure 81**: Following the second tool observation, the final parser run synthesizes both discoveries into an `AgentFinish` payload: "Mahatma Gandhi was born in Porbandar, India. The current temperature in Porbandar is 30.99°C."

![Multi-Tool ReAct Loop Trace Waterfall](images/04_agent/04_agent_18.png)
_Figure 82: Multi-tool ReAct agent execution trace illustrating iterative thought → action → observation cycles across search and weather tools._

- **Follow-up from Figure 81 to Figure 82**: Stepping back to the full trace waterfall illustrates the complete alternating cycle: Thought → Action → Observation → Thought → Action → Observation → Final Answer.

![Fully Expanded Agent Execution Tree](images/04_agent/04_agent_24.png)
_Figure 83: Fully expanded execution tree displaying all intermediate agent iterations, LLM tool calls, and final AgentFinish parser response._

- **Follow-up from Figure 82 to Figure 83**: Expanding all nested tree nodes provides a comprehensive overview of token consumption, step latencies, and tool invocations across the entire multi-hop session.

---

## Testing Query

To demonstrates testing queries as a key part of the LangSmith workflow. This feature is essential for verifying that your LLM application performs as expected across different inputs and system versions.

**Key takeaways for testing queries:**

- **Systematic Evaluation**: You can test your prompts, models, and retrieval logic using standardized datasets. This allows you to perform A/B testing on different prompt versions to see which yields better results.
- **Benchmarking**: Testing against "gold standard" datasets ensures that updates to your system don't introduce regressions. You can measure output quality using metrics like faithfulness, relevance, and conciseness.
- **LLM-as-a-Judge**: LangSmith supports using an LLM to evaluate the performance of another LLM-based system, providing an automated way to score outputs.
- **Prompt Playground**: The Playground feature allows you to quickly iterate on prompts, change models, or modify schemas to compare outputs side-by-side before pushing changes to production.

## LangGraph + LangSmith Integration (`05_langgraph.py`)

The integration between LangGraph and LangSmith is highly seamless because both are developed by the same team. This combination is particularly powerful for debugging and understanding the execution flow of complex, stateful agentic applications.

- Every graph execution can be logged in LangSmith as a **trace**.
- Each **node** (e.g., retriever, LLM, tool call, subgraph) becomes a **run** inside the trace.
- You can visualize the path taken.
  - **`START`** -> **`Retriever`** -> **`Reranker`** -> **`LLM Answer`** -> **`END`**
- If a workflow branches (condition/parallel/subgraph), LangSmith captures which path was executed.

**Key Concepts for Integration:**

- **Traces for Graph Execution**: Every time you execute your entire LangGraph workflow, the complete process is stored as a single trace in LangSmith.
- **Node-Level Runs**: Each individual node within your graph becomes a specific run inside that trace. This allows you to visualize exactly which path was taken, including conditional branching and parallel execution.
- **Granular Visibility**: You can inspect function-level details by using the @traceable decorator on your node functions. This allows you to track both the graph node execution and the specific Python functions running inside them.

By using this integration, you can easily monitor latency per node, track cost, and debug complex agent behaviors by seeing exactly how the state moves through the graph.

### Multi-Agent Essay Evaluation Pipeline (`05_langgraph.py`)

Below is the complete implementation of the stateful, multi-agent evaluation graph:

```python
# pip install -U langgraph langchain-openai pydantic python-dotenv langsmith

# If using ChatOpenAI
# from langchain_openai import ChatOpenAI

# If using ChatGoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
import operator
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langsmith import traceable
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "LangGraph Essay Checker"


# ---------- Setup ----------
# If using ChatOpenAI
# Initialize ChatOpenAI
# model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# If using ChatGoogleGenerativeAI
# Initialize ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


# ---------- Structured schema & model ----------
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: int = Field(description="Score out of 10", ge=0, le=10)


structured_model = model.with_structured_output(EvaluationSchema)

# ---------- Sample essay ----------
essay2 = """India and AI Time

Now world change very fast because new tech call Artificial Intel… something (AI). India also want become big in this AI thing. If work hard, India can go top. But if no careful, India go back.

India have many good. We have smart student, many engine-ear, and good IT peoples. Big company like TCS, Infosys, Wipro already use AI. Government also do program “AI for All”. It want AI in farm, doctor place, school and transport.

In farm, AI help farmer know when to put seed, when rain come, how stop bug. In health, AI help doctor see sick early. In school, AI help student learn good. Government office use AI to find bad people and work fast.

But problem come also. First is many villager no have phone or internet. So AI not help them. Second, many people lose job because AI and machine do work. Poor people get more bad.

One more big problem is privacy. AI need big big data. Who take care? India still make data rule. If no strong rule, AI do bad.

India must all people together – govern, school, company and normal people. We teach AI and make sure AI not bad. Also talk to other country and learn from them.

If India use AI good way, we become strong, help poor and make better life. But if only rich use AI, and poor no get, then big bad thing happen.

So, in short, AI time in India have many hope and many danger. We must go right road. AI must help all people, not only some. Then India grow big and world say "good job India".
"""


# ---------- LangGraph state ----------
class UPSCState(TypedDict, total=False):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[List[int], operator.add]  # merges parallel lists
    avg_score: float


# ---------- Traced node functions ----------
@traceable(
    name="evaluate_language_fn",
    tags=["dimension:language"],
    metadata={"dimension": "language"},
)
def evaluate_language(state: UPSCState):
    prompt = (
        "Evaluate the language quality of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"language_feedback": out.feedback, "individual_scores": [out.score]}


@traceable(
    name="evaluate_analysis_fn",
    tags=["dimension:analysis"],
    metadata={"dimension": "analysis"},
)
def evaluate_analysis(state: UPSCState):
    prompt = (
        "Evaluate the depth of analysis of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"analysis_feedback": out.feedback, "individual_scores": [out.score]}


@traceable(
    name="evaluate_thought_fn",
    tags=["dimension:clarity"],
    metadata={"dimension": "clarity_of_thought"},
)
def evaluate_thought(state: UPSCState):
    prompt = (
        "Evaluate the clarity of thought of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"clarity_feedback": out.feedback, "individual_scores": [out.score]}


@traceable(name="final_evaluation_fn", tags=["aggregate"])
def final_evaluation(state: UPSCState):
    prompt = (
        "Based on the following feedback, create a summarized overall feedback.\n\n"
        f"Language feedback: {state.get('language_feedback','')}\n"
        f"Depth of analysis feedback: {state.get('analysis_feedback','')}\n"
        f"Clarity of thought feedback: {state.get('clarity_feedback','')}\n"
    )
    overall = model.invoke(prompt).content
    scores = state.get("individual_scores", []) or []
    avg = (sum(scores) / len(scores)) if scores else 0.0
    return {"overall_feedback": overall, "avg_score": avg}


# ---------- Build graph ----------
graph = StateGraph(UPSCState)

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

# Fan-out → join
graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")
graph.add_edge("final_evaluation", END)

workflow = graph.compile()

# ---------- Direct invoke without wrapper ----------
if __name__ == "__main__":
    result = workflow.invoke(
        {"essay": essay2},
        config={
            "run_name": "evaluate_upsc_essay",  # becomes root run name
            "tags": ["essay", "langgraph", "evaluation"],
            "metadata": {
                "essay_length": len(essay2),
                "model": "gpt-4o-mini",
                "dimensions": ["language", "analysis", "clarity"],
            },
        },
    )

    print("\n=== Evaluation Results ===")
    print("Language feedback:\n", result.get("language_feedback", ""), "\n")
    print("Analysis feedback:\n", result.get("analysis_feedback", ""), "\n")
    print("Clarity feedback:\n", result.get("clarity_feedback", ""), "\n")
    print("Overall feedback:\n", result.get("overall_feedback", ""), "\n")
    print("Individual scores:", result.get("individual_scores", []))
    print("Average score:", result.get("avg_score", 0.0))
```

#### Complete Code Explanation & Architecture

The `05_langgraph.py` script showcases an advanced, parallel multi-agent evaluation graph engineered using LangGraph and observed end-to-end via LangSmith:

1. **Pydantic Structured Output Schema (`EvaluationSchema`)**:
   - `class EvaluationSchema(BaseModel)` defines `feedback: str` and `score: int (0 to 10)`.
   - `model.with_structured_output(EvaluationSchema)` forces Gemini to return strictly typed JSON conforming to this schema.
2. **State Management with Reducers (`UPSCState`)**:
   - `UPSCState(TypedDict, total=False)` tracks the essay, intermediate feedbacks, individual scores, and calculated average score.
   - Crucially, `individual_scores: Annotated[List[int], operator.add]` employs the `operator.add` reducer. When multiple evaluator nodes execute concurrently in parallel, their score lists are automatically merged rather than overwriting each other.
3. **Traced Parallel Evaluation Nodes**:
   - `evaluate_language`: Tagged `dimension:language`, evaluates linguistic quality and grammar.
   - `evaluate_analysis`: Tagged `dimension:analysis`, evaluates depth of analytical argumentation.
   - `evaluate_thought`: Tagged `dimension:clarity`, evaluates coherence and clarity of thought.
   - Each node is decorated with `@traceable` with custom tags and dimension metadata, creating nested function spans inside LangGraph's node runs.
4. **Fan-In Synthesis Node (`final_evaluation`)**:
   - Collects intermediate feedback strings from state (`language_feedback`, `analysis_feedback`, `clarity_feedback`), calls the base model to synthesize an overarching summary, and calculates the arithmetic mean `avg_score = sum(scores) / len(scores)`.
5. **Graph Topology & Parallel Execution**:
   - The graph branches from `START` simultaneously to `evaluate_language`, `evaluate_analysis`, and `evaluate_thought` (**Fan-Out**).
   - All three edges converge at `final_evaluation` (**Fan-In / Join**), which connects to `END`.
6. **Compiled Workflow Invocation**:
   - `workflow.invoke({"essay": essay2}, config={"run_name": "evaluate_upsc_essay", "tags": ["essay", "langgraph", "evaluation"], "metadata": {"essay_length": len(essay2), "model": "gpt-4o-mini", "dimensions": ["language", "analysis", "clarity"]}})`.

#### Observability & LangSmith Tracing Connection

- **Local Console Verification**: Running the script locally produces dimensional feedback, individual scores `[4, 3, 3]`, and `avg_score: 3.33` (**Figure 84**).
- **Projects Workspace Partitioning**: The LangSmith Projects dashboard (**Figure 85**) isolates traces under the `"LangGraph Essay Checker"` project workspace.
- **Traces Table Verification**: The traces table (**Figure 86**) displays the root run `evaluate_upsc_essay` (19.73s) with state inputs, synthesized evaluation outputs, and assigned metadata tags.
- **Parallel Trace Waterfall**: LangSmith tracks the parallel execution cleanly (**Figure 87**). Under the root run `evaluate_upsc_essay`, the three node runs execute side-by-side with identical start times.
- **Depth of Analysis Evaluator Node**: Inspecting `evaluate_analysis` (**Figure 88**, 7.54s) shows `PydanticToolsParser` extracting structured feedback and `score: 4` into `EvaluationSchema`.
- **Language Evaluator Node**: Inspecting `evaluate_language` (**Figure 89**, 5.82s) shows structured extraction yielding `score: 3` tagged under `dimension:language`.
- **Clarity of Thought Evaluator Node**: Inspecting `evaluate_thought` (**Figure 90**, 5.69s) shows structured extraction yielding `score: 3` tagged under `dimension:clarity`.
- **State Aggregation Function**: In `final_evaluation_fn` (**Figure 91**, tagged `aggregate`), the state reducer collects all intermediate scores `[4, 3, 3]` and dimensional feedback.
- **State Merging at Step 2**: At the `final_evaluation` node (**Figure 92**, labeled `graph:step:2`), LangSmith reveals how the graph seamlessly gathered all parallel evaluator outputs.
- **Full State Snapshot in Root Run**: Selecting the top-level trace (**Figure 93**) reveals the complete final state dictionary containing synthesized overall feedback, dimensional feedback, individual scores, and calculated `avg_score: 3.3333333333333335` in one unified view.

![LangGraph Local Terminal Output](images/05_langgraph/05_langgraph_1.png)
_Figure 84: Terminal execution of 05_langgraph.py: running the UPSC essay evaluation pipeline locally, displaying evaluation feedback across language, depth of analysis, and clarity of thought dimensions, individual scores `[4, 3, 3]`, and the computed average score `3.33`._

- **Step Progression & Context**: Running `05_langgraph.py` executes a parallel multi-agent evaluation graph on a UPSC essay. The terminal displays simultaneous feedback across language, depth of analysis, and clarity, printing individual scores [4, 3, 3] and average score 3.33.

![LangSmith Projects Dashboard Showing LangGraph Essay Checker](images/05_langgraph/05_langgraph_2.png)
_Figure 85: LangSmith Projects dashboard displaying the "LangGraph Essay Checker" project workspace tracking state graph executions._

- **Follow-up from Figure 84 to Figure 85**: In the LangSmith Projects dashboard, the dedicated "LangGraph Essay Checker" project workspace tracks graph executions and state updates.

![Traces Table for evaluate_upsc_essay Root Run](images/05_langgraph/05_langgraph_3.png)
_Figure 86: Traces table in LangSmith displaying the evaluate_upsc_essay root run (19.73s) with state input, final feedback output, and dimensional tags._

- **Follow-up from Figure 85 to Figure 86**: Opening the project displays the root run `evaluate_upsc_essay` (19.73s) with state inputs, final evaluation feedback, and assigned metadata tags.

![LangGraph Parallel Trace Hierarchy](images/05_langgraph/05_langgraph_4.png)
_Figure 87: LangGraph workflow execution trace (LangGraph Essay Checker from 05_langgraph.py): illustrating how graph nodes (evaluate_analysis, evaluate_language, evaluate_thought) map to individual runs within the parent evaluate_upsc_essay trace, executing in parallel with custom @traceable functions and metadata tags (essay, langgraph, evaluation)._

- **Follow-up from Figure 86 to Figure 87**: Expanding the root trace waterfall reveals LangGraph's fan-out execution: `evaluate_analysis` (7.54s), `evaluate_language` (5.82s), and `evaluate_thought` (5.69s) executing concurrently with identical start times.

![Analysis Evaluator Node Drilldown and Parsed Pydantic Output](images/05_langgraph/05_langgraph_5.png)
_Figure 88: Analysis evaluation node (evaluate_analysis lasting 7.54s): PydanticToolsParser parsing structured output into EvaluationSchema with dimension feedback and score: 4._

- **Follow-up from Figure 87 to Figure 88**: Drilling into the first parallel node (`evaluate_analysis`), the `PydanticToolsParser` span shows structured schema extraction yielding detailed analytical feedback and score 4.

![Language Evaluator Node Drilldown and Score Extraction](images/05_langgraph/05_langgraph_6.png)
_Figure 89: Language evaluation node (evaluate_language lasting 5.82s): PydanticToolsParser extracting structured feedback and score: 3 under the dimension:language tag._

- **Follow-up from Figure 88 to Figure 89**: Examining the concurrent `evaluate_language` node reveals structured parsing yielding linguistic feedback and score 3, tagged with `dimension:language`.

![Thought & Clarity Evaluator Node Drilldown](images/05_langgraph/05_langgraph_7.png)
_Figure 90: Thought & clarity evaluation node (evaluate_thought lasting 5.69s): PydanticToolsParser extracting structured feedback and score: 3 under the dimension:clarity tag._

- **Follow-up from Figure 89 to Figure 90**: Examining the third parallel node (`evaluate_thought`) shows structured extraction yielding clarity feedback and score 3, tagged with `dimension:clarity`.

![State Aggregation Function final_evaluation_fn](images/05_langgraph/05_langgraph_9.png)
_Figure 91: State aggregation function final_evaluation_fn (tagged aggregate): receiving merged state with individual_scores: [4, 3, 3] and dimensional feedback before synthesizing final evaluation._

- **Follow-up from Figure 90 to Figure 91**: Following the completion of all three parallel evaluators, the graph transitions to `final_evaluation_fn` (tagged `aggregate`), which receives the merged state with `individual_scores: [4, 3, 3]`.

![LangGraph State Fan-In and Aggregation](images/05_langgraph/05_langgraph_8.png)
_Figure 92: State fan-in and aggregation at the final_evaluation node (tagged graph:step:2): showing how LangGraph gathers intermediate outputs from all parallel evaluators (analysis_feedback, clarity_feedback, language_feedback) and merges individual_scores into [4, 3, 3] via the state reducer._

- **Follow-up from Figure 91 to Figure 92**: Looking at the step-level waterfall at Step 2 (`graph:step:2`), LangSmith illustrates how the state reducer joined parallel outputs into a unified dictionary.

![LangGraph End-to-End Consolidated Run Output](images/05_langgraph/05_langgraph_10.png)
_Figure 93: End-to-end completed trace view for root run evaluate_upsc_essay: displaying the full consolidated output state containing synthesized overall feedback, dimensional feedback, individual scores, and calculated avg_score: 3.3333333333333335._

- **Follow-up from Figure 92 to Figure 93**: Selecting the root run displays the final consolidated output state, containing synthesized qualitative feedback, individual scores, and calculated average score 3.33.

---

## Features of LangSmith

LangSmith is a powerful observability platform designed for LLM (Large Language Model) applications. It offers several key features to help developers debug, test, and monitor their GenAI projects:

- **Observability and Tracing**: It provides deep visibility into LLM workflows, tracing every step of the execution—from initial user input to the final generated output. It allows you to break down complex systems into individual components (called 'runs'), making it easy to identify bottlenecks like increased latency or high costs.
- **Monitoring and Alerting**: You can track performance metrics over time, such as token usage, error rates, and system latency. It also allows you to set up custom alerts based on specific metrics to ensure your application remains stable in production.
- **Evaluation**: LangSmith helps you systematically measure the quality of LLM outputs. You can run tests against gold-standard datasets, use LLM-as-a-judge, or apply custom Python evaluators to check for faithfulness, relevance, and completeness.
- **Prompt Experimentation**: It includes a playground and experimentation tools that allow you to A/B test different prompt versions. You can run these tests across datasets to compare performance and determine which prompt variation yields the best results.
- **Dataset Management**: You can build, manage, and version datasets tailored to your specific use cases, which is essential for consistent testing and fine-tuning.
- **Collaboration**: LangSmith facilitates team collaboration by allowing users to share specific trace links. This enables team members to visualize and study exact executions on their own machines, simplifying the debugging and review process.

## Other Features of LangSmith

### Monitoring and Alerting

- **What is does**:
  - **Monitoring** in LangSmith looks across many traces at once to track the overall health of your LLM Application/System.
  - It aggregate key metrices like **latency(p50,p95, p99)**, **TC (token count or token usage)**, **error rates**, and **success rates**.
  - You can set up alerts to notify you when these metrics drift outside acceptable ranges (e.g., a spike in latency, higher error rates, or unexpected cost growth).

- **Why it matters:**
  - In production, issues often appear first as patterns across mutiple runs rather than in a singple trace.
  - **Monitoring** helps you catch these issue early before they impact users at scale. Instead of waiting for customer complaints, you're proactively alerted when performance degrades or costs spike, enabling faster response and more reliable applications.

![Multi-Project Production Monitoring Overview](images/02_sequential_chain/02_sequential_chain_2.png)
_Figure 94: Multi-project monitoring table aggregating production health metrics across applications: comparing Trace Count, Total Cost, Error Rates, P50/P99 Latency percentiles, and Token Usage side-by-side._

- **Step Progression & Context**: In production monitoring, the multi-project health overview aggregates key metrics across all deployed applications, comparing trace count, total cost, error rates, and P50/P99 latency side-by-side.

![Project Monitoring Dashboard](images/06_monitoring_and_alert/06_monitoring_and_alert_1.png)
_Figure 95: High-level monitoring dashboard displaying trace counts, latency distributions (p50/p99), error rates, and token consumption across all production runs._

- **Follow-up from Figure 94 to Figure 95**: Drilling into a specific project from the multi-project view in Figure 94 opens this high-level project monitoring dashboard, charting trace volume over time, latency distribution percentiles, and error rate trends.

![Cost and Token Monitoring Metrics](images/06_monitoring_and_alert/06_monitoring_and_alert_2.png)
_Figure 96: Cost & Tokens monitoring dashboard: tracking Total Cost over time, median cost per trace (P50/P99), total output token volume, and output token usage distribution per trace._

- **Follow-up from Figure 95 to Figure 96**: Navigating to the Cost & Tokens tab from Figure 95 reveals cumulative spending over time, median cost per trace, and output token distribution across runs.

![Run Types Performance Breakdown](images/06_monitoring_and_alert/06_monitoring_and_alert_3.png)
_Figure 97: Run Types monitoring dashboard for LangGraph components: tracking invocation counts by node name (`evaluate_analysis`, `evaluate_language`, `evaluate_thought`, `final_evaluation`), median latency per node, and error rates._

- **Follow-up from Figure 96 to Figure 97**: Moving from cost tracking to architectural analysis, the Run Types dashboard isolates performance across graph components, showing invocation counts and median latency for each LangGraph node.

![Agent Tools Monitoring Dashboard](images/06_monitoring_and_alert/06_monitoring_and_alert_4.png)
_Figure 98: Granular Tools Monitoring dashboard for `ReAct Agent`: tracking call volume over time (Run Count by Tool), tool latency percentiles (Median Latency by Tool), and failure rates (Error Rate by Tool) across DuckDuckGo search and OpenWeatherMap tools._

- **Follow-up from Figure 97 to Figure 98**: Complementing node monitoring, the Tools Monitoring dashboard tracks agent tools specifically, graphing call volume, latency percentiles, and failure rates for DuckDuckGo and OpenWeatherMap.

![Alerts Overview Dashboard](images/06_monitoring_and_alert/06_monitoring_and_alert_5.png)
_Figure 99: Production alerts dashboard: establishing real-time notifications when latency spikes, error rates exceed thresholds, or feedback scores decline._

- **Follow-up from Figure 98 to Figure 99**: Moving from passive monitoring to automated safeguards, the Production Alerts dashboard displays configured alerting rules, tracking latency drift, error surges, and satisfaction dips.

![Create Alert Rule Configuration](images/06_monitoring_and_alert/06_monitoring_and_alert_6.png)
_Figure 100: Configuring automated alert thresholds for latency drift and error spikes with webhook and notification integrations._

- **Follow-up from Figure 99 to Figure 100**: Clicking "Create Alert" in Figure 99 opens this rule configuration modal, allowing engineers to define precise metric thresholds (e.g. P99 latency > 5s or error rate > 2%) and configure webhook notifications.

### Evaluation

- **What is does**:
  - **Evaluation** in LangSmith helps you systematically measure the quality of your LLM outputs.
  - You can can tests against **gold-standard datasets** or apply **custom evaluation metrics** such as faithfulness, relevance, or completeness.
  - LangSmith supports **multiple approaches** automated scoring with **LLM-as-a-judge**, **semantic similarity checks**, or even **custom Python evaluators**.
  - Evaluation can be run both **offline (batch tests before deployment)** and **online (continous checks on live traffic)**.

- **Why it matters:**
  - **LLM behaviour can be unpredicatable** - a small change in prompts, models, or retrieval logic may improve some cases but break others.
  - **Evaluation provides an objective, repeatable way to track performance over time**, ensuring that new versions are actually better and preventing regressions.

- **Example:**
  For a RAG Chatbot, you might evaluate:
  - **Faithfulness**: Are answers grounded in retrieved documents?
  - **Relevance**: Did the response actually address the user's question?
  - **Conciseness**: Is the answer to the point?
  - **Helpfulness**: Does the response satisfy the user's intent?
  - **Safety**: Does the response avoid harmful or biased content?

By running the same **dataset** across **GPT-4**, **Claude**, and **LlaMA**, you can directly compare which **model** (or pipeline setup) performs best in terms of these metrics. This ensures that you make **data-driven decisions** about which models and prompts to use in production, maximizing both quality and efficiency.

![Online Evaluators Configuration](images/07_evaluation/07_evaluation_1.png)
_Figure 101: Setting up online evaluators in LangSmith to automatically evaluate live traffic against criteria like correctness, toxicity, and hallucination._

- **Step Progression & Context**: Setting up systematic quality evaluation begins in the Online Evaluators workspace, where rules are configured to automatically score production traces in real time.

![Built-in Evaluator Catalog](images/07_evaluation/07_evaluation_2.png)
_Figure 102: LangSmith's built-in evaluator catalog, including Safety templates (Toxicity, Bias & Fairness), Quality metrics (Hallucination, Conciseness, Answer Relevance, Exact Match), and Conversational experience evaluators._

- **Follow-up from Figure 101 to Figure 102**: Selecting "Add Evaluator" in Figure 101 opens the LangSmith Evaluator Catalog, providing pre-built evaluation templates for safety checks, PII detection, hallucination scoring, and QA correctness.

![Agent Trajectory and Multimodal Evaluators](images/07_evaluation/07_evaluation_3.png)
_Figure 103: Advanced LangSmith evaluators for Agent Trajectories (Plan Adherence, Tool Selection, Trajectory Accuracy) and Multimodal systems (Image explicit/sensitive content inspection, Voice transcription accuracy, and User interruptions)._

- **Follow-up from Figure 102 to Figure 103**: For autonomous workflows, navigating to the Advanced Trajectory Evaluators tab allows teams to evaluate multi-step agent behavior, checking plan adherence and tool call correctness.

### Prompt Experimentation

- **What is does**:
  - **Prompt Experimentation** in LangSmith allows you to **systematically test and compare different prompt versions**.
  - You can run **A/B tests** across prompts on the same dataset, track their performance against evaluation metrics, and record the outcomes.
  - Results are stored over time, giving you a **clear history of which prompt variations** worked best and under what conditions.

- **Why it matters**:
  - **Prompts are a critical part of any LLM application**, and small changes can have a big impact on performance.
  - **Prompt experimentation** allows you to find the best prompts for your application and **track their performance over time**, ensuring that your application continues to perform well as your data and models evolve.
  - It provides a **structured way to iterate on prompts**, enabling **data-driven decisions** about prompt design and helping you optimize for metrics like accuracy, relevance, and cost-efficiency.

![Prompts Hub Dashboard](images/08_prompt_experimentation/08_prompt_experimentation_1.png)
_Figure 104: Centralized Prompts Hub in LangSmith: managing, versioning, and deploying system prompts with direct integration into the playground and webhook automations._

- **Step Progression & Context**: Iterating on prompts begins in the centralized Prompts Hub, where team prompt templates are cataloged, version-controlled, and audited across releases.

![LangSmith Prompt Playground](images/08_prompt_experimentation/08_prompt_experimentation_2.png)
_Figure 105: Testing prompt templates, comparing models, and modifying system variables in the LangSmith Prompt Playground._

- **Follow-up from Figure 104 to Figure 105**: Opening a prompt from the Hub in Figure 104 launches the Prompt Playground, where developers can edit system instructions, tweak variables, and test responses in real time.

![Playground Model Configuration Selector](images/08_prompt_experimentation/08_prompt_experimentation_3.png)
_Figure 106: Model configuration modal in LangSmith Playground: selecting provider models (OpenAI, Gemini), configuring API key secrets, and tuning parameters (max output tokens, reasoning effort)._

- **Follow-up from Figure 105 to Figure 106**: Within the Playground in Figure 105, clicking the model configuration selector opens this settings modal, allowing side-by-side comparison across model providers and tuning of temperature, token limits, and reasoning effort.

### Dataset Creation & Annotation

- **What is does**:
  - Provides tools to build datasets for evaluation and fine-tuning.
  - Supports manual annotation (e.g., labelling whether an answer is correct).
  - Stores datasets versioned for reuse across projects.

- **Why it matters**:
  - High-quality datasets are critical for evaluation and feedback loops.

- **Example:**
  - **Customer support**: Build a dataset of **common questions + expected answers**.
  - Use it to benchmarks your RAG agent every time you can changes retrieval logic.

![Datasets and Experiments Hub](images/09_dataset_creation_and_annotation/09_dataset_creation_and_annotation_1.png)
_Figure 107: Datasets & Experiments management dashboard: centralized workspace to organize test datasets, track evaluation experiments, and benchmark model revisions._

- **Step Progression & Context**: Creating rigorous benchmarks begins in the Datasets & Experiments hub, where evaluation datasets are organized, tagged, and tracked across model iterations.

![Dataset Experiment and Evaluation Code Guide](images/09_dataset_creation_and_annotation/09_dataset_creation_and_annotation_2.png)
_Figure 108: Programmatic evaluation setup guide in LangSmith: installing dependencies (`langsmith`, `openevals`) and configuring automated evaluation scripts with `create_llm_as_judge`._

- **Follow-up from Figure 107 to Figure 108**: Clicking on evaluation setup in Figure 107 provides programmatic code guides, demonstrating how to install `openevals` and execute automated `create_llm_as_judge` benchmarks via Python.

![Dataset Upload and Management](images/09_dataset_creation_and_annotation/09_dataset_creation_and_annotation_3.png)
_Figure 109: Managing evaluation datasets and configuring human annotation queues for review in LangSmith._

- **Follow-up from Figure 108 to Figure 109**: In the Dataset Management view, teams can inspect uploaded inputs and reference outputs, curate edge cases, and assign datasets to automated testing pipelines.

![Automations and Evaluators Context Menu](images/09_dataset_creation_and_annotation/09_dataset_creation_and_annotation_4.png)
_Figure 110: Production trigger configuration menu: setting up automated rules from root project traces to trigger online evaluators, custom alert webhooks, or annotation queues._

- **Follow-up from Figure 109 to Figure 110**: Navigating to project automations in Figure 109 opens this context menu, enabling automated rules to route production traces directly into datasets or review queues based on latency or feedback.

![Annotation Queues Review Workspace](images/09_dataset_creation_and_annotation/09_dataset_creation_and_annotation_5.png)
_Figure 111: Annotation Queues workspace: routing live production traces into human review queues for collaborative manual labeling, scoring, and edge-case curation._

- **Follow-up from Figure 110 to Figure 111**: Following the automation rule configured in Figure 110, traces routed for human inspection appear in the Annotation Queues workspace for collaborative review, labeling, and grading.

### User Feedback Integration

- **What is does**:
  - Let you capture **thumbs up/down, ratings**, or **structured feedback from users** in production.
  - Feedback is logged alongside traces -> tied to the **exact prompt, model, and state**.
  - Supports bulk analysis of what users like/dislike.

- **Why it matters**:
  - User feedback provides a **real-time signal** about what works and what doesn't in production.
  - It closes the feedback loop between development and deployment, allowing you to quickly iterate on your application based on real user interactions.

- **Example:**
  - **Customer support**: Add thumbs up/down buttons to chatbot responses.
  - **Productivity tools**: Let users rate the quality of AI-generated code suggestions.
  - **Content generation**: Allow users to provide feedback on the helpfulness of AI-generated content.

![Adding Feedback to Trace Run](images/10_user_feedback_integration/10_user_feedback_integration_1.png)
_Figure 112: Directly attaching human feedback, ratings, and qualitative comments to an individual trace execution (`evaluate_upsc_essay` from `05_langgraph.py`)._

- **Step Progression & Context**: In live applications, end-user sentiment is captured by attaching feedback directly to traces. In this individual run view, a human evaluator records qualitative comments and a numerical rating directly tied to the run ID.

![User Feedback Scores Dashboard](images/10_user_feedback_integration/10_user_feedback_integration_2.png)
_Figure 113: Tracking user feedback scores, satisfaction metrics, and user feedback logs linked directly to specific execution traces._

- **Follow-up from Figure 112 to Figure 113**: Aggregating individual ratings from Figure 112, the User Feedback dashboard displays trend charts of user satisfaction over time, tracking average ratings and sentiment distributions across production queries.

### Collaboration

- **What is does**:
  - Team members can view, share, and command on traces, datasets, and evaluations.
  - Provides a **web UI** where non-engineers (PMs, QA, annotators) can inspect and annotate runs.
  - Enables **shared experiment dashboards**.

- **Why it matters**:
  - LLM development is a **team sport**.
  - Teams need a **shared platform** to collaborate on experiments, share insights, and make decisions together.
  - LangSmith provides that platform, enabling teams to build better LLM applications together.

![Sharing Menu and Public Access Toggle](images/11_collaboration/11_collaboration_1.png)
_Figure 114: Accessing the trace sharing controls in LangSmith: clicking the action menu on the `evaluate_upsc_essay` run to select "Share publicly" or copy the direct trace URL for team collaboration._

- **Step Progression & Context**: Collaborative debugging begins on an individual trace view. Clicking the action menu on the run header exposes sharing controls, allowing developers to copy links or make the trace publicly accessible.

![Public Trace Sharing Modal](images/11_collaboration/11_collaboration_2.png)
_Figure 115: Creating public shareable trace links for collaborative debugging, code reviews, and stakeholder demonstration._

- **Follow-up from Figure 114 to Figure 115**: Selecting "Share publicly" in Figure 114 opens this public link sharing modal, generating a secure view-only link that external teammates, clients, or stakeholders can open in their browser without an account.
