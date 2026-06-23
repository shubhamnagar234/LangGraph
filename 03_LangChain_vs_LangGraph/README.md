# LangChain vs LangGraph

## Overview (Goal)

1. Why LangGraph exists?
2. What is LangGraph?
3. LangChain vs LangGraph (When to use what)

## What is LangChain?

- **LangChain** is an open-source library designed to simplify the process of building LLM based applications.
- It provides modular building blocks that let you create sophisticated LLM-based workflows with ease.

LangChain consists of multiple components

1. **Model** components gives use a unified interface to interact with various LLM providers.
2. **Prompts** component helps you engineer prompts.
3. **Retrievers** component helps you to fetch relevant documents from a vector store.

Bu the biggest offering of LangChain is **Chains**.

What can you do with LangChain

1. Simple conversational workflows like Chatbots, Text Summarizers
2. Multistep workflows
3. RAG applications
4. Basic level agents

## Automated Hiring Workflow

- A complex Automated Hiring Workflow as a prime example of a non-linear, agentic process that requires more than simple, linear chains.

![Automated Hiring Workflow](images/automated_hiring_workflow.png)

### Key Stages of the Automated Hiring Workflow:

- **Hiring Request & JD Creation**: The system initiates the process by generating a Job Description (JD), which is then sent to a human supervisor for approval.
- **Job Posting**: Upon approval, the system uses API tools (e.g., LinkedIn, Naukri) to post the job automatically.
- **Monitoring & Application Tracking**: The system enters an event-driven wait state for seven days to gather applications, then checks the application count via API .
- **Interview Coordination**: The system manages the interview process, including providing question banks, scheduling, and tracking candidate progress.
- **Selection & Offer Management**: Based on performance, the system routes candidates to either a rejection email or an offer letter generation. It also handles salary negotiation and tracks acceptance (24:46 - 25:35).
- **Onboarding**: Once an offer is accepted, the system integrates with an HR Management System to automate welcome emails, KT sessions, and resource provisioning.

## Challenges

### Challenge #1 - Control Flow Complexity

- Unlike standard LangChain chains, this workflow requires loops (for re-approving JDs) and conditional branching (for hiring decisions) which are difficult to manage without the graph-based structure of LangGraph
  - Conditional Branches
  - Loops
  - Jumps

![Challenge #1 - Control Flow Complexity](images/control_flow_complexity.png)

### Challenge #2 - Handling State

- Every step of this multi-day process needs to share and update the current status of candidates, which LangGraph handles through a persistent, shared state object.
- Unlike LangChain's stateless nature, LangGraph is stateful, allowing every node in the graph to access and modify a shared state object.

```json
state = {
    "goal": "Hire a backend software engineer",
    "jd": "",  # Job description text
    "jd_approved": False,
    "jd_posted": False,
    "min_applicants": 5,
    "num_applications": 0,
    "shortlisted_candidates": {
        # "candidate_id": {"name": ..., "score": ..., "status": ...}
    },
    "interview_questions": [],
    "offer_status": {
        "sent": False,
        "accepted": False,
        "renegotiated": False
    },
    "onboarding_status": {
        "completed": False,
        "start_date": None,
        "employee_id": None
    }
}
```

![Challenge #2 - Handling State](images/handling_state.png)

### Challenge #3 - Event Driven Execution

- The workflow must pause for human reviews or waiting periods (e.g., waiting 7 days for applications) and resume precisely where it left off, a core feature provided by LangGraph's checkpointing system

![Challenge #3 - Event Driven Execution](images/event_driven_execution.png)

### Challenge #4 - Fault Tolerance

- Given that this is a long-running process, LangGraph allows the system to recover from crashes or errors by saving the progress at every node.
- Includes built-in mechanisms for retries and recovering from system crashes by saving the state (checkpoints) after every step.

![Challenge #4 - Fault Tolerance](images/fault_tolerance.png)

### Challenge #5 - Human in the loop

- A native feature that allows the workflow to pause indefinitely until a human provides approval, which is crucial for real-world automated processes.

![Challenge #5 - Human in the loop](images/human_in_the_loop.png)

### Challenge #6 - Nested Workflows

- Allows developers to create modular, reusable graphs within a larger graph, facilitating complex multi-agent systems.

![Challenge #6 - Nested Workflows](images/nested_workflows.png)

- **Subgraphs**: A subgraph is a graph that is used as a node in another graph - this is the concept of ecapsulation applied to LangGraph. Subgraphs allow you to build comlex systems with multiple components that are themselves graphs.

![Subgraphs](images/subgraphs.png)

### Challenge #7 - Observability

- Observability refers to how easily you can monitor, debug, and understand what your workflow is doing at runtime.
- With tight integration into LangSmith, it provides full visibility into every step of the execution, making debugging and auditing much easier compared to manual "glue code".
  ![Challenge #7 - Observability](images/observability.png)

## Conclusion

### The Problem with LangChain

- While LangChain is excellent for building components and linear chains, it lacks built-in support for complex, non-linear logic like loops, conditional branching, and long-running state management.

### 1. What is LangGraph?

- **LangGraph** is an orchetration framework that enables you t0 build **stateful, multi-step**, and **event-driven** workflows using large language models (LLMs). It's ideal for designing both **single-agent** and **multi-agent** agentic AI applications.
- Think of LangGraph as a **flowchart engine for LLMs** - you define the steps (nodes), how they're connected (edges), and the logic that governs the transitions, LangGraph takes care of **state management, conditional branching, looping, pausing/resuming, and fault recovery** - features essential for building robust, production-grade AI systems.
- It is a powerful library built on top of LangChain that treats AI workflows as a graph (nodes and edges), making it ideal for managing intricate stateful applications.

### 2. When to Use What?

- Use **LangChain** when you're building **simple, linear workflows** - like a prompt chain, summarizer, or a basic retrieval system.
- Use **LangGraph** when your use case involves **complex, non-linear workflows** that need:
  - Conditional paths
  - Loops
  - Human-in-the-loop steps
  - Multi-agent coordination
  - Asynchronous or event-driven execution

### 3. Should We Still Use LangChain?

**Yes**, **LangGraph** is built on top of **LangChain** - it doesn't replace it.
You'll still use LangChain components like: - `ChatOpenAI` (LLMs) - `PromptTemplate` - `Retrievers` - `DocumentLoaders` - `Tools`, etc.

> LangGraph handles **workflow orchestration**, while LangChain provides the **building blocks** for each step in tha workflow.
