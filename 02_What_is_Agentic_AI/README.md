# What is Agentic AI?

## What is Agentic AI?

- **Agentic AI** is a type of AI that can take up a task or goal from a user and then work toward completing it on its own, with minimal human guidance.
- It plans, takes action, adapts to changes, and seeks help only when necessary.

![What is Agentic AI?](images/what_is_agentic_ai.png)

## Example of Agentic AI

### Problem Statement

- Explores the evolution from Generative AI to Agentic AI through the practical scenario of an HR Recruiter hiring a Backend Engineer.
- How AI systems have advanced from simple chatbots to sophisticated autonomous agents.
  - Goal - To hire a backend engineer!
  - Creating a Job Development (JD)
  - Posting the JD to a job platform
  - Shortlisting
  - Interviewing
  - Rolling an offer letter
  - Onboarding

### Agentic AI Chatbot

- The final evolution, where the AI is proactive, context-aware, and autonomous. Once given a goal, the agent plans, executes, monitors progress, and adapts its strategy independently, only requiring human approval for critical milestones.

**Goal Understanding & Planning**

- The agent understands the hiring objective, breaks it into actionable tasks, creates an execution plan, and determines the optimal workflow independently.

![Chatbot 4: Agentic AI Chatbot](images/agentic_ai_chatbot_goal.png)

**Step 1: JD Drafting**

- The agent autonomously drafts a job description using company context, previous hiring data, and role requirements without requiring step-by-step instructions.

**Step 2: Job Posting**

- The agent selects suitable hiring platforms, publishes the job posting, and continuously monitors application performance across multiple recruitment channels.

**Step 3: Revising Strategy & JD**

- The agent analyzes hiring metrics and candidate pipeline health, then proactively adjusts job descriptions, targeting strategies, and platform selection.

**Step 4: Shortlisting Candidates**

- The agent evaluates resumes against hiring criteria, identifies top candidates, categorizes applicants, and recommends the strongest profiles for interviews.

**Step 5: Scheduling Interviews**

- The agent coordinates calendars, books interview slots, sends invitations, manages reschedules, and ensures all stakeholders remain informed automatically.

**Step 6: Interview Assistance**

- The agent supports interview preparation, tracks candidate evaluations, identifies selected candidates.

**Step 7: Offer Generation**

- The agent generates personalized offer letters for approval.

**Step 8: Onboarding & Follow-up**

- The agent triggers onboarding activities, tracks task completion, coordinates HR and IT processes, and ensures smooth candidate-to-employee transition.

![Chatbot 4: Agentic AI Chatbot](images/agentic_ai_chatbot.png)

## Key Characteristics

- Autonomous
- Goal Oriented
- Planning
- Reasoning
- Adaptability
- Context Awareness

![Key Characteristics](images/key_characteristics.png)

### Autonomous

- **Autonomy** refers to the AI system's ability to make decisions and take actions on its own to achieve a given goal, without needing step-by-step human instructions.

1. Our AI recruiter is autonomous
2. It's proactive
3. Autonomy is multiple facts
   - a. Execution
   - b. Decision making
   - c. Tool usage
4. Autonomy can be controlled
   - a. **Permission Scope**: Limit what tools or actions the agent can perform independently. (Can screen candidates, but needs approval before rejecting anyone.)
   - b. **Human-in-the-Loop (HITL)**: Insert checkpoints where human approval is required before continuing. (Can I post this JD)
   - c. **Override Controls**: Allow users to stop, pause, or change the agent's behaviour at any time. (pause screening command to halt resume screening)
   - d. **Guardrails/Policies**: Define hard rules or ethical boundaries the agent must follow. (Never schedule interviews on weekends)
5. Autonomy can be dangerous
   - a. The application autonomously sends out job offers with incorrect salaries or terms.
   - b. The application shortlists candidates by age or nationality, violating anti-descrimination laws.
   - c. The application spending extra on LinkedIn ads.

### Goal Oriented

- Being **goal oriented** means that the AI system operates with a persistent objectives in mind and continously directs its actions to achieve that objectives, rather than just responding to isolated prompts.
  1. Goals act as a compass for Autonomy
  2. Goals can come with constraints
  3. Goals are stored in core memory

  ```json
  {
    "main_goal": "Hire a backend engineer",
    "constraints": {
      "experience": "2-4 years",
      "remote": true,
      "stack": ["Python", "Django", "Cloud"]
    },
    "status": "active",
    "created_at": "2025-06-25",
    "progress": {
      "JD_created": true,
      "posted_on": ["LinkedIn", "AngelList"],
      "applications_received": 8,
      "interviews_scheduled": 2
    }
  }
  ```

  4. Goals can be altered

### Planning

- **Planning** is the agent's ability to break down a high-level goal into a structured sequence of actions or subgoals and decide the best path to achieve the desired outcome.

**Step 1**: Generating multiple candidate plans

- **Plan A**: Post JD on LinkedIn, GitHub Jobs, AngelList
- **Plan B**: Use internal referrals and hiring agencies

**Step 2**: Evaluate each plan

- **Efficiency** (Which is faster?)
- **Tool Availabilty** (Which tools are available?)
- **Cost** (Does it require premium tools?)
- **Risk** (Will is fail if we get no applicants?)
- **Alignment** with constraints (remote-only? budget?)

**Step 3**: Select the best plan with the help of:

- **Human-in-the-loop** input (e.g., "Which of these options do you prefer?")
- A pre-programmed **policy** (e.g., "Favour low-cost channels first")

### Reasoning

- **Reasoning** is the cognitive process through which an Agentic AI system interprets information, draws conclusions, and makes decions - both while planning ahead and while executing actions in real time.

**Reasoning During Planning**:

1. **Goal decomposition**: Break down abstract goals into concrete steps.
2. **Tool selection**: Decide which tools will be needed for which steps.
3. **Resource estimation**: Estimate time, dependencies, risks.

**Reasoning During Execution**:

1. **Decision-making**: Choosing between options (3 candidates match -> schedule 2 best, reject 1)
2. **Human-in-the-Loop (HITL) handling**: Knowing when to pause and ask for help (Unsure about salary range)
3. **Error handling**: Interpreting tool/API failures and recovering

### Adaptability

- **Adaptability** is the agent's ability to modify its plans, strategies, or actions in reponse to unexpected condtions - all while staying aligned with the goal.

1. Failures (Calender API)
2. External feedback (Less no. of applications)
3. Changing goals (Hiring a freelancer)

### Context Awareness

- Context Awareness is the agent's ability to understand, retain, and utilize relevant information from the ongoing task, past interactions, user preferences, and environmental cues to make better decisions throughout a multi-step process.

1. Types of context
   - a. The original goal
   - b. Progress till now + Interactive history (Job description was finalized and potential to LinkedIN & GitHub Jobs)
   - c. Environment state (Number of applications so far = 8 or LinkedIn promption ends in 2 days)
   - d. Tool responses (Resume parser -> "Candidate B has 3 years Django + AWS experience or Calender API + "No conflicts at 2 PM Wednesday)
   - e. User specific preferences (Prefers remote-first candidates or Likes receiving interview questions in a Google Doc)
   - f. Policy or Gaurdrails (Do not send offer withput explicit user approval or Never use platforms that require paid ads unless approval)
2. Context awareness is implemented through memory
3. Short Term Memory
4. Long Term Memory

## Components of Agentic AI

- Brain
- Orchestrator
- Tools
- Memory
- Supervisor

![Components of Agentic AI](images/components_of_agentic_ai.png)

### Brain

<div style="display: flex; align-items: flex-start; gap: 24px;">

<div style="width: 25%;">

<img src="images/brain.png" alt="Brain" width="100%">

</div>

<div style="width: 75%;">

| Term                | Description                                                        |
| ------------------- | ------------------------------------------------------------------ |
| Goal Interpretation | Understands user instructions and translates them into objectives. |
| Planning            | Breaks down high-level goals into subgoals and ordered steps.      |
| Reasoning           | Makes decisions, resolves ambiguity, and evaluates trade-offs.     |
| Tool Selection      | Chooses which tool(s) to use at a given step.                      |
| Communication       | Generates natural language outputs for humans or other agents.     |

</div>

</div>

### Orchestrator

<div style="display: flex; align-items: flex-start; gap: 24px;">

<div style="width: 25%;">

<img src="images/orchestrator.png" alt="Brain" width="100%">

</div>

<div style="width: 75%;">

| Term                | Description                                                                 |
| ------------------- | --------------------------------------------------------------------------- |
| Task Sequencing     | Determines the order of actions (step 1 → step 2 → ...).                    |
| Conditional Routing | Directs flow based on context (e.g., if failure, retry or escalate).        |
| Retry Logic         | Handles failed tool calls or reasoning attempts with backoff.               |
| Looping & Iteration | Repeats steps (e.g., keep checking job applications until 10 are received). |
| Delegation          | Decides whether to hand off work to tools, LLM, or human.                   |

</div>
</div>

### Tools

<div style="display: flex; align-items: flex-start; gap: 24px;">

<div style="width: 25%;">

<img src="images/tools.png" alt="Brain" width="100%">

</div>

<div style="width: 75%;">

| Term                  | Description                                                                                    |
| --------------------- | ---------------------------------------------------------------------------------------------- |
| External Actions      | Perform API calls (e.g., post a job, send an email, trigger onboarding).                       |
| Knowledge Base Access | Retrieve factual or domain-specific information using RAG or search tools to ground responses. |

</div>
</div>

### Memory

<div style="display: flex; align-items: flex-start; gap: 24px;">

<div style="width: 25%;">

<img src="images/memory.png" alt="Brain" width="100%">

</div>

<div style="width: 75%;">

| Term              | Description                                                                                         |
| ----------------- | --------------------------------------------------------------------------------------------------- |
| Short-Term Memory | Maintains the active session’s context — recent user messages, tool calls, and immediate decisions. |
| Long-Term Memory  | Persists high-level goals, past interactions, user preferences, and decisions across sessions.      |
| State Tracking    | Monitors progress: what’s completed, what’s pending (e.g., “JD posted”, “Offer sent”).              |

</div>
</div>

### Supervisor

<div style="display: flex; align-items: flex-start; gap: 24px;">

<div style="width: 25%;">

<img src="images/supervisor.png" alt="Brain" width="100%">

</div>

<div style="width: 75%;">

| Term                     | Description                                                                |
| ------------------------ | -------------------------------------------------------------------------- |
| Approval Requests (HITL) | Agent checks with a human before high-risk actions (e.g., sending offers). |
| Guardrails Enforcement   | Blocks unsafe or non-compliant behavior.                                   |
| Edge Case Escalation     | Alerts humans when uncertainty or conflict arises.                         |

</div>
</div>
