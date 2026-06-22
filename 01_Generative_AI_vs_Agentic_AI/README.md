# Generative AI vs Agentic AI

## What is Generative AI?

- **Generative AI** refers to a class of artificial intelligence models that can create new content — such as text, images, audio, code, or video — that resembles human-created data.
- **Examples**:
  - LLMs based apps like ChatGPT
  - Diffusion models for images
  - Code generating LLMs like Code Llama
  - Text-to-Speech (TTS) models like ElevenLabs
  - Video generation models like Sora

## Generative AI vs Traditional AI

- **Traditional AI** is about finding patterns in data and giving predictions.

- **Generative AI** is about learning the distribution of data so that it can generate a new sample from it. The best part of Generative AI is that it can mimic humans.

## Applications Areas of Generative AI

- Creative and Business Writing
- Software Development
- Customer Support
- Education
- Designing

> Generative AI is constantly evolving and improving.

## Problem Statement

- Explores the evolution from Generative AI to Agentic AI through the practical scenario of an HR Recruiter hiring a Backend Engineer.
- How AI systems have advanced from simple chatbots to sophisticated autonomous agents.
  - Goal - To hire a backend engineer!
  - Creating a Job Development (JD)
  - Posting the JD to a job platform
  - Shortlisting
  - Interviewing
  - Rolling an offer letter
  - Onboarding

## The Evolution of AI Systems

- The Evolution of AI Systems are as follows:

### Chatbot 1: LLM Based Chatbot

- An LLM-Based Chatbot uses a Large Language Model to understand user queries, generate human-like responses, answer questions, assist with tasks, and provide conversational interactions without external knowledge retrieval.

**Step 1. JD Drafting**

- The chatbot helps recruiters create detailed job descriptions by collecting role requirements, experience level, responsibilities, and skills. It generates a professional JD that can be reviewed and customized before publishing.

**Step 2. Job Posting**

- After generating the job description, the chatbot recommends suitable hiring platforms such as LinkedIn, Naukri, and company career portals. This helps recruiters reach relevant candidates efficiently.

**Step 3. Shortlisting**

- The chatbot analyzes incoming resumes and compares them against job requirements. It identifies candidates with matching skills, experience, and qualifications, reducing manual screening effort and improving hiring speed.

**Step 4. Scheduling**

- The chatbot assists in coordinating interviews by drafting professional emails, suggesting interview slots, and managing communication between recruiters and candidates, making the scheduling process faster and more organized.

**Step 5. Interviewing**

- The chatbot generates role-specific interview questions based on required skills and experience. It helps recruiters conduct structured interviews and evaluate candidates consistently across technical and behavioral areas.

**Step 6. Drafting Offer**

- Once a candidate is selected, the chatbot generates a professional offer letter containing position details, compensation information, joining date, and company policies, ensuring a smooth and efficient hiring process.

![Chatbot 1: LLM Based Chatbot](images/llm_based_chatbot.png)

### Problems

- Reactive ❌
- No Memory ❌
- Generic Advice ❌
- Can't take actions ❌

### Chatbot 2: RAG Based Chatbot

- By integrating company knowledge bases (Retrieval Augmented Generation), the chatbot provides "tailor-made" advice specific to company policies and history, rather than generic information (like JD Templates, Hiring Strategies and Onboarding Checklist).

![Chatbot 2: RAG Based Chatbot](images/rag_based_chatbot_documents.png)

**Step 1. JD Drafting**

- The RAG-based chatbot retrieves relevant job description templates, historical hiring data, and successful JD examples from the company knowledge base to generate accurate and role-specific job descriptions.

**Step 2. Job Posting**

- Using past recruitment outcomes and internal hiring strategies, the chatbot recommends the most effective job platforms, helping recruiters target the right audience and maximize application quality.

**Step 3. Shortlisting**

- The chatbot leverages stored screening criteria, skill requirements, and previous hiring patterns to evaluate resumes, rank candidates, and identify the most suitable applicants efficiently.

**Step 4. Scheduling**

- By accessing interview scheduling templates and communication guidelines from the knowledge base, the chatbot drafts professional emails and streamlines coordination between recruiters and candidates.

**Step 5. Interviewing**

- The chatbot retrieves role-specific interview question banks, evaluation rubrics, and past interview frameworks, enabling recruiters to conduct structured and consistent candidate assessments.

**Step 6. Drafting Offer**

- Using company-approved offer letter templates, compensation guidelines, and onboarding documents, the chatbot generates professional offer letters and prepares candidates for a smooth onboarding experience.

![Chatbot 2: RAG Based Chatbot](images/rag_based_chatbot.png)

### Problems

- Reactive ❌
- No Memory ❌
- Generic Advice ✅
- Can't take actions ❌

### Chatbot 3: Tool Augmented Chatbot

- These chatbots gain the ability to interact with external services (APIs, email, calendars, job portals), moving from just generating text to performing concrete actions like posting jobs or scheduling interviews.

![Chatbot 3: Tool Augmented Chatbot](images/tool_augmented_chatbot_tools.png)

**Step 1: JD Drafting**

- The chatbot gathers hiring requirements and uses company knowledge, templates, and documents to draft a professional job description tailored to the requested role.

**Step 2: Job Posting**

- The chatbot recommends the best hiring platforms using historical hiring data and automatically posts the approved job description through integrated platform APIs.

**Step 3: Revising JD**

- The chatbot monitors application volume and quality. If results are below expectations, it suggests modifications and updates the job description accordingly.

**Step 4: Shortlisting**

- The chatbot uses resume parsing tools and predefined criteria to evaluate applicants, rank candidates, and generate a shortlist for further consideration.

**Step 5: Scheduling**

- The chatbot checks calendar availability, coordinates interview slots, drafts invitation emails, and automatically schedules meetings with selected candidates.

**Step 6: Interviewing**

- The chatbot assists interviewers by providing role-specific interview questions, evaluation criteria, and historical interview insights to improve hiring decisions.

**Step 7: Drafting Offer Letter**

- The chatbot generates offer letters using approved templates, fills candidate details, manages approvals, and sends finalized offers through email systems.

**Step 8: Onboarding**

- The chatbot initiates onboarding workflows, sends welcome communications, provisions accounts, creates HR records, and tracks onboarding completion tasks.

![Chatbot 3: Tool Augmented Chatbot](images/tool_augmented_chatbot.png)

### Problems

- Reactive ❌
- No Memory ❌
- Generic Advice ✅
- Can't take actions ✅
- Can't adapt ❌

### Chatbot 4: Agentic AI Chatbot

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

### Problems

- Reactive ✅
- No Memory ✅
- Generic Advice ✅
- Can't take actions ✅
- Can't adapt ✅

## Conclusion

- Generative AI is about creating, Agentic AI is about solving a goal
- Generative AI is a capability (content creation), while Agentic AI is a behavior (planning and goal-oriented action).
- Generative AI is reactive, Agentic AI is proactive (autonomous).
- Agentic AI uses Generative AI (LLMs) as a core building block to facilitate reasoning and planning (Generative AI is a building block of Agentic AI).

> The transition marks a shift from humans micromanaging every step to humans acting as supervisors of autonomous systems that perform the "heavy lifting."
