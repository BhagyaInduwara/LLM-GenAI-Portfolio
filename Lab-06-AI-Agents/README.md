# Lab 06 — AI Agents

**Module:** PUSL3205 — Large Language Models and Generative AI
**Topic:** Building a tool-using AI agent with Ollama

## Resources (from lecturer)

- [Week 6.pdf](../Course-Notes/week-06-ai-agents/resources/Week%206.pdf) — "AI Agents & Agentic Frameworks" slides: chatbots vs autonomous agents, tool use and function calling, the ReAct (Reasoning + Acting) loop, agent memory, and LangChain vs AutoGen vs CrewAI.
- [Lab sheet 6.pdf](../Course-Notes/week-06-ai-agents/resources/Lab%20sheet%206.pdf) — Lab sheet: build a tool-using agent with LangChain + Ollama, then add memory, RAG, Google Calendar, and n8n workflows.

## What the lab involves

All parts use the local `llama3.2:3b` model from Lab 05.

| Part | Task |
|------|------|
| A | **Calculator agent.** Initialise the LLM, create a calculator tool (it opens the Windows Calculator and types the calculation with `pyautogui`), register the tool with the LLM, and write the agent execution loop. |
| A, exercise | **Multiple tools:** date and time, Notepad (open it and write text), file search by name or extension, file creation, and system information. Test with the 6 queries in the lab sheet (e.g. "Calculate 25 × 4", "Show my computer specifications"). |
| B | **Memory.** Store user information in SQLite so the agent remembers it ("My name is Alex" → "What is my name?"). Tools: calculator and memory search. |
| C | **RAG-powered agent.** Add a RAG search tool over the university knowledge base, reusing the Lab 05 RAG pipeline. Tools: calculator, memory search, and RAG search. |
| D | **Google Calendar tools.** Create an event, and check today's schedule (needs a Google API key and OAuth). |
| E | **n8n.** Run n8n locally in Docker, build an AI-agent workflow with the Ollama chat model (`http://host.docker.internal:11434`), and add Google Calendar tools (get events, create event). |
| Exercise | **Intelligent University Assistant** in n8n: chat interface, an AI agent, RAG, Google Calendar availability and event creation (after approval), Google Sheets student records, Google Docs, and Gmail notifications. |

## Tasks and implementation

## Results and evidence

## Observations

## Learning outcomes

## My work

- [notebooks/](notebooks/) — lab work
- [screenshots/](screenshots/) — screenshots of the results
- [notes.md](../Course-Notes/week-06-ai-agents/notes.md) — my notes
- [reflection.md](../Course-Notes/week-06-ai-agents/reflection.md) — my reflection
