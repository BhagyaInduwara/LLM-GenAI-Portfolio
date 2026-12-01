# Lab 06 — AI Agents

## Laboratory session

**Lab 06:** Building a Tool-Using AI Agent with Ollama · **Module:** PUSL3205 — Large Language Models and Generative AI

## Objective

Turn a local LLM (`llama3.2:3b` via Ollama) from a text generator into an **agent**: a system that decides when to call
tools, runs them, observes the results, and uses them to answer or act. The agent is built up in stages: tools
(Part A), long-term memory (Part B), retrieval over university documents (Part C), and a real external API, Google
Calendar (Part D).

## Tasks and implementation

| Notebook | Lab sheet part | What it does |
|---|---|---|
| [01_tool_agent.ipynb](notebooks/01_tool_agent.ipynb) | Part A + Exercise | The 8 lab-sheet steps: check the model, install, import, initialise the LLM, create a calculator tool, register it with `bind_tools`, write the agent loop, test. Then 5 more tools (date/time, Notepad, file search, file creation, system info) and the 6 test queries. |
| [02_memory_agent.ipynb](notebooks/02_memory_agent.ipynb) | Part B | SQLite long-term memory. The agent has a calculator and a `memory_search` tool. Compares a conversation without memory and with memory, and shows memory surviving a restart. |
| [03_rag_agent.ipynb](notebooks/03_rag_agent.ipynb) | Part C | Adds a `rag_search` tool that reuses the Lab 05 RAG pipeline (Qwen3 embeddings + ChromaDB + cross-encoder rerank). The agent has 3 tools. |
| [04_google_calendar_agent.ipynb](notebooks/04_google_calendar_agent.ipynb) | Part D | `create_calendar_event` and `get_today_schedule` tools with two interchangeable backends: the **Google Calendar API** (OAuth), used when `credentials.json` is present, and a **local iCalendar file** (`agent_calendar.ics`, standard RFC 5545 format) otherwise. Google Cloud asked for a payment card, so the run used the local backend, and the `.ics` file was imported into Google Calendar. |
| [agent_app.py](notebooks/agent_app.py) | Demo app | A Streamlit chat app around the agent, running fully locally on `llama3.2:3b`. It has 7 tools (university RAG, SQLite memory, calculator, date/time, system info, save/search notes), shows every tool call under the answer, and has a sidebar with tool on/off switches, example prompts and the stored memories. See [Demo app](#demo-app). |
| [agent_core.py](notebooks/agent_core.py) | Shared | The pieces notebooks 02–04 reuse: safe calculator, SQLite `Memory`, and the `run_agent` loop. |

**How the agent works (the ReAct loop from the Week 6 slides):**

```
user message → LLM (with tool schemas from bind_tools)
     ├─ replies with text            → final answer
     └─ replies with tool call(s)    → run each tool → send results back as ToolMessages → LLM again (repeat)
```

The LLM never runs code itself. It only sees each tool's name, docstring and argument types, and asks for a call.
`run_agent` runs the tool, catches errors (and sends them back to the model instead of crashing), and stops after
`max_steps` so a confused model can't loop forever.

**Design decisions:**
- **No `eval()` in the calculator.** The expression comes from the LLM, so `eval()` would let it run any Python.
  `evaluate_expression` walks the syntax tree and only allows numbers and arithmetic operators.
- **Memory stores statements, not questions.** See observation 2 below.
- **Secrets stay out of git.** `credentials.json`, `token.json` and `memory.db` are in `.gitignore`.

## Results and evidence

**Part A: all 6 test queries from the lab sheet** (real run; outputs saved in the notebook):

| # | Query | Tool chosen | Result |
|---|---|---|---|
| 1 | Calculate 25 × 4 | `calculator` | 100 ✅ |
| 2 | What is the date today? | `get_current_datetime` | Tuesday, November 24, 2026 ✅ |
| 3 | Open Notepad and write Hello Students | `write_in_notepad` | Text written ✅ |
| 4 | Find all PDF files in …\MSC AI | `search_files` (`*.pdf`) | Found all 5 PDFs ✅ |
| 5 | Create a file called test.txt … with Hello World | `create_file` | File created; content verified as "Hello World" ✅ |
| 6 | Show my computer specifications | `get_system_info` | Windows 11, Intel 4 cores / 8 threads, 15.8 GB RAM ✅ |

| The agent driving Calculator ("Calculate 25 × 4") | The agent writing in Notepad |
|---|---|
| ![Calculator showing 25 × 4 = 100](screenshots/partA_calculator.png) | ![Notepad showing Hello Students](screenshots/partA_notepad.png) |

**Part B: memory** (saved outputs are in the notebook)

| | User | Agent |
|---|---|---|
| Without memory | My name is Alex. → What is my name? | "I don't have that information…" |
| With SQLite memory | My name is Alex. → What is my name? | `memory_search('my name')` → "Your name is Alex." ✅ |
| After a "restart" (new `Memory` object) | Do you remember my name? | "Your name is Alex." ✅ |

**Part C: RAG agent**

| Question | Tools used | Answer |
|---|---|---|
| What attendance do I need to sit the final exam? | `rag_search` | 80% in lectures, practicals and tutorials ✅ |
| What is my name? | `memory_search` | Alex ✅ |
| What is 15% of 1500? | `calculator` | 225 ✅ |
| 2 library books returned 3 days late, fine? | `rag_search` | 2 × 3 × $0.50 = $3.00 (= LKR 300) ✅ |
| 1 book 10 days late, fine? | `rag_search` | Gave the rate (LKR 50/book/day) but not the total LKR 500 ⚠️ |
| What time does the cafeteria close? | `rag_search` | "The documents do not cover this" ✅ (no made-up answer) |

**Part D: calendar agent** (real run, local iCalendar backend; outputs saved in the notebook)

| Request | Tool call | Result |
|---|---|---|
| Create an event called LLM Lab Revision tomorrow at 10:00 for 2 hours | `create_calendar_event(date='2026-12-03', start_time='10:00', duration_minutes=120)` | Event created ✅ ("tomorrow" correctly resolved to 3 Dec) |
| Add a meeting with my capstone supervisor today at 16:30 for 30 minutes | `create_calendar_event(date='2026-12-02', start_time='16:30', duration_minutes=30)` | Event created ✅ |
| What is on my schedule today? | `get_today_schedule()` → `16:30 - Meeting with Capstone Supervisor` | Correct ✅ (tomorrow's event correctly not listed) |

The agent wrote [`notebooks/agent_calendar.ics`](notebooks/agent_calendar.ics), with times stored in UTC (10:00 in
Colombo = `043000Z`). Importing it into Google Calendar (calendar.google.com → Settings → Import & export → Import)
shows both events in the real calendar.

<!-- Add a screenshot of the imported events in Google Calendar to screenshots/partD_calendar.png. -->

## Observations

1. **A 3B model is a fragile agent.** It reliably picks the right tool for clear, single-step requests (all 6 Part A
   queries). It struggles when it has to choose between three tools and chain steps.
2. **Storing every message as memory made recall worse.** The first version stored questions too, so a search for
   "name" returned both "What is my name?" and "My name is Alex.", and the model replied that it didn't know the
   name. Storing only statements fixed it.
3. **Shorter prompts worked better.** A long, detailed rule list for the RAG agent made the model ignore tool results.
   It answered "$6" for the library fine without searching, and invented "the cafeteria closes at 7:00 PM". A short
   prompt plus a more specific `rag_search` docstring fixed both. The tool description matters as much as the prompt.
4. **The model sometimes writes tool calls as broken JSON text**, e.g. `{"name":"rag_search",""parameters":{…}}`.
   Asking it to retry didn't help: at temperature 0 it repeats exactly the same output. `run_agent` now repairs and
   runs these calls; the `[recovered]` lines in notebook 03 show it happening.
5. **Less retrieved context helped.** With 4 chunks the model missed the fine rule even though it was in the
   results; with 2 it found it.
6. **GUI automation is risky.** The first real run of the Notepad tool typed "Hello Students" into a *different*,
   already open document: Windows 11 Notepad reopens previous tabs, and `pyautogui` types into whatever has focus.
   The tool now creates and opens its own new file, so the text always goes into a fresh tab. Tools that take real
   actions need the same care as the "human-in-the-loop for irreversible actions" point in the lecture.
7. **Remaining errors:** the model doesn't always finish a multi-step calculation (the 10-day fine). It sometimes calls
   `memory_search` when the user simply states a fact. And it read "Which year am I in?" as the calendar year (2026)
   rather than the year of study, even though memory said "third year".
   In Part D, after successfully creating "LLM Lab Revision", the model's reply said "Today's schedule is empty".
   The action was right, but the sentence describing it was wrong, so tool results should be shown to the user
   directly rather than trusted to the model's summary.
8. **Multi-step chains are beyond a 3B model.** In the demo app (7 tools), "If I return 2 library books 3 days late,
   how much is the fine?" needs two steps: look up the rate with `rag_search`, then calculate. The model usually
   skipped the lookup and calculated with a guessed rate, giving answers like LKR 6, LKR 60, LKR 110 and LKR 300
   across runs. Rewording the system prompt and the calculator's description didn't fix it, and neither did reducing
   the app to 2–3 tools. Single-step tasks were reliable (all 9 demo examples), so the app's examples stick to those.
   Chaining tools needs a larger model, or a fixed workflow where the code, not the model, decides the order.

## Demo app

A small chat application that shows the agent working, built with Streamlit (as in Lab 05) on the local `llama3.2:3b`.

```
cd Lab-06-AI-Agents/notebooks
python -m streamlit run agent_app.py
```

- **Chat:** type a request, or click one of the example prompts in the sidebar.
- **🔧 Agent steps:** under each answer, an expandable box lists every tool call the agent made: tool name,
  arguments, and the result it observed. This is the ReAct loop made visible.
- **Sidebar:** switch tools on and off, see what's stored in long-term memory, and clear the chat or the memory.
- **Safe by design:** the note tools can only read and write `notebooks/agent_notes/` (titles are sanitised so a name
  like `../x` can't escape it), the calculator never uses `eval()`, and only statements about the user ("My name
  is…", "I'm…") are saved to memory.

**Tested** with Streamlit's `AppTest` (the real app script and the real local model) on all 9 example prompts:

| Example | Tool used | Answer |
|---|---|---|
| What attendance do I need to sit the final exam? | `rag_search` | 80% in lectures, practicals and tutorials ✅ |
| How many books can an undergraduate borrow, and for how long? | `rag_search` | 5 books for 14 days, renewable twice online ✅ |
| My name is Alex and I'm a final year student. | (saved to memory) | "Nice to meet you, Alex!" ✅ |
| What is my name? | `memory_search` | "You are Alex, a final year student." ✅ |
| What is 15% of 1500? | `calculator` (`15 / 100 * 1500`) | 225 ✅ |
| Save a note called exam prep: revise RAG and agents on Friday | `save_note` | Saved ✅ |
| What notes do I have? | `search_notes` | "exam prep: revise RAG and agents on Friday" ✅ |
| What's the date today? | `get_current_datetime` | Tuesday, 01 December 2026 ✅ |
| Show my computer specifications | `get_system_info` | Windows 11, 4 cores / 8 threads, 15.8 GB ✅ |

<!-- Add a screenshot of the app (with an "Agent steps" box expanded) to screenshots/demo_app.png. -->

## Learning outcomes

- How tool calling works: the model outputs a structured request, and the application runs it.
- How to build the ReAct (reason → act → observe) loop by hand, including step limits and error handling.
- Adding long-term memory with SQLite, and why *what* you store matters as much as storing it.
- Using a RAG pipeline as one tool among several, so retrieval happens only when the agent decides it's needed.
- Calling an external API (Google Calendar) from an agent, with OAuth and safe handling of secrets.
- That small local models need defensive engineering (short prompts, precise tool descriptions, output repair) to
  behave reliably as agents.

## How to run

Ollama must be running with `llama3.2:3b` pulled. Notebook 03 also needs the Lab 05 vector store
(`Lab-05-RAG-Pipeline/notebooks/rag_app/chroma_db`; build it with `python ingest.py` in that folder).

```
cd Lab-06-AI-Agents/notebooks
jupyter notebook
```

Open the notebooks in order. Notebook 01 types into Calculator and Notepad, so don't type anywhere while those cells run.

## Not done yet

- **Part D with the Google Calendar API:** the notebook switches to it automatically once a `credentials.json` from
  Google Cloud is placed in `notebooks/`. This wasn't possible here because Google Cloud asked for a payment card.
- **Part E (n8n) and the Intelligent University Assistant exercise:** these are built in the n8n web editor (Docker),
  not in notebooks. Steps:
  1. Start **Docker Desktop**, then in PowerShell:
     ```
     docker volume create n8n_data
     docker run -d --name n8n --restart unless-stopped -p 5678:5678 -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
     ```
  2. Open <http://localhost:5678/> and create the owner account.
  3. New workflow: **Chat Trigger** → **AI Agent**. Attach an **Ollama Chat Model** sub-node with base URL
     `http://host.docker.internal:11434` and model `llama3.2:3b`, then set the agent's system message.
  4. Add **Google Calendar** tool nodes ("Get many events" and "Create an event") with a Google OAuth credential.
  5. Test in the chat panel, then **export the workflow** (⋯ → Download) and save the JSON to `notebooks/`, with
     screenshots of the workflow and a test chat in `screenshots/`.

## Resources (from lecturer)

- [Week 6.pdf](../Course-Notes/week-06-ai-agents/resources/Week%206.pdf) — "AI Agents & Agentic Frameworks" slides: chatbots vs autonomous agents, tool use and function calling, the ReAct loop, agent memory, and LangChain vs AutoGen vs CrewAI.
- [Lab sheet 6.pdf](../Course-Notes/week-06-ai-agents/resources/Lab%20sheet%206.pdf) — Lab sheet: tool-using agent with LangChain + Ollama, then memory, RAG, Google Calendar, and n8n workflows.

## Notes and reflection

- [notes.md](../Course-Notes/week-06-ai-agents/notes.md) · [reflection.md](../Course-Notes/week-06-ai-agents/reflection.md)
