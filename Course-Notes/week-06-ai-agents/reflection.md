# Week 6 Reflection

## What I learned

An agent is mostly ordinary code around the LLM. The model only *asks* for a tool, and my loop decides what actually
runs, catches errors and stops runaway loops. Tool descriptions matter as much as the system prompt: improving the
`rag_search` docstring did more than adding rules to the prompt.

## What was challenging

Making a 3B model behave reliably. It called the calculator on "My name is Alex", ignored memory results it had just
retrieved, invented a cafeteria closing time, and sometimes wrote tool calls as broken JSON text instead of making
them. Each problem needed its own fix:
- storing only statements in memory
- a *shorter* prompt
- returning fewer retrieved chunks
- repairing malformed tool calls in the loop

Asking the model to "try again" didn't work at temperature 0, because it repeats exactly the same output.

## How it connects to earlier weeks

Part C reuses the Week 5 RAG pipeline as one tool among several, so the agent decides *when* retrieval is needed. The
grounding problems from Week 5 (answer only from the context) came back in a new form: the agent has to trust tool
results over its own training data.

## Questions I still have

How much of this fragility goes away with a larger model? Would a 7–8B model need the same defensive fixes, or are
they mainly a small-model problem?

## What I'd try next

Build the n8n "Intelligent University Assistant" from the lab sheet. It needs a human-approval step before creating
calendar events, which links to the "human-in-the-loop for irreversible actions" point from the lecture.
