# Lab 02 — LLMs in Everyday Life

## Laboratory session

**Lab 02:** AI in everyday challenges (group activity) · **Module:** PUSL3205 — Large Language Models and Generative AI · **Week 2:** Transformers and Attention

## Objective

Apply an LLM to a real everyday problem that students face, using it as a **product-development partner**:
brainstorm, refine and present a product concept, name, key features, target user and a visual prototype. The aim is
to practise critical thinking, problem solving and creativity, and to see how AI can be applied to a real situation.

## Tasks and implementation

Our group was given **Group 1: The Forgetful Student**:

> University students often rush between lectures, labs, and activities. They sometimes forget important things such
> as ID cards, chargers, USB drives, books, water bottles, or assignment materials. Design a product that helps
> students remember and manage the things they need throughout the day.

What we did:
1. Discussed the problem and real examples from the group ([discussion-summary.md](group-activity/discussion-summary.md)).
2. Used an LLM to generate and refine product ideas, names and features.
3. Chose and designed **PackWise**: a smart packing companion that reads a student's timetable, builds a daily packing list from it, and reminds them before they leave.
4. Built the deliverables: slides, an app-flow diagram, an interactive prototype, and a working web app
   ([PackWise repository](https://github.com/BhagyaInduwara/PackWise)).
5. Presented the concept to the class (2–3 minutes).

Group members and roles: [group-members.md](group-activity/group-members.md).

## Results and evidence

| Deliverable | File |
|---|---|
| Presentation slides | [Packwise.pptx](group-activity/Packwise.pptx) |
| App flow diagram | [packwise_app_flow.png](group-activity/packwise_app_flow.png) |
| Interactive prototype (open in a browser) | [PackWise App.html](group-activity/PackWise%20App.html) |
| Working web app: Next.js, with an AI Assistant on Llama 3.3 70B via OpenRouter | [github.com/BhagyaInduwara/PackWise](https://github.com/BhagyaInduwara/PackWise) |
| Product outcome (concept, features, target user) | [activity-outcomes.md](group-activity/activity-outcomes.md) |

![PackWise app flow](group-activity/packwise_app_flow.png)

<!-- Add screenshots of the prototype and of the LLM conversation(s) used during the activity to screenshots/. -->

## Observations

1. **The LLM is fast at breadth.** It quickly produced many ideas, feature lists and a working HTML UI, which would
   have taken the group much longer by hand.
2. **The group was needed for judgement.** Choosing the idea, deciding which features mattered for a real student,
   and keeping the product simple were group decisions. The LLM gives options, not priorities.
3. **Starting on paper helped.** Sketching the UI and the flow diagram ourselves first gave the LLM clear input, so
   the generated UI matched what we wanted instead of a generic design.
4. **Working individually first, then together, gave better ideas.** Each member proposing a solution before
   discussing produced more variety than brainstorming together from the start.
5. **It's a real LLM use case.** The final app uses an LLM inside the product too (the Assistant tab, on Llama 3.3
   70B): the same technology used to design the product became one of its features.

## Learning outcomes

- Using an LLM as a brainstorming and design partner, while keeping the decisions with the group.
- Turning a vague everyday problem into a concrete product: target user, key features, prototype.
- Writing effective prompts to get useful, specific ideas rather than generic ones.
- Presenting a product concept clearly in a short time.

## Lecture content: Transformers and attention

The Week 2 lecture covered the neural-network foundations behind LLMs: neurons and activations, backpropagation and
vanishing gradients, why RNNs weren't enough, **Query/Key/Value self-attention**, multi-head attention, and the
Transformer from "Attention Is All You Need". The lecturer's example notebook (`transformer_practice.ipynb`) builds a
tiny character-level Transformer by hand. Lab 03 builds on that directly. See [notes.md](../Course-Notes/week-02-transformers-and-attention/notes.md).

## Resources (from lecturer)

- [Week 2.pdf](../Course-Notes/week-02-transformers-and-attention/resources/Week%202.pdf) — Lesson 2 slides: neural network basics, attention, multi-head attention, and the "AI in everyday challenges" exercise.
- [Lab sheet 2.pdf](../Course-Notes/week-02-transformers-and-attention/resources/Lab%20sheet%202.pdf) — Group challenge cards (8 everyday student problems).
- [1706.03762v7.pdf](../Course-Notes/week-02-transformers-and-attention/resources/1706.03762v7.pdf) — "Attention Is All You Need" (Vaswani et al., 2017).

## Notes and reflection

- [notes.md](../Course-Notes/week-02-transformers-and-attention/notes.md) · [reflection.md](../Course-Notes/week-02-transformers-and-attention/reflection.md)
