# Activity Outcomes

**Task (Lab sheet 2, "AI in everyday challenges"):** take a real student problem from a challenge card and use an LLM as a product-development partner. Design the product concept, name, key features, target user and a mock-up, then present it in 2–3 minutes.

**Our challenge:** The Forgetful Student, who leaves home without the things they need for the day.

## Our product: PackWise

A smart packing companion that reads a student's timetable, builds a daily packing list from it, and reminds them before they leave.

- **Target user:** forgetful university students who rush between lectures, labs and activities.
- **Key features:**
  - Builds a daily "what to bring" checklist from the student's timetable, emails and habits
  - Today and Schedule views of the day's classes and items
  - Sends a reminder before the student leaves
  - **AI Assistant:** a chat tab where students ask about their day; an LLM answers using their current timetable and checklist as context
  - **Integrations:** switches to connect data sources (Google Drive, university email, LMS, calendar, weather)
  - Works on phone (bottom tabs) and desktop (sidebar)

**Working app:** [github.com/BhagyaInduwara/PackWise](https://github.com/BhagyaInduwara/PackWise), built with Next.js, React,
TypeScript and Tailwind CSS. The Assistant calls Llama 3.3 70B through OpenRouter from a server-side route, so the
API key never reaches the browser. The data is demo data stored in the browser.

## Deliverables

| File | What it is |
|------|------------|
| [Packwise.pptx](Packwise.pptx) | Presentation slides |
| [packwise_app_flow.png](packwise_app_flow.png) | App flow diagram |
| [PackWise App.html](PackWise%20App.html) | Interactive app prototype (open in a browser) |
| [PackWise repository](https://github.com/BhagyaInduwara/PackWise) | Working web app (Next.js) with the AI Assistant |

## How we used the LLM

<!-- What did you ask the LLM to help with (naming, features, user personas, the mock-up)? What did it suggest that you kept, and what did you change or reject? -->
