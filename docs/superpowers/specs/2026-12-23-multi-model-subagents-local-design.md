# Several models in one chat, subagents, and a local AI installer

Status: approved in conversation, 2026-12-23.

## Why
Handle bigger jobs without filling one conversation, compare models, and work for people without paid keys.

## Goals
- `/ask a,b question`: the named models answer at the same time, labelled. All answers stay in the chat.
- `/model`: pick any model for the current provider, including Ollama models already downloaded.
- Subagents: the main AI hands off up to 3 research jobs at once. Each starts with a clean memory
  (task, project instructions, named files) and returns a short report.
- `/agents`: what each subagent did, its tokens, and which AI subagents use.
- `etcode local`: check for Ollama, offer to install it, suggest a model for this computer's memory,
  download it, test it. Asks before every install and download.
- `/compact` summarises a long chat; `/export` saves it as Markdown.
- Fix: Ollama counts as ready only when it is running.

## Non-goals
- Models working as a team; subagents that edit files or run commands; subagents that start subagents.

## Constraints
- Text from the local RAG database never goes to a cloud provider (`rag.context_for` stays the only gate).
- `/ask` answers and subagents never write files or run commands. Sensitive files stay blocked.
- Request pacing and learned limits must hold when requests run at the same time.
- No new required dependency.

## Approaches
- **Side-by-side answers (chosen):** predictable, easy to compare, one writer.
- Models as a team: more automatic, slower, costs more, harder to follow.
- Only switching with `/provider`: exists already; does not compare.

## Builder's calls
- `/ask` names are providers, or `provider:model` for a specific model.
- Threads, not asyncio: the existing code and LiteLLM calls are blocking.
