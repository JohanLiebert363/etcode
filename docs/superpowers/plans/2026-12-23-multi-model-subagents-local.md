# Multi-model chat, subagents and local AI Implementation Plan

**Goal:** Several models in one chat, read-only research subagents, and `etcode local`.
**Architecture:** Small new modules called from `cli.py` and `agent.py`. Parallel requests use daemon threads
through one helper, so Ctrl+C always works. All model names resolve through `config`.
**Spec:** `docs/superpowers/specs/2026-12-23-multi-model-subagents-local-design.md` (its Constraints apply to every task)

## Review Focus
- One model fails in `/ask`: the others are still shown and stored; if all fail the history is unchanged.
- History with tool calls sent to a model without tools: flattened to text first.
- Parallel requests under a pace: each gets its own slot.
- Main AI local, subagents cloud, local RAG text in play: subagents stay on the local model.
- Ollama running with no chat model, or the default model missing.

## Tasks (each: failing tests, code, passing tests)
- [x] 1. `ollama.py` (HTTP client), `config.py`: `ollama_models()`, `parse_model_ref(text) -> (provider, model|None)`,
  `MODEL_OVERRIDES`, `load_settings/save_setting`; readiness fix. `ai.chat(model=None)`, thread-safe `_pace`.
- [x] 2. `parallel.py`: `run_all(jobs, on_done) -> list[result | Exception]`, jobs take a cancel event.
- [x] 3. `transcript.py`: `flatten(messages)`, `compact(agent)`, `export(agent, name)`.
- [x] 4. `multi.py`: `parse_targets(text)`, `ask(agent, targets, question)`; `/ask`, `/model`.
- [x] 5. `subagents.py`: `TOOL_SPEC`, `run(agent, tasks) -> str`; agent wiring; `/agents`.
- [x] 6. `localsetup.py`: `run(ui, model=None) -> int`; `etcode local [MODEL]`.
- [x] 7. README, help text, full test run, real terminal check.
