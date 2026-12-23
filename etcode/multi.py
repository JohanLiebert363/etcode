"""/ask: several models answer the same question side by side."""
from __future__ import annotations

import re

from . import ai, config, parallel, transcript

MAX_MODELS = 5
SYSTEM_PROMPT = (
    "You are one of several AI models answering the same question side by side in Etcode, a coding assistant for "
    "the terminal. Give your own answer to the last message. You have no tools here: you cannot open or change "
    "files. If you need a file that is not in the conversation, say which one. Replies are shown as Markdown in "
    "a terminal, so keep them short and clear."
)
USAGE = "Usage: /ask claude,gemini your question  (or /ask all your question)"


class AskError(Exception):
    pass


def label(target) -> str:
    provider, model = target
    return f"{config.PROVIDERS[provider]['label']} ({model or config.model_for(provider)})"


def parse_targets(text: str):
    """'claude,ollama:qwen3:8b why?' -> ([(provider, model or None), ...], 'why?')"""
    match = re.fullmatch(r"\s*([^\s,]+(?:\s*,\s*[^\s,]+)*)\s+(\S.*)", text, re.DOTALL)
    if not match:
        raise ValueError(USAGE)
    ready = config.configured_providers()
    if match.group(1).lower() == "all":
        targets = [(name, None) for name in ready]
    else:
        targets = list(dict.fromkeys(config.parse_model_ref(ref.strip()) for ref in match.group(1).split(",")))
    for provider, _ in targets:
        if provider not in ready:
            raise ValueError(f"{provider} is not ready. {config.how_to_set_up(provider)}")
    if not targets:
        raise ValueError("No AI is ready. Run `etcode keys` or `etcode local`.")
    if len(targets) > MAX_MODELS:
        raise ValueError(f"Ask at most {MAX_MODELS} models at once.")
    return targets, match.group(2).strip()


def ask(agent, targets, question: str) -> None:
    """Send the conversation and the question to every target at once. Answers are shown as they arrive
    and stored in the conversation, so any model can build on them. Local RAG text is never used here,
    because the answers may later go to a cloud provider."""
    system = SYSTEM_PROMPT
    if agent.instructions():
        system += "\n\nProject instructions from the user (follow them):\n" + agent.instructions()
    agent.refresh_project_map()
    systems = {provider: system + agent.project_map(provider) for provider, _ in targets}
    history, _ = ai.trim_history(transcript.flatten(agent.messages + [{"role": "user", "content": question}]),
                                 config.MAX_CONTEXT_TOKENS)

    def job(target):
        provider, model = target
        kwargs = {"model": model} if model else {}
        if agent.effort:
            kwargs["effort"] = agent.effort
        return lambda cancel: ai.chat(provider, [{"role": "system", "content": systems[provider]}] + history,
                                      notify=lambda text: agent.ui.warn(f"{provider}: {text}"), **kwargs)

    answers: dict[int, str] = {}

    def on_done(index, result):
        if isinstance(result, BaseException):
            agent.ui.warn(f"{label(targets[index])} did not answer: {str(result)[:400]}")
            return
        agent.record_usage(result.usage)
        answers[index] = result.content.strip() or "(empty reply)"
        agent.ui.show_model_answer(label(targets[index]), answers[index])

    with agent.ui.status(f"Asking {len(targets)} model{'s' if len(targets) != 1 else ''}..."):
        parallel.run_all([job(target) for target in targets], on_done)
    if not answers:
        raise AskError("None of the models answered. Your question was not added to the conversation.")
    combined = "\n\n".join(f"[Answer from {label(targets[i])}]\n{answers[i]}" for i in sorted(answers))
    agent.messages += [{"role": "user", "content": question}, {"role": "assistant", "content": combined}]
