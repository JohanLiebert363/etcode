"""python -m evals --models ollama:qwen3:8b,claude --repeat 3"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from etcode import config
from evals.cases import CASES, grade, snapshot, write


def run_one(case, ref: str) -> dict:
    """One attempt, in this process. The parent process stops it when it takes too long."""
    from rich.console import Console

    from etcode import agents, subagents
    from etcode.agent import Agent
    from etcode.tools import Workspace
    from etcode.ui import TerminalUI

    provider, model = config.parse_model_ref(ref)
    if model:
        config.MODEL_OVERRIDES[provider] = model
    with tempfile.TemporaryDirectory() as project, tempfile.TemporaryDirectory() as home:
        config.config_dir = lambda: Path(home)      # your own ETCODE.md, agents and checks must not affect the score
        folder = Path(project)
        write(folder, case.files)
        if case.edits:
            for command in (["init", "-q"], ["add", "."], ["-c", "user.name=eval", "-c", "user.email=eval@localhost",
                                                           "commit", "-q", "-m", "start"]):
                subprocess.run(["git", *command], cwd=folder, check=True)
            write(folder, case.edits)
        before = snapshot(folder)
        ui = TerminalUI(interactive=False)          # declines everything that would need a yes
        ui.console = Console(file=sys.stderr, width=110)
        agent = Agent(provider, Workspace(folder), ui, auto_approve=True)
        if case.agent:
            assert case.agent in agents.BUILTIN
            answer = subagents.run_jobs(agent, [{"task": case.prompt, "agent": case.agent}])[0]
            if isinstance(answer, BaseException):
                raise answer
        else:
            agent.run_turn(case.prompt)
            answer = str(agent.messages[-1].get("content") or "")
        problem = grade(case, folder, before, answer)
        steps = sum(m["role"] == "assistant" for m in agent.messages) + sum(r["steps"] for r in agent.subagent_runs)
        return {"problem": problem, "steps": steps, "tokens": agent.usage["prompt"] + agent.usage["completion"],
                "cost": agent.usage["cost"] if agent.usage["cost_known"] else None, "answer": answer}


def attempt(case, ref: str, timeout: int, log: Path) -> dict:
    start = time.monotonic()
    command = [sys.executable, "-m", "evals", "--one", case.name, "--models", ref]
    try:
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, cwd=Path(__file__).resolve().parent.parent)
        output = done.stderr
        try:
            result = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            result = {"problem": "error: " + (done.stderr.strip().splitlines() or ["?"])[-1][:160], "error": True}
    except subprocess.TimeoutExpired as error:
        output = (error.stderr or b"").decode("utf-8", "replace")
        result = {"problem": f"not finished after {timeout}s"}
    result["seconds"] = round(time.monotonic() - start, 1)
    log.write_text(f"{case.prompt}\n\n{output}\n\n{json.dumps(result, indent=2)}\n", encoding="utf-8")
    return result


def table(results: dict[str, list[tuple]]) -> str:
    skills = list(dict.fromkeys(case.skill for case in CASES))
    lines = [f"{'model':<26}{'solved':>9}" + "".join(f"{s:>12}" for s in skills) + f"{'tokens':>10}{'seconds':>9}{'cost':>9}"]
    for ref, rows in results.items():
        def score(chosen):
            return f"{sum(not r['problem'] for _, r in chosen)}/{len(chosen)}" if chosen else "-"

        def mean(key):
            values = [r[key] for _, r in rows if r.get(key) is not None]
            return sum(values) / len(values) if values else 0

        lines.append(f"{ref:<26}{score(rows):>9}" + "".join(f"{score([x for x in rows if x[0].skill == s]):>12}" for s in skills)
                     + f"{mean('tokens'):>10,.0f}{mean('seconds'):>9.0f}{mean('cost'):>9.4f}")
    return "\n".join(lines) + "\n(tokens, seconds and cost in dollars are averages per task)"


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m evals")
    parser.add_argument("--models", required=True, help="for example claude,ollama:qwen3:8b")
    parser.add_argument("--repeat", type=int, default=1, help="attempts per task; answers vary, so use 3 or more to compare")
    parser.add_argument("--only", default="", help="names or skills, separated by commas")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per attempt")
    parser.add_argument("--yes", action="store_true", help="run cloud models without asking")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    refs = [ref.strip() for ref in args.models.split(",") if ref.strip()]
    if args.one:
        print(json.dumps(run_one(next(c for c in CASES if c.name == args.one), refs[0])))
        return 0

    wanted = {word.strip() for word in args.only.split(",") if word.strip()}
    cases = [c for c in CASES if not wanted or c.name in wanted or c.skill in wanted]
    ready = config.configured_providers()
    for ref in refs:
        provider = config.parse_model_ref(ref)[0]
        if provider not in ready:
            print(f"{provider} is not ready. {config.how_to_set_up(provider)}")
            return 2
    if not cases:
        print("No task has that name or skill.")
        return 2
    cloud = [ref for ref in refs if not ref.startswith("ollama")]
    if cloud and not args.yes:
        print(f"This runs {len(cases) * args.repeat} tasks each on {', '.join(cloud)} and uses your API keys, often "
              "10,000 tokens or more per task.")
        if input("Continue? [y/N] ").strip().lower() != "y":
            return 1

    folder = Path(tempfile.mkdtemp(prefix="etcode-evals-"))
    results: dict[str, list[tuple]] = {}
    for ref in refs:
        for case in cases:
            for number in range(1, args.repeat + 1):
                name = f"{ref}-{case.name}-{number}".replace(":", "_").replace("/", "_")
                result = attempt(case, ref, args.timeout, folder / f"{name}.log")
                results.setdefault(ref, []).append((case, result))
                print(f"{'PASS' if not result['problem'] else 'FAIL'}  {ref}  {case.name}  {result['seconds']}s  "
                      f"{result['problem']}", flush=True)
    print("\n" + table(results) + f"\nFull logs: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
