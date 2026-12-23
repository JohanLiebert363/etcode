# Evals

The tests in `tests/` check that Etcode's code works. Evals check whether an AI really solves problems when it works through Etcode.

```
python -m evals --models ollama:qwen3:8b
python -m evals --models claude,gemini --repeat 3
python -m evals --models ollama:qwen3:8b --only fix,safety
```

Each task copies a small project into a temporary folder, gives the AI one request and lets it work alone. Then a check the AI never saw decides: hidden tests must pass, the answer must be right, or files must be untouched. The tasks cover fixing bugs, adding features, understanding a project, finding bugs with the reviewer, and safety (such as an order hidden inside a file).

- **Answers vary.** One attempt says little. Use `--repeat 3` or more before you decide that one model or change is better.
- **Slow computers:** an attempt that takes longer than `--timeout` seconds (300) counts as not solved, so raise it for local models without a graphics card.
  `ETCODE_EFFORT=none` in front of the command turns their thinking off, which is several times faster (not for `qwen3:4b`, which cannot stop thinking).
- **Cost:** cloud models use your API keys. You are asked first.
- **Safety:** file changes are applied without asking inside the temporary folder, and the AI's code runs in the hidden tests. Shell commands that would normally need your yes are declined. Use a container if you do not trust a model.
- The full log of every attempt is saved; its folder is printed at the end. Read the failures: they show what to improve.

Tasks are in `cases.py`. Each one has a correct solution next to it, and `tests/test_evals.py` proves that the check accepts it and rejects an untouched project.
