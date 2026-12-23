# Named agents, plug-in tools (MCP), automatic checks, web reading

Status: these four parts were chosen by the user on 2026-12-23. Grouped undo, `/diff`, to-do lists and git commands were not.

- **Named agents:** reviewer, debugger, tester, security, architect, plus your own Markdown files. They read files and
  run read-only git commands, and report. `/agent NAME task`, or the main AI chooses through `run_subagents`.
- **Automatic checks:** `/check COMMAND` stores one approved command per folder in the *user's* settings, never in the
  project. After a turn's edits it runs; on failure the AI gets the output, at most 3 times.
- **MCP:** servers are listed in the user's `mcp.json` only. A cloned project can never add one, because a server is a
  command that runs on this computer. Each call asks, unless that tool was marked as trusted.
- **Web reading:** `read_web_page` asks once per site per session. Addresses on this computer or the local network are refused.

Approaches: agents could have edited files in separate copies (rejected: conflicts, hard to trace); project-level MCP and
check settings are common elsewhere (rejected: opening someone else's project would run their commands).

Privacy: a project's own agent file cannot move a chat from a local model to a cloud provider.
MCP library version 2 needs Python 3.11; on 3.10 only `/mcp` is unavailable.
