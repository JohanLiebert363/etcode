# Etcode


An AI coding assistant for your terminal. It works with OpenAI, Gemini, Claude, and local models on your own computer (Ollama), and can read and change files in the folder you run it from. You approve every change first.
<img width="1218" height="612" alt="Screenshot 2026-11-05 231259" src="https://github.com/user-attachments/assets/e2357b1e-30a4-4f00-a236-3b352a48dc58" />

## Install

You need Python 3.10 or newer. On Windows, tick "Add python.exe to PATH" in the Python installer.

```
pip install pipx
pipx ensurepath
```

Close the terminal and open a new one, then:

```
pipx install git+https://github.com/JohanLiebert363/etcode
```

To update later: `pipx upgrade etcode`.

## First run

```
etcode keys
```

This opens a page on your own computer. Paste the API key for any provider you have (OpenAI, Google Gemini, or Anthropic) and save. Keys are stored in your user folder (`%APPDATA%\etcode` on Windows, `~/.config/etcode` elsewhere), not in any project. Never share that file.

Then go to any project folder and start:

```
cd path\to\your\project
etcode
```

You can also set `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` instead of using the page.

## Free local AI (no key needed)

```
etcode local
```

This sets up an AI that runs on your own computer with [Ollama](https://ollama.com). It checks whether Ollama is installed and offers to install it, suggests a model that fits your computer's memory, downloads it and tests it. It asks before installing or downloading anything. To get a specific model, name it: `etcode local qwen3:8b`.

Then start with `etcode -p ollama`. Local models are slower and weaker than the cloud ones, and small ones may struggle to edit files.

Small models often describe work instead of doing it. When a local model answers with code or commands but does nothing, Etcode asks it once more to turn that into real steps, and you approve each one as usual. This does not happen when you asked a question.

Etcode asks Ollama for room for 16,384 tokens, because Ollama's own default (often 4,096) is half full before you type anything. This takes about 1 GB more memory with a 7B model. If your computer gets slow, set `ETCODE_OLLAMA_CONTEXT=8192`; for longer conversations, raise it.

## Projects

When you start `etcode` in your home folder, it asks which project you want to work on: one you used before, a new one, or another folder. A new project gets its own folder in `Projects` in your home folder; type a path instead of a name to put it somewhere else. In any other folder Etcode starts right away. `/projects` shows the same menu at any time.

## Using it

| Do this | To get this |
|---|---|
| Enter | send your message; while the AI is working, it is sent after the current reply |
| Ctrl+C | stop the AI while it is working |
| Alt+Enter (or Ctrl+J) | add a new line |
| `/` | opens a menu of commands and skills, and then of what can follow, such as models after `/model`. Keep typing to narrow it, Tab or the arrow keys pick, Enter fills it in and Enter again sends |
| Paste anything | big pastes show as `[Pasted text #1: N lines]` and the full text is sent |
| `@path/to/file` | attach that file's contents; typing `@` opens a menu of your files |
| `cat big.txt \| etcode` | send a huge input without the prompt |
| `!git status` (or `/run git status`) | run a shell command yourself; the output is sent with your next message, handy for failing tests |
| `/projects` | switch to a recent project or make a new one |
| `/cd folder` | change the folder the AI works in (`/cd ..` goes up, `/cd` shows the current one) |
| `/ls [folder]` | list files |
| `/undo` | undo the last file change |
| `/diff [file]` | show everything the AI changed in this session, one diff per file |
| `/rewind` | go back to an earlier message, see below |
| `/theme` | change the colours: orange, ocean, forest, violet, mono, or light for light terminals |
| `/auto on` | apply changes without asking (`/auto off` to stop) |
| `/provider` | pick another AI from a menu (or type `/provider claude`) |
| `/model` | pick a model from a menu, or type one: `/model gpt-4o`, `/model ollama:qwen3:8b`, `/model default` |
| `/ask claude,gemini question` | several models answer at the same time, see below |
| `/team build a todo app` | a planner, builder, critic and boss do one task together, see below |
| `/agent reviewer` | run a specialist agent, see below |
| `/check npm test` | run your tests after every change the AI makes, see below |
| `/mcp` | connect plug-in tools such as GitHub, databases or a browser, see below |
| `/agents` | what subagents did and what they cost, see below |
| `/map` | show what the AI is told about your project |
| `/context` | show what fills the AI's memory (messages, files, tools, project map) and how much room is left |
| `/compact` | replace a long conversation with a summary to free up space |
| `/export [file]` | save the conversation as Markdown in the project folder |
| `/stream on\|off` | show replies as they are written, or only when complete |
| `/save name`, `/load name`, `/sessions` | save, restore and list conversations |
| `/init` | have the AI write an `ETCODE.md` for the current project |
| `/effort` | how hard the AI thinks: low, medium, high or default (menu, or `/effort high`) |
| `/skills` | list skills; run one with `/name`, create one with `/skills new name` |
| `/review`, `/explain`, `/fix`, `/test`, `/commit`, `/plan` | built-in skills, see below |
| `/status`, `/clear`, `/help`, `/exit` | the rest of the commands |

Options: `etcode --continue` (or `-c`) picks up your last conversation, `etcode --allow-commands` lets the AI run commands without asking (risky), `etcode -w FOLDER` works on another folder, `etcode -p openai|gemini|claude|ollama` skips the provider question, `etcode --auto` starts with auto-approve on, `etcode --version`.

## Typing while the AI works

The input box stays at the bottom while the AI thinks, writes or runs a command, so you can already type. Enter puts your message in line (shown as `Next: ...`) and it is sent when the current reply is finished. Ctrl+C stops the AI; messages that were waiting go back into the box, so nothing is sent by surprise.

While a reply is being written you see the end of it above the box, and the whole reply once it is complete. When the AI needs an answer from you, such as approving a change, the box makes room for the question. If you are typing at that moment, the question waits until you pause, and your text comes back afterwards. If your terminal has trouble with this, turn it off with `ETCODE_LIVE_INPUT=0`.

## Several models in one chat

`/ask claude,gemini how should I fix this?` sends the question and the conversation so far to both models at once and shows each answer with its name. Use `/ask all ...` for every AI you have set up, or name a model: `/ask claude,ollama:qwen3:8b ...`. Up to 5 can answer at once.

The answers stay in the conversation, so you can go on with any model: "use Gemini's idea and fix it". In `/ask` the models only write text. They cannot open or change files, so attach what they need with `@file`. Everything in the conversation goes to every model you ask, and each answer uses tokens from its own provider.

## A team for one task

`/team write a script that renames my photos by date` passes one task through four roles. Each one reads everything written so far:

1. **Planner** makes a short plan
2. **Builder** does the work
3. **Critic** lists the mistakes and says whether they need fixing
4. **Boss** fixes them and writes the complete result

The Critic then checks the fixed version. This ends when it finds nothing serious, or after 2 rounds; `/team rounds=4 ...` allows more (up to 5).

The AI you are chatting with does the work, and a different AI is the critic when you have one: Claude, Claude Code, OpenAI or Gemini, in that order. Claude Code only has to be installed and signed in (the `claude` command); it needs no API key. Type `/team` alone to see who does what, and choose for yourself like this:

```
/team critic=claude-code builder=ollama:qwen2.5-coder:7b your task
/team planner=architect critic=security your task
```

The planner and the critic can also be a specialist agent (see below). Everyone can read files in your project, except secret ones, but nobody can change them. Claude Code is the exception: it only sees the task, the project map and what the others wrote. The team does not see the earlier conversation, so put what matters in the task. If an AI fails, another one from the same team takes over. When you chat with a local AI, Etcode asks before it sends the work to a cloud critic you did not name.

When the result contains code, Etcode offers to have the AI put it into your files, and you approve each change as usual. You can also say "apply this" later. A task makes at least three requests, and more when members read files or there are several rounds. What Claude Code uses is not in Etcode's token count. A local model needs enough context for the whole log, see `ETCODE_OLLAMA_CONTEXT` above.

## Subagents

For broad questions ("how does login work in this project?") the AI can hand off up to 3 research jobs that run at the same time. Each subagent starts with a clean memory: its task, your project instructions and the files it was given. It can only list, search and read files, and sends back a short report, so your main conversation stays small.

`/agents` lists what each one did and its tokens. `/agents model gemini` (or `ollama:qwen3:8b`) uses a cheaper or local model for them, `/agents model same` goes back, and `/agents off` turns them off. Subagents make extra requests, so free plans reach their limits sooner; Etcode spaces the requests out when it knows the limit.

## Specialist agents

| Agent | What it does |
|---|---|
| `/agent reviewer` | reviews your uncommitted changes |
| `/agent debugger the login fails after a restart` | finds the cause of a bug |
| `/agent tester` | finds what is not tested and which tests to write |
| `/agent security` | looks for security problems |
| `/agent architect add dark mode` | plans how to build something in this project |

Agents read files and run read-only git commands, then report. They never change anything. The report stays in the chat, so you can say "fix these" next. The AI can also call them itself when one fits.

`/agent new docs` creates `.etcode/agents/docs.md`, where you describe your own. Add `model: gemini` or `model: ollama:qwen3:8b` to its header to give it its own AI. Agents in your user folder under `agents` work in every project. An agent file that comes with a project cannot move your chat from a local AI to a cloud one. `ETCODE_SAFE_COMMANDS=0` also stops agents from running git.

## Automatic checks

`/check npm test` (or any command) runs your tests each time the AI has changed files. If they fail, the AI sees the output and gets up to 3 tries to fix them. Type `/check` without a command to choose from suggestions, or to run the check now. `/check off` stops it.

The command is saved in your own settings for that folder, never in the project. It runs without asking, so with `/auto on` code the AI just wrote will run before you have seen it; Etcode reminds you of this.

## Plug-in tools (MCP)

[MCP](https://modelcontextprotocol.io) servers give the AI more tools. Add one with the command from its documentation:

```
/mcp add files npx -y @modelcontextprotocol/server-filesystem .
/mcp add docs https://example.com/mcp
```

`/mcp` lists servers and their tools, `/mcp remove files` removes one. Every tool call shows what will be sent and asks first. Press `a` to always trust that one tool, and `/mcp untrust files read_file` to undo that. `/auto` does not cover plug-in tools.

Servers and their keys are in `mcp.json` in your user folder. You can write `${MY_TOKEN}` there to take a key from an environment variable:

```
{"mcpServers": {"github": {"command": "...", "args": [], "env": {"GITHUB_TOKEN": "${MY_TOKEN}"}}}}
```

A server is a program that runs on your computer with your permissions, so only add ones you trust. A project cannot add servers. Each tool also makes every request a bit longer, which small local models handle badly. MCP needs Python 3.11 or newer.

## Reading web pages

The AI can open a web page as text, for example documentation you link to. It asks once for each site per session, shows every address it opens, and cannot reach your own computer or local network. It cannot search the web. `ETCODE_WEB=0` turns this off.

## Skills

A skill is a saved prompt you run with a slash. Type what you want after the name and it goes where `$ARGS` appears:

| Skill | What it does |
|---|---|
| `/review` | reviews your uncommitted changes (bugs, risks, missing tests) without editing |
| `/explain [file or topic]` | explains the project, a file or a function |
| `/fix <problem>` | finds and fixes a problem with the smallest change, then checks it |
| `/test [what]` | writes or updates tests and runs them |
| `/commit` | drafts a commit message from your changes (it does not commit) |
| `/plan <task>` | plans a task and lists the files it would touch, without changing anything |

Make your own with `/skills new deploy`. This creates `.etcode/skills/deploy.md` in the project (commit it to share it with your team). Put skills in your user folder under `skills` to have them in every project. A file looks like this:

```
---
description: Check the release notes
---
Read CHANGELOG.md and tell me what is missing for version $ARGS.
```

Project skills override global ones, which override built-in ones. A skill cannot replace a built-in command like `/help`. Skills are instructions to the AI, so only use skill files you trust, especially ones that came with someone else's repository. The AI itself cannot edit the skills folder.

## Effort

`/effort low|medium|high` sets how much the AI thinks before answering: higher is slower and more careful. `/effort default` lets the model decide, and `ETCODE_EFFORT` sets a starting level. It works with Gemini and OpenAI models that support thinking and is ignored by others. Claude is not supported yet.

## Etcode knows your project

With every message, the AI gets a short map of the project: the start of the README, languages, dependencies, commands from `package.json` or the Makefile, and what the main files define. It can go straight to the right file instead of exploring first. The map is updated every turn and is part of what your AI provider receives, using up to about 1,700 tokens per request (less for local models). Secret files are left out. Type `/map` to see it, or set `ETCODE_PROJECT_MAP=0` to turn it off.

The map says what is where. For rules and habits, such as how you like code written, add an `ETCODE.md`:

## Project instructions (ETCODE.md)

Put a file called `ETCODE.md` in a project folder and Etcode reads it on every request: how to build and test, coding style, files never to touch. Run `/init` and the AI writes a first version for you (you approve it like any file). A global `ETCODE.md` in your user folder (`%APPDATA%\etcode` on Windows, `~/.config/etcode` elsewhere) applies to every project. Only keep instructions you trust in these files, and be careful with an `ETCODE.md` that came from someone else's repository.

## Replies, tokens and cost

Replies appear as they are written. After each one you see the tokens used and, when the model has a known price, an estimate at list price, for this turn and for the session. `~` marks numbers the provider did not report and Etcode estimated. Free plans are not billed, so treat the cost as what the same use would cost on a paid plan.

## Saving conversations

Every reply is autosaved, so `etcode --continue` resumes where you stopped. `/save name` and `/load name` keep named conversations. Files live in your user folder (`sessions`), readable only by you, and contain everything in the conversation, including anything you pasted. `/clear` also deletes the autosave. Turn autosave off with `ETCODE_AUTOSAVE=0`.

## When the AI hits a rate limit

If a provider's limit is reached, Etcode offers to carry on with another provider that has a key. Set `ETCODE_AUTO_FALLBACK=1` to switch without asking.

## How file changes work

The AI can list, search, read, create, edit, and delete files. Every write, edit, and delete shows a diff and waits for you: `y` applies, `n` skips (you can tell the AI what to do instead), `a` applies this and all later changes.

- The AI can only reach files inside the folder where you started Etcode. `..` and symlinks pointing outside are blocked.
- `.env`, `*.pem`, `*.key`, `api.json`, SSH keys, `.git`, and `.etcode` are blocked, so secrets are never sent to a provider.
- The original of every changed file is copied to `.etcode/backups/` in that folder, and `/undo` restores it. Add `.etcode/backups/` to the project's `.gitignore` (but keep `.etcode/skills/` if you want to share skills).
- Writes are atomic and keep your line endings (LF or CRLF).

## Going back

`/rewind` shows the messages you sent. Pick one, and the chat goes back to just before it; if files were changed since, you choose whether they go back too. Your message returns to the input box, so you can change it and try again.

A file that you or a command changed after the AI's last edit is left alone, and Etcode tells you so. What commands did is not undone. `/rewind`, `/diff` and `/undo` know about changes the AI made with its file tools or `/apply` since you started Etcode in this folder, not about files changed by commands.

## Commands the AI runs

The AI can run shell commands (tests, builds, git) with a `run_command` tool. Every command is shown and needs your `y`. `/auto` only covers file edits, never commands.

A short list of read-only commands runs without asking and is shown with a note: `git status`, `log`, `diff`, `show`, `ls-files`, `branch` (listing only), `ls`/`dir` inside the folder, and `--version` checks. Anything with pipes, redirects, quotes, variables or paths outside the folder still asks. Set `ETCODE_SAFE_COMMANDS=0` to be asked every time. Running git in a repository you do not trust can run helpers that repository configures, so turn this off there.

Commands are **not sandboxed**: once you approve one, it can do anything you can do in that terminal. Read it before you press `y`. Each command runs in a fresh shell in the workspace folder, with a time limit (60 seconds by default, 10 minutes at most), and long output is cut.

## Rate limits

Etcode makes one request to the AI per step. Free plans allow few requests per minute (Gemini's free tier: 5), so a task that reads several files can hit the limit. Etcode waits for the time the provider asks for and retries. When the error states a per-minute limit, it learns the number and paces itself just below it for the rest of the session, so the limit stops coming back. The message says whether you hit the per-minute or the daily limit; daily limits do not clear by waiting, so Etcode offers another provider instead. To avoid hitting it at all, set a pace:

```
setx ETCODE_REQUESTS_PER_MINUTE 4        (Windows, then open a new terminal)
export ETCODE_REQUESTS_PER_MINUTE=4      (macOS / Linux)
```

If a message fails, press the up arrow to bring it back. Daily limits and unpaid quotas are not retried, because waiting will not help; switch AI with `/provider` or turn on billing.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ETCODE_MODEL_OPENAI` / `_GEMINI` / `_CLAUDE` / `_OLLAMA` | see `etcode/config.py` | model names in LiteLLM format, like `anthropic/claude-sonnet-5-5` |
| `ETCODE_MAX_CONTEXT_TOKENS` | 120000 | oldest turns are dropped past this size |
| `ETCODE_OLLAMA_CONTEXT` | 16384 | the same for local models, and what Etcode asks Ollama for; `0` leaves it to Ollama |
| `ETCODE_TIMEOUT` | 120 | seconds to wait for a reply |
| `ETCODE_MAX_STEPS` | 25 | requests the AI may make in one turn |
| `ETCODE_REQUESTS_PER_MINUTE` | 0 (off) | space requests out to stay under a provider limit |
| `ETCODE_KEY_FILE` | user folder | where keys are saved |
| `ETCODE_EFFORT` | unset | starting effort: `low`, `medium` or `high` |
| `ETCODE_WEB` | on | `0` stops the AI from opening web pages |
| `ETCODE_PROJECT_MAP` | on | `0` stops sending the project map |
| `ETCODE_SUBAGENTS` | on | `0` turns subagents off |
| `ETCODE_SUBAGENT_MAX_STEPS` | 12 | requests one subagent may make |
| `ETCODE_OLLAMA_API_BASE` | `http://localhost:11434` | where Ollama runs |
| `ETCODE_LIVE_INPUT` | on | `0` hides the input box while the AI works |
| `ETCODE_STREAM` | on | `0` shows replies only when complete |
| `ETCODE_AUTO_FALLBACK` | off | `1` switches AI on a rate limit without asking |
| `ETCODE_SAFE_COMMANDS` | on | `0` asks before every command |
| `ETCODE_AUTOSAVE` | on | `0` stops saving conversations |

## Develop

```
git clone https://github.com/JohanLiebert363/etcode
cd etcode
pip install -e .
python -m unittest discover -s tests -v
```
