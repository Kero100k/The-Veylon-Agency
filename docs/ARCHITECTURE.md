# Architecture

Kero Agents is a team of small, single-purpose agents. A manager is the only agent that talks to the user, and all work between agents passes through it.

## Principles

1. **Star topology.** The manager sits in the middle. Specialists never talk to the user or to each other. They have no server, no open port and no tool for calling other agents.
2. **One job per agent.** Each agent has its own prompt, only the tools it needs, and its own memory and logs.
3. **Untrusted content never becomes an action by itself.** Text from the web is treated as data. The manager asks the user before web content is turned into a task for an agent that can run code or change files.
4. **Rules are code, judgement is a model.** Permissions, limits, source checking and monitoring are deterministic code, because small models skip instructions. Models are used where judgement is needed. The core agent loop has two hooks for this: `opening_calls` (a plan that runs tools in code before the model answers, one step at a time, able to look at earlier results) and `finalize` (a check on the final answer). The researcher uses them to search, read the best-matching result (trying the next best if a page fails) and verify its sources.
5. **Cooperation means manager-run workflows.** When agents need to work together (for example, coder then critic), the manager runs the steps, passes the results along and enforces step, time and revision limits.

## Agents

| Agent | Responsibility | Uses a model? | Tools | Status |
|---|---|---|---|---|
| Manager | Central coordinator: task delegation, agent communication, logs, long-term memory. The only user-facing agent | Yes | `delegate`, memory | Planned |
| Coder | Coding, debugging, troubleshooting, testing, optimization, software design, technical execution | Yes | Sandboxed code runner, workspace files, test runner | Ready (v1) |
| Planner | Overall strategy, task breakdowns, milestones, priorities | Yes | None (reasoning only) | Planned |
| Researcher | Research, fact-checking, information gathering, source verification, analysis | Yes | `search`, `fetch`, `wiki` | Ready |
| Critic | Challenges assumptions, finds weaknesses, reviews decisions, evaluates other agents' work | Yes | None (reads results passed to it) | Planned |
| Security Auditor | Security reviews, vulnerability detection, permission checks, risk assessment | Partly | Permission table and static analysis (code); model review optional | Planned |
| Observer | Monitors agent activity, system health, performance, failures and task progress | No (plain code) | Delegation logs, timings, errors, system stats | Planned |
| Teacher | Explains concepts, teaches technical subjects, builds learning paths, adapts to the learner | Yes | Learner notes; facts come from the researcher via the manager | Planned |

## How the manager enforces the rules

- A specialist is only reachable through `delegate(agent, task)`, which belongs to the manager. Direct command-line access exists for development only and will require a `--dev` flag once the manager exists.
- Every delegation is written to one log: who was asked, what, how long it took and what came back. The Observer reads this log, and it later becomes training data for a router.
- A permission table lists which agent may use which tools. Risky actions need the user's confirmation (today the coder asks before every run; the manager will take over that prompt).
- Long-term memory belongs to the manager. Specialists get only the notes the manager passes to them.

## Example workflows

All of these are run by the manager.

- **Question:** manager, researcher, manager answers with sources.
- **Code task:** manager, planner (if multi-step), coder, security auditor, critic, manager confirms with the user, then the change is applied. Revision loops are capped at two rounds.
- **Learning request:** manager, teacher, researcher (for facts), teacher, manager.
- **Simple request:** the manager answers directly, with no delegation.

## Build order

Roles that change results most come first. Roles that need a strong model to be useful come last.

1. **Researcher** (done), **Coder**, then **Manager** with `delegate`, the delegation log, the permission table and Kero's imported memory.
2. **Observer** (plain code), the policy part of **Security Auditor** (plain code), **Planner**, **Teacher**.
3. **Critic**, model-based security review, and multi-agent workflows.

## Limits of this hardware

- With 4 GB of VRAM, all agents share one local model by default, so there is no swapping cost. A different model for one agent (for example a code model) costs a few seconds to load.
- Every extra agent call costs time on a local model, so a five-agent workflow can take minutes. Simple requests should skip it.
- A 3B to 4B model gives shallow reviews. The Critic and a model-based Security Auditor will be weaker than their names suggest until a stronger brain is available, and mistakes can compound across agents.
