# CLAUDE.md — repo root

**Project context lives in [`engine_v2/CLAUDE.md`](engine_v2/CLAUDE.md)** — current status, hot
paths, the LOCKED pipeline order, guardrails, debug checklist. Read it first. Also at this root:
`PROJECT_PRINCIPLES.md` (non-negotiables), `README.md`, `WEEKLY_DEFINITION_OF_DONE.md`, and
`IDEA_PARKING_LOT.md` — the ONE canonical register of every deferred / parked / planned-but-unbuilt item (a new
deferral gets a line there + its detail in the owning doc).

This file exists so the rule below is in context from the first turn: it is the root `CLAUDE.md`
that loads at startup, whereas `engine_v2/CLAUDE.md` is nested and may not be.

## Session start — every session (standing rule, 2026-12-23)

Before any other work:

1. **Start the replay viewer server.** The user (2026-12-23):

   > "As far as viewer server, can you make sure that you start it each time we begin a new session. We can either
   > always include it in the handoff prompt or alternatively make a note in documentation somewhere that will always be
   > referenced to make sure the viewer is always started in each session."

   Check first: `curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8765/` — `200` = already running (the
   user's own terminal or another open session): don't start a second one (the port refuses it), say so. Otherwise
   start it as a background task from the repo root — `python -m engine_v2.replay_viewer.serve` — confirm `200`, and
   give the user http://127.0.0.1:8765/ in the first reply. It stops when the session ends; after a change under
   `engine_v2/replay_viewer/`, stop that task and start it again so the page serves the new code. The viewer:
   `engine_v2/plans/PLAN_Y_replay_viewer.md`.
2. **Drain `memory/_INBOX.md`** if it is non-empty (the rule below).
3. **`python -m engine_v2.replay_viewer.casebook status`** — file every unfiled entry of the user's replay feedback
   first (PLAN_Y §7.7).
4. **Models: always the latest** (the user, 2026-12-23) — the default model (the latest Opus) at `xhigh`; the
   escalation model (the most capable available) where a plan marks it. The current versions live in ONE place,
   memory `feedback_token_budget.md` point 8; if the session runs an older model than that, say so.

## Session focus (standing rule, 2026-12-27)

The user (2026-12-27; full text `engine_v2/strategy/inputs/requests_20261227_viewer_and_workflow.md`, item 7):

> "You should always actively assess if certain added requests, feedback, questions, specs, notes, investigations,
> etc. coming from me should be addressed in the current session or noted and addressed in later sessions. … Each
> session should be focused on specific things rather than getting sidetracked. … Otherwise if we can and should
> defer it to preserve context, I need to know; so always speak up."

1. **Triage every added ask, out loud.** One line to the user: done now (cheap, or much costlier later), or filed
   for a named later session (where it is filed). Too vague to triage → ask.
2. **Plan for few compactions.** A session = one focused piece of work; when a plan or a handoff prompt would need
   more than that, split it into more sessions.
3. **Claude calls the session end.** Say so, wrap up every loose end, then give the handoff prompt as the LAST
   output — it is the line between two sessions and the first input of the next. Never attach one to a status
   message in the middle of a session.

Detail + the speed-vs-accuracy proposals: `engine_v2/strategy/BUILD_REMINDERS.md` "Addendum 2026-12-27".

## Documentation cadence (standing rule, 2026-09-22)

Capture learnings **as they happen**, not in one sweep at the end of the session — an end-of-session
pass flattens the early, most carefully-reasoned discussions. Write the nuance down the moment it is
said (verbatim + why it matters), then **file and reconcile at every checkpoint**: after each landed
change, at each `/compare` pause, and at `/commit-save`.

Frequent writes make *reconciling* the risk, not omission: **edit existing entries in place** rather
than appending a contradicting one, keep one canonical home per fact (everything else cross-links),
and move code + spec + skill values + memory in the **same commit**. Unresolved items go one line into
the durable `memory/_INBOX.md` — **if it is non-empty at a cold start, drain it before new work.**

Full rule, trigger list and routing table: `memory/feedback_continuous_documentation.md` (loaded every
session via `MEMORY.md`). Procedure: the `/remember` skill's "Continuous mode".
