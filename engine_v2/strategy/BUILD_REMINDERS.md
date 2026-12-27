# Trading Build Reminders — the standing rules for the strategy / trade build (Week 9 Part 2 onward)

> **Canonical.** The user's reminders for the whole trade-execution build (Week 9 Part 2 → Week 10 → live), given
> 2026-11-09 before the strategy thesis. Read at the start of every Part 2+ session. The user: "I may have more key
> reminders in the future" — a new reminder is appended here (verbatim + date), never filed elsewhere. Sibling: the
> living strategy thesis `STRATEGY_THESIS.md` (this folder; created when the user pastes it).

## The framing (the user, verbatim, 2026-11-09)

> "We now finally enter the part where we start talking about actually executing trades, which is one of the most
> important parts of our engine. Everything we've built so far enabled us to get here. Our MS analysis will provide us
> with the tools, signals, and indicators necessary to make decisions around where & when to enter/exit, what inputs
> are necessary to execute a trade, and how to update a trade after entry."
>
> "What I will present next is my summarized Strategy Doc or Thesis. I will speak plainly in terms of the strategy /
> strategies I want to execute. What I [want] from you is your technical expertise to help translate these strategies
> into structured processes, flows, and decisions in code. You are the expert here, and you need to tell me what's the
> best practices & ways to execute my vision into an efficient and accurate engine with necessary safeguards. The
> strategy will show you how we translate the signals we built from the market structure into action, and you need to
> translate that into this engine. The entirety of the strategy that I'm about to explain will be extensive, intricate,
> and dynamic. It is also your job to help break it down to smaller chunks, modules, and milestones so we can create a
> structured plan to tackle and focus on each in detail. Within each piece of the build, there will also be baseline /
> simpler aspects, and potential add-ons later that greatly increase the complexity (e.g., discretionary components)."

## The reminders (verbatim, 2026-11-09) — each followed by how it is applied

**1. Trading-engine expertise; challenge, don't just accept.**
> "In addition to the usual technical expert & engineering role, you should also now be a trading engine expert. I
> won't go too much into the basics of trading (e.g. orders, portfolio, take profit, stop loss, etc.). With time and
> research I'm sure you would be even more of an expert than me. Therefore, I would simply assume most of the common
> trading terminology I use you are able to deduce. If there are misunderstandings or ambiguity, or in certain cases
> where my usages are incorrect, please be sure to clarify with me and don't just take everything I say for granted.
> Any lack in understanding or knowledge I have on a subject needs to be called out and explained. Furthermore, I would
> assume there is some existing knowledge and research out there around best practices in building a trading engine /
> algo that set/process orders, update portfolio, enable backtesting, etc. We should apply those learnings where
> relevant, but also be sure to double check with me on those."

*Applied as:* a term used loosely or incorrectly is flagged in the reply where it appears, with the standard meaning
and the proposed engine term; agreed terms go into the thesis doc's glossary (one meaning per name — GLOSSARY "Naming
Standard" style). An industry best practice is proposed with its source / rationale and marked "to confirm" until the
user agrees — never adopted silently.

**2. Document continuously; resolve every gap or contradiction.**
> "It is important we document continuously and update our memory as we discuss. If there are any parts of this
> strategy you do not understand or references that you cannot find in past documentation or are contradictory to past
> documentation, we should make sure all those are resolved and documentations updated."

*Applied as:* the standing documentation-cadence rule (`memory/feedback_continuous_documentation.md`) applied to the
thesis: every unclear / unfound / contradictory point gets a numbered line in the thesis doc's open-questions list
the moment it is found, and is closed by editing the thesis text in place (+ the older doc it contradicted).

**3. Discretionary components: define them, research them, make them testable.**
> "There are parts of the strategy that will be complex and involve discretionary components. Those aspects I'll
> especially need your expertise in helping to define and building into the engine. I'll need help with researching
> best practices around these portions and how experts would handle them. Down the line we will also need ways to
> repeatedly test how these discretionary components lead to certain decisions and the justification."

*Applied as:* a discretionary judgement becomes an explicit, named, versioned rule (or a score with named inputs and
a threshold); every decision it takes records its inputs and the reason in the decision's provenance (PROJECT_PRINCIPLES
§1 / §2: TradeIntent → provenance), so a replay can show why, and a test can pin a known case.

**4. The simple examples hide many variations — map scenarios and stress tests.**
> "The explanation I will provide will keep to the most basic and simplest to understand variants / examples of the
> strategies. In reality, there are countless variations possible depending on price structure and candle patterns.
> When we layer in multiple signals, the complexities may increase exponentially, and certain rules and conditions may
> result in conflicts or not make sense. In these cases, these rules need to be very nuanced, detailed, and specific
> to ensure we capture all potential exceptions. We need to be extensive in mapping out different scenarios and stress
> tests that may cause issues and problems for our strategy or how it's built. Things will get even more complex when
> multiple signals also have their own discretionary component."

*Applied as:* each rule's spec carries a scenario table (the plain case, the edge cases, the conflicts with other
rules and which rule wins), each case backed by a real candle table from a window when one exists
(`memory/feedback_decisions_need_concrete_examples.md`); the conflicts become explicit precedence, not code order.

**5. Build for Week 10's backtesting.**
> "As we build our engine(s), it is important to keep in mind what lies ahead in Week 10 which will be further
> exploration & optimization of our strategy. Week 10 we will put our assumptions to the test when we build a rigorous
> backtesting engine. Therefore, everything we discuss and do here would have downstream impact and should take into
> consideration how it would aid Week 10."

**6. Every assumption is a hypothesis to backtest.**
> "This is similar to 5, but worth a separate bullet itself: Approach all discussions around assumptions, theories,
> hypothesis, etc. with the mindset of how can we backtest this down the line to see whether this is true? Here in
> Week 9 you will hear the thesis behind the strategy and why I believe it would succeed. There are multiple
> theoretical pieces we will cover on why certain signals or structure elements are strong and indicate high win rate
> trades. Whether they are indeed strong signals will need extensive data & testing to confirm."

*Applied as (5 + 6):* each thesis claim is written down as a testable hypothesis — the claim, the measurement that
would confirm or refute it, the baseline it is compared against; every rule threshold is a named parameter (not a
literal), so Week 10 can vary it; decisions are emitted as events with their inputs (the backtester attributes
results to rules); a decision reads only what is knowable at its candle (no look-ahead — the existing knowability
rules, e.g. LANDMINES "A Range Back-fill's Look-ahead Is Undone", IMBALANCE_FILL_SEMANTICS "Knowability — the c3 rule").

**7. Accuracy AND efficiency.**
> "Also related to 5, we also need to prioritize both accuracy (everything works as intended, exception handling,
> minimize bugs & future debugging, etc.) and efficiency (reasonable runtime of replay & all processes). Efficiency
> becomes an important aspect when we get to optimization, where we need to run much longer data windows and a vast
> number of variants. Without efficient implementation, the runtime could grow exponentially later on."

*Applied as:* the trade layer reads the market-structure outputs and never changes them, so a variant of a trade rule
re-runs only the trade layer on the saved structure outputs, not the 75–105 s replay; a parameter that changes the
structure itself (e.g. a proximity distance) is marked as such, because each of its variants needs a full replay.

**8. Simple first, then layer on.**
> "We should always try to start with simple pieces first then layer on additional complexities / use those smaller
> pieces to build more complex things. That way we ensure the foundational work is done correctly and provide
> flexibility down the line. Therefore, if in certain areas you feel like my specs are getting too complex, you should
> let me know so we can potentially move on to other things before making the engine more complex. Generally, if the
> strategy works, the simple version should already give a good indication. The additional complexities would simply
> help further optimize."

*Applied as:* each module ships a baseline variant first; an add-on lands behind a named switch, measured against
the baseline (the one-cause-per-`/compare` rule); a spec that grows past what the baseline needs is flagged to the
user before it is built.

**9. In-house trade model first, OANDA-translatable later; no margin / lot sizes yet.**
> "In line with the theme of starting with simple, our initial engine/infra will be more or less purely "in-house",
> where we define what trades, orders, stop loss, returns etc. mean. In the long run, we will use Oanda's API / system
> to perform actual trades, which will have their own constructs of these things. We should be flexible enough that we
> can integrate/translate what we built in-house with Oanda. Furthermore, I will also start by staying away from
> things such as margin, lot sizes, etc. until we get to the real live trading engine using Oanda since we don't need
> to account for those in our in-house build just yet."

*Applied as:* the in-house order / trade objects are modelled on the constructs OANDA's v20 API uses (an order with
an attached stop-loss / take-profit, a trade, a position), so a later adapter maps them one-to-one; results are
measured in pips and in R (multiples of the trade's initial risk) until sizing is in scope.

**10. Week 9 can pause to revisit earlier topics.**
> "We should remain flexible that if needed, we are able to pause Week 9 work to revisit previous topics that require
> adjustments and editing before moving forward with Week 9."

*Applied as:* a needed change to the structure layer found during the trade build is raised with the user, then
done as its own plan with its own `/compare` before the trade work continues on it (never folded into a trade
landing).

## Addendum 2026-12-19 — show, don't tell (the user, verbatim)

Said while revisiting the first baseline question:

> "I've come to realize the importance and the need for the integrated visualization system / engine that mimics live
> trading scenarios & environment as we now build and validate our strategy engines. Your worked examples, and all
> examples you've provided thus far in the past to demonstrate the build, ask for clarification, and make decisions on
> the specs have been done more through "telling" rather than "showing". Specifically, you would point to the specific
> idx & describe the scenarios to verify certain patterns and questions based on the chart outputs. I would then
> proceed to review the charts on your specific examples then provide feedback, inputs, changes, and fixes. I've come
> to realize that this workflow may not be optimized and become a bottleneck in the upcoming phases of our build where
> we may dig into a large number of different scenarios and edge cases to ensure that the strategy is implemented
> correctly. Going forward, my preference would be that: Rather you telling me from the data idxs and areas of the
> charts to review for specific examples and instances, Instead you "show" me what would happen the way you have been
> describing it as if we were in a live trading environment as each tick data becomes available and chart elements
> interact. Now that I've provided my overall strategy with the thesis doc, I think in order for me to fully build,
> validate, and evaluate the strategies along with their intricate nuances, I need this more advanced visualization
> system / engine that mimics the live trading environment to accompany me in the build. As we move through each TF
> unit, whenever price data becomes available at each tick, the new candle information, patterns, market structures &
> elements should be calculated, appear, become active or live, and end or become inactive in real time at the passing
> of each TF unit of the TF window / chart we are viewing and operating in. In my mind, this should look maybe like
> something similar to TradingView where depending on the TF we are operating in, each new candle can / would appear as
> the time unit passes based on the TF we are in. The various structure & elements logic would run in sync as well:,
> e.g. pattern recognition & confirmation, market structure, zone triggers & activation, etc. As we implement the
> strategy, each time we come across an example, it would be much easier for me if I can "see" visually what would
> happen in real time to help me determine whether I'm answering specific questions correctly, whether the right logic
> is being implement, and the correct build decisions are being made. I think this is essential before we traverse
> across the thesis doc and make build decisions and answer baseline questions."

*Applied as:* every example from here on is SHOWN as it would unfold live — candle by candle, each element appearing,
activating and ending at the moment the engine knows it — not described by candle index. The replay viewer that does
this is built before the baseline questions continue (its plan: SYLLABUS Week 9 Part 2 once agreed). A table of
numbers may accompany a replay; it no longer replaces one.

## Addendum 2026-12-19 (2) — the guided replay and the case library (the user, verbatim, reviewing the replay viewer prototype)

> "This is a great prototype and exactly what I'm looking for. Feedback on the walkthrough that you provided and our
> future process & workflow:
>
> You should provide specifics on the parameters and options needed to be selected and what I as the end user and
> validator need to do.
>
> The default replay speed should be conservatively slow such that I can digest and read through comments as they come
> up.
>
> Any commentary you provide, such as: "xyz appears, nine hours later, even though both are drawn back..." should be
> presented to me in a live scenario after I start the replay as they happen on the screen so that I know exactly where
> and when to reference that information.
>
> Using this tool going forward whenever you have an example or scenario where we want to discuss relevant aspects of
> the build, it should be presented via a replay process where as you demonstrate your points via realtime tick data,
> relevant questions and feedback related to specific windows & idx appear directly in sync. I would then be able to
> choose to pause, review, rewind, and resume, if I choose to dig deeper, provide additional input. From an interface
> perspective, your questions / comments / clarifications should also be presented directly on the replay at relevant
> idx & triggers that demonstrate the question/note you are trying to ask or make a comment on. Then, I can also
> directly provide feedback to you to document and save across our decisions along with examples in our systems and
> project files, or even add any additional notes and comments that are important.
>
> This is the kind of tool I have in mind that would help me iterate, visualize, and build this strategy. Something
> that allows for seamless flow across multiple sessions, where we can address cases & problems visually and
> intuitively where I can provide input / feedback to what you showed to me directly; and then you can use those
> inputs / feedback I provide, to alter certain logic and allow me to see the difference visually in terms of what
> would have happened in live scenario.
>
> This can then also be easily referenced for knowledge going forward for purposes of gotchas, landmines, edge cases,
> when we discuss different scenarios and outputs. This would thus allow us to document a massive library of decision
> points, examples, edge cases across a multitude of different currency pairs, and timeframes that down the line would
> enable us to to optimize the engine.
>
> Can you see the engine / structure / system I'm picturing in my mind? Something massive that would allow us to speed
> up development and build something much larger in scale that we would then leverage to fine tune the strategy and
> test different scenarios, and then run countless outputs to optimize different parameters and nuances of the
> strategy.
>
> An example use case: let's say we are discussing zone strengths, which will depend on various different patterns and
> factors. One of these would be say strength of imbalance demonstrated by size of the gap. The tool should be able to
> lock in on windows where relevant imbalance patterns / examples are demonstrated along with the zones they are
> referencing. I can then provide commentary / feedback / documentation around examples & confirm on zone strength
> amongst other factors, etc.
>
> This is my train of thought. What are your thoughts around this and this tool? Is this something achievable? Do you
> think it will enable us to successfully, build, validate, scale and test our strategies?
>
> Think about how you would proceed across multiple sessions and let me know if we should start a new one."

*Applied as:* (a) at once, no build needed — every walkthrough states the exact chart settings and the steps the
user takes; the viewer's default speed is 16 steps / s (the user 2026-12-24; was a slow 1 / s), every note pausing the replay; a comment is placed at the moment it
refers to, not in a text beforehand. (b) The system the user describes — scenarios with cues and questions on the
chart, the user's feedback saved with its moment into the project files, a case library across sessions / pairs /
TFs, logic changes replayed as a visual before / after, finders that lock onto every window showing a pattern — is
planned in `plans/PLAN_Y_replay_viewer.md` §6 (AGREED by the user 2026-12-20, with two additions; stage 1b — the
guided scenarios + feedback — §7).

## Addendum 2026-12-23 — viewer changes vs engine changes (the user, verbatim, closing the stage-1b review)

> "Lastly, a general note:
>
> Currently as we are continuing to build the visualization tool, the changes we are making right now does not alter
> any of the underlying strategy & analysis logic along with the data, events, structures, and loggings that are
> logged.
>
> But when we use this tool down the line to make changes to the underlying engine, it should reflect across all
> downstream outputs, including the existing charts. It doesn’t mean that every change coming from the viz will
> require this, specifically ones that simply change how we visualize the data and nothing underlying. This way we also
> maintain our existing workflow with compare to ensure all changes are captured and we are comparing the correct
> outputs that matter."

*Applied as:* a change asked for through the viewer is first classed. VIEW-ONLY — how the data is shown (the viewer's
page, its tape builder, the casebook): no engine output moves, no `/compare`. ENGINE — the strategy / analysis logic,
the data, events, structures or logs: made in the engine, never patched into the viewer, so it reaches every
downstream output (the CSVs, the Plotly charts, the replay's tape) and goes through `/compare` vs the latest save and
`/commit-save`, as every engine change does. The viewer only ever reads a run's outputs. Every stage-1c item is
view-only (`plans/PLAN_Y_replay_viewer.md` §8.2), except one possible engine-event fallback named there.

## Addendum 2026-12-27 — session focus, speed vs accuracy, cases beyond the window (the user, verbatim)

The full text, unedited: `engine_v2/strategy/inputs/requests_20261227_viewer_and_workflow.md` (items 7–9; items 1–6, the viewer requests, are `plans/PLAN_Y_replay_viewer.md` §11).

**Session focus (their item 7: "Note this I think we should do immediately").**

> "You should always actively assess if certain added requests, feedback, questions, specs, notes, investigations,
> etc. coming from me should be addressed in the current session or noted and addressed in later sessions. The reason
> is we don’t want to use up unnecessary context during the session and have too many compactions that may result in
> certain details & nuances getting lost. Each session should be focused on specific things rather than getting
> sidetracked. However, if in certain cases something off track should be addressed immediately because addressing it
> later would take much more effort, then we should still address it. If my added asks are too vague for you to
> determine, ask additional follow ups … Otherwise if we can and should defer it to preserve context, I need to know;
> so always speak up."

> "When you think a session should end and we should start a new session, you should automatically let me know, then
> double check to wrap up any remaining outstanding items & loose ends in the current session, then provide the
> handoff prompt for the next session to seamlessly transition. The handoff prompt going forward, will be the
> delineation between a session’s start and end. It will be the last output you provide after ensuring you’ve done
> everything you needed to do before ending the session. It will also be the first input I give in the next new
> session."

How it is applied (the root `CLAUDE.md` "Session focus"): every added ask gets a one-line triage SAID to the user —
now (cheap, or costlier later), or filed for a named later session; plans and handoff prompts are sized so a session
needs few or no compactions, split into more sessions when in doubt; Claude calls the session end, wraps up, and the
handoff prompt is the LAST output — never attached to a mid-session status message.

**Speed vs accuracy (their item 8).**

> "A priority obviously is still to ensure everything is implemented correctly with no bugs, the logic is accurate and
> works as intended, and we account for a wide range of extremes & exceptions. However, at the same time we need to
> also account for development speed. … I have noticed recently that we’ve been slower at moving from one topic to the
> next. … are there certain tasks/things that can be skipped? … Other than trimming / simplifying / skipping parts of
> the workflow, are there other things we can add to speed it up (ie more agents? More things in parallel?)? I’m
> typically using at most 40% of my total Max plan weekly limit, so I have a lot of room to spare if needed. … At the
> end of the day, it is a delicate balance because the top priority of course is still accuracy. I leave it to you to
> decide the best way to optimize our processes and workflows to balance accuracy & speed, but you can always raise it
> up / ask me if you are not sure how to proceed".

Claude's proposals, 2026-12-27 — each takes effect only where marked DECIDED (the user's answer is recorded here):

1. *Less text loaded into every session* (fewer compactions): move the `/compare` skill's per-save history
   (its "Key Files to Compare" section, about 740 of the skill's 1,410 lines, reloaded in full at every comparison) to a reference file beside it, and cut
   `engine_v2/CLAUDE.md`'s status paragraph to a few lines + a pointer to the memory status file. — PROPOSED.
2. *Mutation runs, targeted first*: a mutant runs against the test files that cover its source file; the full
   suite only for a mutant that survives that. Today every mutant runs the full suite (198 mutants across the
   S0, S8 and S9 files in this session). The saving is to be measured on one file first; a mutant the targeted
   run kills is killed, so no kill is lost. — PROPOSED (a tool change, no rule change).
3. *A rule corner with 0 real cases on five windows*: Claude builds its recommended reading, records it in the
   spec and tells the user in one line; they can overturn it any time. Today each such corner is a viewer case, a
   question and a wait (three in the S8 review). A corner WITH real cases is still shown and asked. — PROPOSED,
   the user's call.
4. *Questions in one batch per landing*: one case with all of a landing's questions, asked once. — PROPOSED.
5. *Long checks in the background* (the hourly check, five-window measures, mutation runs) while the next step is
   measured; only the comparison and the save stay in sequence. Partly done already. — Claude's own practice.
6. *Sub-agents for mechanical verification* (reading a mutation log, a five-window table diff, a browser check):
   their output stays out of the main session's context, so the session compacts less; the user has budget to
   spare. This widens the token rule ("multi-agent only for plan / landing reviews and measured audits"). —
   PROPOSED, the user's call.
7. *One landing per session*, a viewer / chart review at its end; view-only viewer work on the default model. —
   Claude's own practice from 2026-12-27.
8. *Replay time*: chart rendering is about 70 % of a replay (107 of 148 s); a replay that skips the charts would
   serve every intermediate measure — the charts are needed only on the run that is compared and saved. To
   measure before proposing. Also: the repo lives inside OneDrive, whose sync is the known source of the replay's
   run-to-run variance (65 s vs 104 s for the same code) — pausing sync during a session, or moving the repo out
   (git is its backup), and a Defender exclusion for the repo and the Python environment. — the user's machine.
   The machine (the user 2026-12-27: ROG Flow Z13 GZ302EA; read from it the same day): Ryzen AI Max+ 395, 16 cores /
   32 threads, about 60 GB of memory, Windows power plan "Balanced", on mains. Hardware is not the limit: the
   parallel suite uses 20 of the 32 threads, a replay is single-threaded. Settings worth trying, each to be
   measured on one replay + one suite run before it is kept: Armoury Crate's Turbo / Performance mode while plugged
   in, Windows power mode "Best performance", and the OneDrive / Defender items above.

On their side (their Ex 1): sending specs while Claude works is fine and does not throw it off IF the message says
what it is for — "file this for later" is filed in one step and costs little; an off-topic spec that must be
ANALYSED now costs context and should wait for a session of its own (item 7's triage). Not advisable in the middle
of a comparison or a save. What speeds the build most on their side: answers in one batch, and an early "decide it
yourself" on corners that have no real cases.

**Cases beyond the window (their item 9, a reminder — "you have already started doing which is great").** Filed as
`plans/PLAN_Y_replay_viewer.md` §11.7: an example outside the reference window is shown in the viewer (another
window's tape or made-up candles), not described.

## The living strategy thesis (the user, 2026-11-09)

> "Let's ensure we maintain a living & updated copy of this that is always updated and can be referenced by the
> build. This will be one of the most important docs we create and maintain."

The user expects the first version to contain mistakes ("places where I misremembered things, or wrote conflicting
ideas, or miscounted things"), deliberately vague parts ("to dive into more details when we get there") and later
additions. Home: `STRATEGY_THESIS.md` (this folder) — the living version, corrected in place; the user's original
paste kept verbatim and unedited beside it (`inputs/`), so every correction stays traceable to what was first said.
