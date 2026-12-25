// PLAN_Y stage 1b — the end-to-end check (PLAN_Y §7.10); 1c: the third demo, the new boxes, the shared browser part moved
// to e2e_browser.mjs (its temp casebook leaves the user's saved answers out: they answered the demo questions).
// Drives the page like the user would — plays, stops at the cues, answers a question (types with real key events,
// attaches a zone with a real chart click, Submit), adds a note (key N), the inbox, the read-only page — then reads
// the COPY's feedback.jsonl back. The real casebook is never written. Screenshots -> artifacts/replay/shots/.
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_feedback_check.mjs > engine_v2/plans/plan_y_inputs/e2e_feedback_check.txt
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { PYENV, REAL, report, run, sleep } from "./e2e_browser.mjs";

const A = "viewer-demo-m15-zones-known-late", B = "viewer-demo-h1-reversal", C = "viewer-demo-ms-lines", F = "viewer-zone-filters-parent-sub",
  G = "stage2-replay-vs-rerun", H = "stage2-sub-at-parent-end", I = "stage2-first-confluence-probe", J = "stage2-poi-pick-replaced", K = "stage2-pattern-forming", L = "stage2-failed-break", M = "stage2-watch-rule", N = "stage2-watch-set", O = "stage2-first-structure", P = "stage2-probe-final";
function listJsonl(dir) { const out = {}; for (const d of fs.readdirSync(dir)) { const p = path.join(dir, d, "feedback.jsonl"); if (fs.existsSync(p)) out[d] = fs.readFileSync(p, "utf8"); } return out; }
const realBefore = listJsonl(REAL);

// ---- 1. every cue of the thirteen cases renders (screenshot + state)
// expected: [cue id, its clock step k, its title, zones it pins, candle pins] (PLAN_Y §7.9's moments)
const CUES = { [A]: [["intro", 2975, "About this replay", 0], ["bos-known", 2992, "Watch sub 3", 1], ["h1-poi-touch", 3007, "The H1 zones", 1],
                     ["poi-known", 3027, "Sub 3 again", 2], ["drawn-back", 3027, "How the viewer draws zones", 2]],
               [B]: [["intro", 3591, "About this replay", 0], ["reversal-forming", 3608, "The forming H1 candle", 0], ["s0-ends", 3611, "At the H1 close", 3],
                     ["s1-appears", 3611, "At the H1 close, continued", 3], ["ended-default", 3611, "What the H1 view shows by default", 3]],
               [C]: [["intro", 2825, "About this replay", 0], ["sub-3-appears", 2829, "Sub 3 appears, sub 2 ends", 1], ["cts-locks", 2844, "CTS c1 locks", 0],
                     ["pullback-moves", 2915, "The pullback candidate moves", 0], ["bos-locks", 2992, "BOS c2 locks", 1], ["ended-zone-fill", 2993, "How an ended zone is filled", 1]],
               [F]: [["intro", 2827, "What is new and what is set", 0], ["sub-cts-hidden", 2844, "A sub CTS zone, hidden by default", 1],
                     ["cts-and-collapsed", 2845, "A CTS zone that has ended or collapsed", 0], ["parent-only", 3611, "Only the parent's, or only the subs'", 1],
                     ["finish", 3612, "Finish it like this?", 0]],
               [G]: [["intro", 459, "What was measured, and how to use this case", 0], ["first-structure-changes", 463, "The first H1 structure appears", 1],
                     ["sub-0-dated-back", 1020, "A sub appears", 1], ["sub-2-ended-then-back", 2611, "The H1 structure starts a new cycle", 1],
                     ["poi-swapped", 2992, "A sub starts a new cycle", 1], ["reversal-mark-dated-back", 3591, "An H1 candle closes below the BOS zone", 1],
                     ["sub-5-ended-then-back", 3611, "The H1 structure reverses", 1], ["what-the-replay-shows", 3743, "What should the replay show at each moment?", 0]],
               [H]: [["the-reversal", 3611, "The H1 parent reverses", 1], ["in-between", 3695, "A moment in between", 1],
                     ["what-the-engine-says", 3743, "The new parent's CTS is confirmed", 1]],
               [I]: [["the-trigger", 463, "The H1 cycle is confirmed: the first_confluence trigger", 0], ["the-touch", 630, "Price comes back into the candidate's zone", 0],
                     ["probe-final", 1020, "The probe's answer is final", 1], ["sub-0-ends", 1940, "Sub 0 reverses and ends", 0],
                     ["before-final", 1943, "The H1 CTS is confirmed: the engine writes sub 0", 0]],
               [J]: [["first-pick", 2992, "Sub 3 starts cycle 2: the engine picks a POI", 0], ["pick-changes", 3027, "The pick changes", 1],
                     ["while-extending", 3086, "The cycle's CTS is confirmed: the pick is final", 1]],
               [K]: [["close-below", 3591, "An H1 candle closes below the BOS zone", 1], ["still-undecided", 3607, "Four more H1 candles, still undecided", 1],
                     ["while-forming", 3611, "The pattern completes: the H1 structure reverses", 0]],
               [L]: [["break-that-fails", 2460, "A close beyond the zone that will fail", 1], ["next-break-succeeds", 2465, "Five candles later: another close beyond, and this one completes", 0]],
               [M]: [["watch-1-opens", 2455, "Watch 1 opens (no mark on the replay yet)", 1], ["watch-1-fails", 2456, "Watch 1 fails after one more candle", 0],
                     ["watch-2-opens", 2460, "Watch 2 opens (no mark on the replay)", 0], ["watch-2-fails", 2461, "Watch 2 fails after one more candle", 0],
                     ["watch-3-opens", 2465, "Watch 3 opens (the first mark the replay shows)", 0], ["watch-3-succeeds", 2470, "Watch 3 succeeds: the reversal", 0]],
               [N]: [["watch-1-opens", 1936, "Watch 1 opens: the set begins", 1], ["watch-2-opens", 1937, "Watch 2 opens inside watch 1", 0],
                     ["watch-2-fails", 1939, "Watch 2 fails: nothing changes", 0], ["watch-1-succeeds", 1940, "Watch 1 succeeds: the reversal", 0]],
               [O]: [["replay-draws-buy", 463, "The replay draws its first structure: a BUY", 1], ["new-window-high", 691, "A new high: only now is the BUY structure the engine's choice", 1],
                     ["first-structure", 695, "What should a backtest's first structure be?", 1]],
               [P]: [["the-trigger", 463, "The trigger: the probe starts (your rule)", 0], ["own-cts-confirmed", 802, "The sub's own cycle 0 CTS is confirmed", 0],
                     ["second-cts", 1020, "The sub's second CTS: where the engine stamps the sub today", 1], ["which-final", 1023, "Which candle is \"final\" for this probe?", 0]] };
// ---- the parts share nothing (each its own server, copy and browser): side by side
const cues = cid => run("the cues of " + cid, async ({ BASE, check, open, shot, state }) => {
  for (const [c, kk, title, zones] of CUES[cid]) {
    await open(`${BASE}/case/${cid}#cue=${c}`); await shot(`${cid}__${c}`); const s = await state();
    check(s.k === kk && s.cards.some(t => t.includes(title)) && s.pinned === zones, `${cid} #cue=${c}: clock k ${kk}, its card, ${zones} pinned zone(s)`,
      { k: s.k, cards: s.cards, pinned: s.pinned, leaders: s.leaders, priceLines: s.priceLines });
  }
});
const flow = run("answers, notes, refusals", async ({ TMP, BOOK, BASE, check, ev, send, open, shot, click, key, playUntilStop, state }) => {
const lines = cid => { const p = path.join(BOOK, cid, "feedback.jsonl"); return fs.existsSync(p) ? fs.readFileSync(p, "utf8").split("\n").filter(Boolean).map(JSON.parse) : []; };
// ---- 2. playback stops at each note (Pause at each note ON) and at the question; the end stops once
await open(`${BASE}/case/${A}`);
const stops = []; for (let i = 0; i < 4; i++) stops.push(await playUntilStop());
check(JSON.stringify(stops) === JSON.stringify([2992, 3007, 3027, 3031]), "case (a) play stops at each note, the question, the end", stops);
await ev(`$("b0").click(); $("tPause").checked = false; 0`);
check(await playUntilStop() === 3027, "with Pause at each note OFF, the unanswered question still stops the replay", await ev("k"));
// ---- 3. answer the question like the user: an option, typed words (real keys, spaces), + zone by a chart click, Submit
await ev(`[...document.querySelectorAll(".card.question .opt")][1].click(); 0`);
await ev(`document.querySelector(".card.question textarea").focus(); 0`);
await send("Input.insertText", { text: "Shaded lighter please" }); await key(" "); await send("Input.insertText", { text: "- e2e check" });
check(await ev("timer === null"), "typing a space in the answer box does not start the replay");
await ev(`[...document.querySelectorAll(".card.question .att button")].find(b => b.dataset.a === "zone").click(); 0`);
const tgt = await ev(`(() => { const r = rects.find(r => r.z.label === "M15 sub 3 c2 POI"); const b = $("chart").getBoundingClientRect();
  return freePoint(b, Math.max(r.x0, 2), Math.min(r.x1, chart.timeScale().width() - 2), (r.ya + r.yb) / 2, (r.ya + r.yb) / 2); })()`);
check(tgt !== null, "a point of the zone box not covered by a card", tgt);
await click(tgt.x, tgt.y);
await shot(`${A}__answer-filled`);
await ev(`document.querySelector(".card.question .sub").click(); 0`); await sleep(800);
await shot(`${A}__answer-saved`);
const la = lines(A);
check(la.length === 1, "one line in the copy's feedback.jsonl", la.length);
const e = la[0] || {};
check(e.kind === "answer" && e.cue === "drawn-back" && e.clock === "2025-12-31 11:00" && e.k === 3027, "the entry: answer to drawn-back at 2025-12-31 11:00 (k 3027)", [e.kind, e.cue, e.clock, e.k]);
check(JSON.stringify(e.choice) === JSON.stringify(["From its base candle, the part before the known moment shaded lighter"]) && e.options?.length === 4, "choice + the 4 options copied", e.choice);
check(e.text === "Shaded lighter please - e2e check", "the typed text, spaces included", e.text);
const own = (e.anchors || []).filter(a => !a.from_cue), fromCue = (e.anchors || []).filter(a => a.from_cue);
check(own.length === 1 && own[0].zone === "M15 sub 3 c2 POI" && own[0].as_of?.active === true && own[0].as_of?.known === "2025-12-31 11:00", "the attached zone with its as-of snapshot", own[0]);
check(fromCue.length === 2, "the question's two pinned zones snapshotted (from_cue)", fromCue.map(a => a.zone));
check(/^\d{8}T\d{6}Z-1$/.test(e.id) && e.tape?.kind === "save" && e.case === A, "server-set id + the tape source", [e.id, e.tape]);
check(JSON.stringify(listJsonl(REAL)) === JSON.stringify(realBefore), "the REAL casebook unchanged");
// ---- 4. replayed: the answer shows in its card; the answered question no longer stops the replay
await open(`${BASE}/case/${A}#cue=drawn-back`);
check((await ev(`document.querySelector(".card.question").innerText`)).includes("Your answer"), "on reload the question card shows the saved answer");
await ev(`$("b0").click(); $("tPause").checked = false; 0`);
check(await playUntilStop() === 3031, "the answered question no longer stops the replay (stops at the end)", await ev("k"));
// ---- 5. a note (key N) at a moment, a candle attached, saved; shown again at its clock reading
await open(`${BASE}/case/${B}#cue=s1-appears`);
await key("n");
check(await ev(`!!document.querySelector('[data-key="composer"]')`), "key N opens the note card");
await ev(`document.querySelector('[data-key="composer"] textarea').focus(); 0`);
await send("Input.insertText", { text: "Structure 1's history arriving all at once is worth a marker." });
await ev(`[...document.querySelectorAll('[data-key="composer"] .att button')].find(b => b.dataset.a === "candle").click(); 0`);
const cpt = await ev(`(() => { const b = $("chart").getBoundingClientRect(); const x = chart.timeScale().logicalToCoordinate(cur.length - 3);
  return freePoint(b, x, x, 60, b.height - 60); })()`);
await click(cpt.x, cpt.y);
await ev(`document.querySelector('[data-key="composer"] .sub').click(); 0`); await sleep(800);
const lb = lines(B);
check(lb.length === 1 && lb[0].kind === "note" && lb[0].clock === "2026-01-09 13:00" && lb[0].anchors[0]?.tf === "H1", "the note saved at 13:00 with an H1 candle attached", lb[0] && [lb[0].kind, lb[0].clock, lb[0].anchors]);
await open(`${BASE}/case/${B}#cue=s1-appears`);
check((await state()).cards.some(c => c.includes("Your note")), "on reload the note shows beside the cues at its moment", (await state()).cards);
await shot(`${B}__note-replayed`);
// ---- 6. the inbox: a note on the full-window replay
await open(`${BASE}/replay#t=2025-12-31 02:00`);
await ev(`openComposer(); document.querySelector('[data-key="composer"] textarea').value = "inbox note"; document.querySelector('[data-key="composer"] textarea').dispatchEvent(new Event("input")); document.querySelector('[data-key="composer"] .sub').click(); 0`);
await sleep(800);
check(lines("_inbox").length === 1 && lines("_inbox")[0].kind === "note", "a note on the full-window replay lands in _inbox", lines("_inbox").length);
// ---- 7. the read-only page (from a file)
execFileSync("python", ["-m", "engine_v2.replay_viewer.casebook", "build", A, "--casebook", BOOK, "--out", path.join(TMP, "ro.html")], { ...PYENV });
await open("file:///" + path.join(TMP, "ro.html").replace(/\\/g, "/") + "#cue=drawn-back");
const ro = await ev(`({ banner: $("banner").style.display, note: $("bNote").disabled, submit: document.querySelector(".card.question .sub")?.disabled ?? "answered" })`);
check(ro.banner === "block" && ro.note === true && ro.submit !== false, "a page opened from a file is read-only (banner, no note, no submit)", ro);
await shot(`${A}__read-only`);
// ---- 7b. a price pin (no demo uses one): a test-only case in the temp copy — the dashed price line appears with its
// cue and goes when the next cue fires; a zone pin known only AFTER its cue is refused at build time
fs.mkdirSync(path.join(BOOK, "e2e-pins"));
const pinScn = JSON.parse(fs.readFileSync(path.join(BOOK, A, "scenario.json"), "utf8"));
pinScn.id = "e2e-pins";
pinScn.cues = [pinScn.cues[0], { id: "price", kind: "note", clock: "2025-12-31 07:15", pin: [{ zone: "H1 s0 c1 POI" }, { price: 0.57676, label: "H1 POI outer edge" }],
  title: "A price pin", text: "The dashed line at the POI's outer edge." }, pinScn.cues[3]];
fs.writeFileSync(path.join(BOOK, "e2e-pins", "scenario.json"), JSON.stringify(pinScn));
await open(`${BASE}/case/e2e-pins#cue=price`);
const pl = await state(); check(pl.k === 3012 && pl.priceLines === 1, "a price pin draws one price line at its cue", { k: pl.k, priceLines: pl.priceLines });
await shot("e2e-pins__price");
await ev(`$("tPause").checked = true; 0`); await playUntilStop();
check((await state()).priceLines === 0, "the price line goes when the next cue fires", await ev("k"));
pinScn.cues[1].pin = [{ zone: "M15 sub 3 c2 POI" }];
fs.writeFileSync(path.join(BOOK, "e2e-pins", "scenario.json"), JSON.stringify(pinScn));
check((await fetch(`${BASE}/case/e2e-pins`)).status === 404, "a zone pinned before it is known -> the page is refused (build error)");
// ---- 8. the server refuses what it must
const post = (body, headers) => fetch(`${BASE}/feedback`, { method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body) }).then(r => r.status);
const good = { ...e }; for (const k of ["id", "written_at"]) delete good[k];
check(await post(good, { Origin: "http://evil.example" }) === 403, "a foreign Origin -> 403");
check(await fetch(`${BASE}/feedback`, { method: "POST", headers: { "Content-Type": "text/plain" }, body: JSON.stringify(good) }).then(r => r.status) === 415, "a non-JSON content type -> 415");
check(await post({ ...good, case: "../x" }, {}) === 422, "a bad case id -> 422");
check(await post({ ...good, choice: ["not an option"] }, {}) === 422, "a choice not among the options -> 422");
check(await post({ ...good, cue: "intro" }, {}) === 422, "an answer to a note -> 422");
check(lines(A).length === 1, "nothing appended by the refused posts", lines(A).length);
// ---- 9. (landing review) an attachment is saved as of the moment the entry is saved — never look-ahead
const zoneAt = label => ev(`(() => { const r = rects.find(r => r.z.label === "${label}"); const b = $("chart").getBoundingClientRect();
  return r ? freePoint(b, Math.max(r.x0, 2), Math.min(r.x1, chart.timeScale().width() - 2), (r.ya + r.yb) / 2, (r.ya + r.yb) / 2) : null; })()`);
const setText = sel => ev(`(() => { const t = document.querySelector('${sel} textarea'); t.value = "e2e: attached later, saved earlier?"; t.dispatchEvent(new Event("input")); })(); 0`);
await open(`${BASE}/case/${A}#k=3028`);
await key("n"); await setText('[data-key="composer"]');
await ev(`[...document.querySelectorAll('[data-key="composer"] .att button')].find(b => b.dataset.a === "zone").click(); 0`);
const zp9 = await zoneAt("M15 sub 3 c2 POI"); await click(zp9.x, zp9.y);
await ev(`location.hash = "k=2992"; 0`); await sleep(700);
const warn9 = await ev(`document.querySelector('[data-key="composer"] .warn')?.innerText || ""`);
check(warn9.includes("is not known at this clock"), "note: attached at 11:15, stepped back to 02:15 -> the card says the zone is not known yet", warn9);
await ev(`document.querySelector('[data-key="composer"] .sub').click(); 0`); await sleep(500);
const err9 = await ev(`document.querySelector('[data-key="composer"] .err').innerText`);
check(err9.startsWith("Not saved") && lines(A).length === 1, "... and Save refuses it, nothing appended", [err9, lines(A).length]);
await ev(`location.hash = "k=3028"; 0`); await sleep(700);
await ev(`document.querySelector('[data-key="composer"] .sub').click(); 0`); await sleep(900);
const n9 = lines(A)[1] || {};
check(n9.kind === "note" && n9.k === 3028 && n9.anchors?.[0]?.zone === "M15 sub 3 c2 POI" && n9.anchors?.[0]?.as_of?.known === "2025-12-31 11:00",
  "... back at 11:15 it saves, the zone as of 11:15 (the server re-checks the snapshot)", [n9.k, n9.anchors]);
await open(`${BASE}/case/${B}#cue=ended-default`);
await ev(`document.querySelector(".card.question .opt").click(); location.hash = "k=3619"; 0`); await sleep(700);
await ev(`[...document.querySelectorAll(".card.question .att button")].find(b => b.dataset.a === "candle").click(); 0`);
const cx = await ev(`(() => { const b = $("chart").getBoundingClientRect(), x = chart.timeScale().timeToCoordinate(Date.UTC(2026, 0, 9, 13) / 1000);
  return freePoint(b, x, x, 60, b.height - 60); })()`);
await click(cx.x, cx.y);
await ev(`location.hash = "cue=ended-default"; 0`); await sleep(700);
await ev(`document.querySelector(".card.question .sub").click(); 0`); await sleep(500);
const err9b = await ev(`document.querySelector(".card.question .err").innerText`);
check(err9b.includes("has not opened at this clock") && lines(B).length === 1, "question: the H1 13:00 candle attached at 15:00, submitted at 13:00 -> refused", [err9b, lines(B).length]);
// ---- 10. (landing review) a reworded question is unanswered again: it pauses, and shows the earlier answer
const scA = JSON.parse(fs.readFileSync(path.join(BOOK, A, "scenario.json"), "utf8"));
scA.cues.find(c => c.kind === "question").text += " (reworded)";
fs.writeFileSync(path.join(BOOK, A, "scenario.json"), JSON.stringify(scA));
await open(`${BASE}/case/${A}#cue=drawn-back`);
const q10 = await ev(`document.querySelector(".card.question").innerText`);
check(q10.includes("earlier answer was to another wording") && !q10.includes("Your answer ("), "a reworded question shows the earlier answer and asks again", q10.slice(0, 160));
await ev(`$("b0").click(); $("tPause").checked = false; 0`);
check(await playUntilStop() === 3027, "... and stops the replay again", await ev("k"));
// ---- 11. (landing review) a note after the last cue stays at the end; a saved note's candle marker is a pencil
await open(`${BASE}/case/${B}#k=3622`);
await key("n"); await setText('[data-key="composer"]');
await ev(`[...document.querySelectorAll('[data-key="composer"] .att button')].find(b => b.dataset.a === "candle").click(); 0`);
const cx11 = await ev(`(() => { const b = $("chart").getBoundingClientRect(), x = chart.timeScale().logicalToCoordinate(cur.length - 2);
  return freePoint(b, x, x, 60, b.height - 60); })()`);
await click(cx11.x, cx11.y);
await ev(`document.querySelector('[data-key="composer"] .sub').click(); 0`); await sleep(900);
check(lines(B).length === 2 && lines(B)[1].k === 3622, "a note at 15:15, after the last cue", lines(B).map(e => e.k));
await open(`${BASE}/case/${B}#k=3623`);
const s11 = await state();
check(s11.cards.some(c => c.includes("End of the scenario")) && s11.cards.some(c => c.includes("Your note")), "at the end: the end card AND the note", s11.cards);
check(JSON.stringify(await ev(`pinMarkers.filter(p => viewTimeOf(p.t, p.tf) in pinAt).map(p => p.n)`)) === "[null]" || (await ev(`pinMarkers.length === 1 && !pinMarkers[0].n && Object.keys(pinAt).length === 1`)), "the note's candle marker is drawn, as ✎ (not a number)", await ev(`pinMarkers`));
await shot(`${B}__note-at-end`);
});
report(await Promise.all([cues(A), cues(B), cues(C), cues(F), cues(G), cues(H), cues(I), cues(J), cues(K), cues(L), cues(M), cues(N), cues(O), cues(P), flow]));
