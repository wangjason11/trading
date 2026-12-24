"""PLAN_Y — the local server (PLAN_Y §7.6; the user's decision D5). Python standard library only.

  python -m engine_v2.replay_viewer.serve [--port 8765] [--open] [--save DIR --m15 CSV] [--casebook DIR]

`--casebook` = the casebook root (default `engine_v2/casebook/`; another root only for tests); `--save` / `--m15` = the
tape of the full-window replay (default: the S_X1 save + its M15 frame); `--port 0` = any free port (tests).

Listens on 127.0.0.1 only. Routes:
  GET  /             the casebook home: every case (title, topic, status, entries, questions answered, unfiled)
  GET  /case/<id>    the case's replay page, built now, with its feedback so far (answers + notes enabled)
  GET  /replay       the plain full-window replay (notes -> casebook/_inbox/)
  POST /feedback     append one answer / note to its case's feedback.jsonl (validated first; nothing else is written)
A page from another web site cannot write: the request must be `application/json` (a cross-site page then needs a
preflight this server never grants), and its Host / Origin must be this server's own (refuses DNS rebinding).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine_v2.replay_viewer import casebook as cb
from engine_v2.replay_viewer import scenario as sc
from engine_v2.replay_viewer.export_tape import build_tape, page_html

MAX_BODY = 64 * 1024
DEFAULT_REPLAY_TAPE = dict(kind="save", save="artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223",
                           m15="engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")


def home_page(casebook: Path) -> str:
    rows = []
    for cid in cb.case_ids(casebook):
        s = cb.case_summary(casebook, cid)
        m = s["meta"]
        rows.append(f"<tr><td><a href='/case/{cid}'>{html.escape(s['title'])}</a><br><span class=m>{cid}</span></td>"
                    f"<td>{html.escape(m.get('topic', ''))}</td><td>{html.escape(m.get('pair', ''))} "
                    f"{html.escape(m.get('tf', ''))}</td><td>{html.escape(m.get('status', ''))}</td>"
                    f"<td>{s['answered']} / {s['questions']}</td><td>{s['entries']}</td><td>{len(s['unfiled'])}</td></tr>")
    inbox = cb.case_summary(casebook, cb.INBOX) if (casebook / cb.INBOX).is_dir() else None
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Casebook — replay viewer</title><style>
body {{ font: 14px system-ui, sans-serif; margin: 24px; color: #222; }} table {{ border-collapse: collapse; }}
td, th {{ border-bottom: 1px solid #ddd; padding: 6px 10px; text-align: left; vertical-align: top; }}
.m {{ color: #888; font: 12px ui-monospace, Consolas, monospace; }}</style></head><body>
<h2>Casebook</h2><p class=m>{html.escape(str(casebook))}</p>
<table><tr><th>Case</th><th>Topic</th><th>Pair / TF</th><th>Status</th><th>Questions answered</th><th>Entries</th>
<th>Unfiled</th></tr>{''.join(rows) or '<tr><td colspan=7>no cases</td></tr>'}</table>
<p><a href="/replay">The full-window replay</a> — notes made there go to the inbox
({inbox['entries'] if inbox else 0} entries).</p>
<h3>How to play a case</h3><ol>
<li>Click the case's title. The page opens at the scenario's start, with its view settings already set (shown in the
bar: Chart TF, Step by, Speed, the layer boxes) and its first note on the chart.</li>
<li>Press <b>Space</b> (or ▶) to play — 16 candles per second by default. <b>Pause at each note</b> is ticked: each note
stops the replay until you press Space again. A question always stops it.</li>
<li>Answer a question on its card: pick an option (Claude's recommendation is shown with its reason), add your words if
you like, attach a zone / candle / price from the chart with the <b>+</b> buttons, then <b>Submit</b>. The chip in the bar
says <i>saved ✓</i>; the answer is now a line in the case's <code>feedback.jsonl</code>.</li>
<li>Any time: <b>Add note (N)</b> saves a note at the current moment; ← / → step one candle, Shift + ← / → (or
<b>◀20</b> / <b>20▶</b>) skip 20; the <b>Script</b> list on
the right jumps to any cue; ⏮ goes back to the start.</li>
<li>When you are done, close the tab; Ctrl+C in the server's terminal stops the server.</li></ol></body></html>"""


def make_handler(casebook: Path, replay_tape: dict):

    class Handler(BaseHTTPRequestHandler):
        server_version = "ReplayViewer/1c"
        timeout = 30                                  # a request that stalls (a body shorter than its length) ends

        def log_message(self, fmt, *args):            # one short line per request
            sys.stderr.write(f"[serve] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

        def _send(self, code: int, body: str, ctype="text/html; charset=utf-8"):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")   # no other site can frame a page and click its buttons
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _hosts(self) -> set[str]:                 # the BOUND port (so --port 0 works)
            port = self.server.server_address[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in self._hosts()

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, "forbidden host", "text/plain; charset=utf-8")
            path = self.path.split("#", 1)[0].split("?", 1)[0]
            try:
                if path == "/":
                    return self._send(200, home_page(casebook))
                if path == "/replay":
                    save, m15 = sc.tape_paths(dict(tape=replay_tape), cb.ROOT)
                    ctx = dict(mode="served", case=cb.INBOX, scenario=None,
                               feedback=cb.read_feedback(casebook / cb.INBOX), tape_src=replay_tape)
                    return self._send(200, page_html(build_tape(save, m15, None), ctx))
                if path.startswith("/case/"):
                    cid = path[len("/case/"):]
                    cb.case_dir(casebook, cid)               # refuses anything that is not a case folder
                    return self._send(200, cb.build_page(casebook, cid, "served"))
                return self._send(404, "not found", "text/plain; charset=utf-8")
            except (cb.FeedbackError, sc.ScenarioError) as exc:
                return self._send(404, f"<pre>{html.escape(str(exc))}</pre>")
            except Exception:
                return self._send(500, f"<pre>{html.escape(traceback.format_exc())}</pre>")

        def do_POST(self):
            def refuse(code, why):
                return self._send(code, json.dumps(dict(error=why)), "application/json")
            if self.path != "/feedback":
                return refuse(404, "not found")
            if not self._host_ok():
                return refuse(403, "forbidden host")
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{h}" for h in self._hosts()}:
                return refuse(403, f"forbidden origin {origin}")
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                return refuse(415, "the body must be application/json")
            try:
                n = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                n = -1
            if not 0 < n <= MAX_BODY:
                return refuse(413, f"the body must be 1..{MAX_BODY} bytes")
            try:
                entry = json.loads(self.rfile.read(n).decode("utf-8"))
                stored = cb.append_entry(casebook, entry, inbox_tape=replay_tape)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return refuse(400, f"not JSON: {exc}")
            except RecursionError:
                return refuse(400, "not JSON: nested too deeply")
            except (cb.FeedbackError, sc.ScenarioError) as exc:
                return refuse(422, str(exc))
            except Exception as exc:                  # every refusal carries its reason (§7.6); the trace on the console
                traceback.print_exc()
                return refuse(500, f"server error ({type(exc).__name__}: {exc}) — run `python -m "
                                   f"engine_v2.replay_viewer.casebook status` to see what was saved")
            sys.stderr.write(f"[serve] saved {stored['id']} -> {stored['case']}/feedback.jsonl\n")
            return self._send(200, json.dumps(stored), "application/json")

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = False     # Windows: SO_REUSEADDR would let a second server share the port silently
    daemon_threads = True


def make_server(casebook: Path, port: int, replay_tape: dict | None = None) -> Server:
    """Never add do_OPTIONS / CORS headers: the refused preflight is what keeps other web sites from posting."""
    return Server(("127.0.0.1", port), make_handler(casebook, replay_tape or DEFAULT_REPLAY_TAPE))


def main():
    sys.stdout.reconfigure(encoding="utf-8")       # a Windows console / pipe defaults to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--casebook", type=Path, default=cb.CASEBOOK)
    ap.add_argument("--open", action="store_true", help="open the casebook home page in the browser")
    ap.add_argument("--save", default=DEFAULT_REPLAY_TAPE["save"], help="the full-window replay's save (repo-relative)")
    ap.add_argument("--m15", default=DEFAULT_REPLAY_TAPE["m15"], help="its M15 frame (repo-relative)")
    a = ap.parse_args()
    httpd = make_server(a.casebook.resolve(), a.port, dict(kind="save", save=a.save, m15=a.m15))
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"[serve] the casebook {a.casebook.resolve()} at {url} — Ctrl+C stops", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
