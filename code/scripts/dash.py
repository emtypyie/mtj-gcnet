"""Live browser feed for a Neural-ODE refinement run (text only, no images).

Tails a refinement stdout log (default: code/refine_gpu.out.log), parses the
validation lines, and serves a self-refreshing HTML page with summary cards, a
per-iteration feed, and the raw log tail. Works while `05_refine.py` runs.

    python scripts/dash.py                       # serve http://127.0.0.1:8050 and open it
    python scripts/dash.py --port 8050 --no-browser
    python scripts/dash.py --log runs/refine.log

Stdlib only (http.server); stop with Ctrl-C.
"""
import argparse
import html
import os
import re
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REFRESH_S = 3

ITER_RE = re.compile(
    r"iter\s+(\d+)\s+loss\s+([0-9.eE+\-]+)\s+\|\s+val pos mean\s+([0-9.eE+\-]+)\s+km "
    r"median\s+([0-9.eE+\-]+)\s+km\s+\|\s+vel mean\s+([0-9.eE+\-]+)\s+m/s "
    r"\|\s+lr\s+([0-9.eE+\-]+)\s+\|\s+([0-9.]+)s"
)
BEFORE_RE = re.compile(
    r"before refinement: val pos mean\s+([0-9.eE+\-]+)\s+km,\s+median\s+([0-9.eE+\-]+)\s+km,"
    r"\s+vel mean\s+([0-9.eE+\-]+)\s+m/s"
)

STATE = {"log": None, "summary": None}


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return None


def parse_log(path):
    text = read_text(path)
    if text is None:
        return [], None, "log file not found (waiting for the run to start)"
    rows, before, cfg = [], None, "not started yet"
    for line in text.splitlines():
        if line.startswith("device=") and "cfg=" in line:
            cfg = line.strip()
        m = BEFORE_RE.search(line)
        if m:
            before = dict(mean=float(m.group(1)), median=float(m.group(2)), vel=float(m.group(3)))
        m = ITER_RE.search(line)
        if m:
            rows.append(dict(
                it=int(m.group(1)), loss=float(m.group(2)), mean=float(m.group(3)),
                median=float(m.group(4)), vel=float(m.group(5)), lr=float(m.group(6)),
                sec=float(m.group(7))))
    return rows, before, cfg


def status(path, summary):
    if os.path.exists(summary):
        return "DONE", "refine_summary.json written"
    try:
        age = time.time() - os.path.getmtime(path)
    except OSError:
        return "WAITING", "no log yet"
    if age < 120:
        return "RUNNING", "updated %ds ago" % int(age)
    return "STALE", "no update for %d min (finished or stopped?)" % int(age // 60)


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{refresh}">
<title>G&CNET refinement \u2014 live feed</title>
<style>
 body{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:900px;margin:0 auto;padding:18px}}
 h1{{font-size:17px;margin:0 0 4px;font-family:system-ui,Segoe UI,Arial,sans-serif}}
 .sub{{color:#9aa0a6;font-size:12px;margin-bottom:14px}}
 .badge{{display:inline-block;padding:2px 8px;border-radius:10px;font-weight:600;font-size:12px}}
 .RUNNING{{background:#13351f;color:#6ee7a8}} .DONE{{background:#12304a;color:#7cc4ff}}
 .STALE{{background:#3a2a10;color:#f5c451}} .WAITING{{background:#2a2a33;color:#bbb}}
 .cards{{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0 16px}}
 .card{{background:#171a21;border:1px solid #242833;border-radius:10px;padding:9px 13px;min-width:110px}}
 .card .k{{color:#9aa0a6;font-size:11px}} .card .v{{font-size:17px;font-weight:600;margin-top:2px}}
 table{{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}}
 th,td{{padding:5px 8px;text-align:right;border-bottom:1px solid #20242e}}
 th:first-child,td:first-child{{text-align:left}} th{{color:#9aa0a6;font-weight:500}}
 tr:hover td{{background:#161922}} .best td{{color:#6ee7a8}}
 code{{color:#c9d1d9;font-size:11px;word-break:break-all}} pre{{background:#0b0d11;border:1px solid #20242e;
 border-radius:8px;padding:10px;font-size:12px;overflow:auto;max-height:220px;color:#aab4be}}
 .bar{{height:6px;background:#20242e;border-radius:3px;overflow:hidden;margin:2px 0 12px}}
 .bar>i{{display:block;height:100%;background:linear-gradient(90deg,#2b6cb0,#6ee7a8)}}
</style></head><body><div class="wrap">
<h1>G&CNET Neural-ODE refinement \u2014 live feed</h1>
<div class="sub">{badge} &nbsp; {detail} &nbsp;|&nbsp; auto-refresh {refresh}s &nbsp;|&nbsp; {now}</div>
<div class="cards">{cards}</div>
<div class="bar"><i style="width:{prog}%"></i></div>
<table><thead><tr><th>iter</th><th>train loss</th><th>pos mean (km)</th>
<th>pos median (km)</th><th>vel mean (m/s)</th><th>step/lr</th><th>elapsed (s)</th><th>s/iter</th></tr></thead>
<tbody>{rows}</tbody></table>
<div class="sub" style="margin:14px 0 4px">config</div><pre>{cfg}</pre>
</div></body></html>"""


def render():
    rows, before, cfg = parse_log(STATE["log"])
    st, detail = status(STATE["log"], STATE["summary"])
    last = rows[-1] if rows else None
    per = (last["sec"] / last["it"]) if last and last["it"] else 0.0
    best = min((r["mean"] for r in rows), default=None)

    def num(x, suf=""):
        return "\u2014" if x is None else "{:,.0f}{}".format(x, suf)

    cards = [
        ("iteration", num(last["it"] if last else None)),
        ("pos mean", num(last["mean"] if last else (before or {}).get("mean"), " km")),
        ("pos median", num(last["median"] if last else (before or {}).get("median"), " km")),
        ("vel mean", num(last["vel"] if last else (before or {}).get("vel"), " m/s")),
        ("step / lr", "\u2014" if not last else "{:.1e}".format(last["lr"])),
        ("s / iter", "\u2014" if not per else "{:.1f}".format(per)),
    ]
    cards_html = "".join(
        '<div class="card"><div class="k">{}</div><div class="v">{}</div></div>'.format(k, v)
        for k, v in cards)
    if before and rows:
        cards_html += ('<div class="card"><div class="k">start \u2192 now (km)</div>'
                       '<div class="v">{:,.0f} \u2192 {:,.0f}</div></div>').format(
                           before["mean"], last["mean"])

    start = before["mean"] if before else (rows[0]["mean"] if rows else None)
    prog = 0.0
    if start and last and start > 0:
        prog = max(0.0, min(100.0, 100.0 * (1.0 - last["mean"] / start)))

    body = []
    for r in reversed(rows):
        cls = ' class="best"' if best is not None and r["mean"] == best else ""
        body.append(
            "<tr{}><td>{}</td><td>{:.3e}</td><td>{:,.0f}</td><td>{:,.0f}</td>"
            "<td>{:.1f}</td><td>{:.1e}</td><td>{:.0f}</td><td>{:.1f}</td></tr>".format(
                cls, r["it"], r["loss"], r["mean"], r["median"], r["vel"], r["lr"],
                r["sec"], r["sec"] / r["it"]))
    if not body:
        body = ['<tr><td colspan="8">waiting for data\u2026</td></tr>']

    return PAGE.format(
        refresh=REFRESH_S, badge='<span class="badge {}">{}</span>'.format(st, st),
        detail=detail, now=datetime.now().strftime("%H:%M:%S"), cards=cards_html,
        prog="{:.1f}".format(prog), rows="".join(body), cfg=html.escape(cfg))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/raw"):
            text = read_text(STATE["log"]) or "(no log yet)\n"
            self._send(200, "text/plain; charset=utf-8", text.encode("utf-8"))
            return
        self._send(200, "text/html; charset=utf-8", render().encode("utf-8"))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(HERE, "..", "refine_gpu.out.log"))
    ap.add_argument("--summary", default=os.path.join(HERE, "..", "runs", "baseline",
                                                      "refine_summary.json"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    STATE["log"], STATE["summary"] = a.log, a.summary
    url = "http://{}:{}/".format(a.host, a.port)
    srv = HTTPServer((a.host, a.port), Handler)
    print("live feed: %s  (watching %s)" % (url, a.log))
    print("Ctrl-C to stop.")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
