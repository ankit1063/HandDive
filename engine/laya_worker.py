"""HandDive System 1: cklxx/laya-browser as a local decision worker.

laya-browser is a 0.3B non-autoregressive encoder that picks the next UI
operation (CLICK / TYPE_TEXT / SCROLL / PRESS_ENTER / DONE ...) and its target
in one forward pass. HandDive feeds it the accessibility tree of the window you
are working in, so simple steps ("click Downloads") skip the 2B vision model.

    python engine/laya_worker.py            # serves http://127.0.0.1:8791
    python engine/laya_worker.py --bench    # timing only, prints JSON

Endpoints (HandDive calls them when the "laya" pill is on; 127.0.0.1 only):
    GET  /health
    POST /decide   {"page": {...}, "goal": "...", "history": [...]}
"""

import argparse
import importlib.util
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO = "cklxx/laya-browser"
# Pinned: the wrapper below is Python code that gets executed, so never take "main".
REVISION = "645cf366a2ae35f1086e8c20eff48f909bb49206"


def load(device=None):
    """Load laya-browser through the repo's own wrapper so inputs match training."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "laya_browser.py", revision=REVISION)
    spec = importlib.util.spec_from_file_location("laya_browser", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LayaBrowser.from_pretrained(REPO, device=device)


def serve(lb, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"ok": True, "model": REPO})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                d = lb.decide(body["page"], goal=body.get("goal") or "", history=body.get("history") or [])
                answers = d.pop("answers", None) or {}  # large; the dock only needs the decision
                target = answers.get(str(d["operation"]).lower() + "_target") or {}
                d["target_confidence"] = target.get("confidence")
                self._send(200, d)
            except Exception as e:  # noqa: BLE001 - report every failure to the caller
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

    print(f"laya-browser System 1 on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--device", default=None, help="cuda, cpu (default: cuda when available)")
    ap.add_argument("--bench", action="store_true", help="measure load and decision latency, print JSON, exit")
    args = ap.parse_args()

    if args.bench:
        sys.path.insert(0, __file__.rsplit("engine", 1)[0])
        from engine.bench_laya import run

        print(json.dumps(run(args.device), indent=2))
        return
    serve(load(args.device), args.port)


if __name__ == "__main__":
    main()
