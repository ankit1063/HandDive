"""HandDive System 1: two small local decision models in one worker.

* cklxx/laya-browser (0.3B) picks the next UI operation (CLICK / TYPE_TEXT /
  SCROLL / PRESS_ENTER / DONE ...) and its target element in one forward pass.
* sodan/laya-cua (421M) says what *kind* of action comes next (click, type,
  key, scroll, navigate, wait, drag, done) and whether the task already looks
  finished. It reads text, not pixels, and gives no coordinates, so HandDive
  uses it as a fast router and a stop check.

HandDive feeds both the elements it read from the screenshot (accessibility
tree + OCR). The app installs this worker's Python environment itself and
starts / stops this process on demand; you never run it by hand.

    python laya_worker.py              # serves http://127.0.0.1:8791
    python laya_worker.py --download   # fetch both models, then exit
    python laya_worker.py --bench      # timing only (needs the repo's engine/)

Endpoints (127.0.0.1 only):
    GET  /health
    POST /decide   {"page": {...}, "goal": "...", "history": [...]}     laya-browser
    POST /route    {"task": "...", "screen": "...", "history": [...]}   laya-cua
"""

import argparse
import importlib.util
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BROWSER = "cklxx/laya-browser"
# Pinned: the wrapper below is Python code that gets executed, so never take "main".
BROWSER_REV = "645cf366a2ae35f1086e8c20eff48f909bb49206"
CUA = "sodan/laya-cua"
CUA_REV = "cd6469ed3fb37284424fa026ccf3a4c017fd2ce5"
# Only the action-type checkpoint; skip the function-calling copy and eval assets.
CUA_FILES = ["model.safetensors", "rl_agent_config.json", "encoder/*", "tokenizer/*"]

ACTIONS = {
    "click": "click or tap a UI element",
    "type": "type text into a focused field",
    "key": "press a key or shortcut",
    "scroll": "scroll the view",
    "navigate": "open a URL or switch app or tab",
    "move": "move the mouse without clicking (hover)",
    "wait": "wait for the page or app to load",
    "drag": "drag and drop or select by dragging",
    "done": "the task is already complete, stop",
}
QUESTIONS = {
    "action_type": {"type": "choice", "instructions": "Which action type should the agent take next?", "criteria": ACTIONS},
    "task_done": {"type": "noul", "instructions": "Is the task already fully complete on screen?"},
}


def device_or_default(device):
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# Demo media and training code are not needed to run the model.
BROWSER_SKIP = ["assets/*", "code/*"]


def load(device=None):
    """Load laya-browser through the repo's own wrapper so inputs match training."""
    from huggingface_hub import hf_hub_download, snapshot_download

    path = hf_hub_download(BROWSER, "laya_browser.py", revision=BROWSER_REV)
    spec = importlib.util.spec_from_file_location("laya_browser", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The wrapper takes a local checkpoint directory: load the pinned snapshot.
    local = snapshot_download(BROWSER, revision=BROWSER_REV, ignore_patterns=BROWSER_SKIP)
    return mod.LayaBrowser.from_pretrained(local, device=device_or_default(device))


def load_cua(device=None):
    import laya
    from huggingface_hub import snapshot_download

    path = snapshot_download(CUA, revision=CUA_REV, allow_patterns=CUA_FILES)
    return laya.Agent(path, device=device_or_default(device))


def download():
    from huggingface_hub import hf_hub_download, snapshot_download

    hf_hub_download(BROWSER, "laya_browser.py", revision=BROWSER_REV)
    snapshot_download(BROWSER, revision=BROWSER_REV, ignore_patterns=BROWSER_SKIP)
    snapshot_download(CUA, revision=CUA_REV, allow_patterns=CUA_FILES)


def serve(lb, cua, port):
    lock = threading.Lock()  # one GPU job at a time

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
            self._send(200, {"ok": True, "models": [BROWSER, CUA if cua else None]})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                t0 = time.perf_counter()
                with lock:
                    if self.path == "/route":
                        if cua is None:
                            raise RuntimeError("laya-cua not loaded")
                        state = {
                            "task": body.get("task") or "",
                            "screen": (body.get("screen") or "")[:1800],
                            "history": (body.get("history") or [])[-4:],
                        }
                        ans = cua.predict(state, QUESTIONS)["answers"]
                        at, td = ans.get("action_type") or {}, ans.get("task_done") or {}
                        out = {
                            "action_type": at.get("choice"),
                            "confidence": at.get("confidence"),
                            "task_done": td.get("noul"),
                        }
                    else:
                        out = lb.decide(body["page"], goal=body.get("goal") or "", history=body.get("history") or [])
                        answers = out.pop("answers", None) or {}  # large; HandDive only needs the decision
                        target = answers.get(str(out["operation"]).lower() + "_target") or {}
                        out["target_confidence"] = target.get("confidence")
                out.setdefault("latency_ms", round((time.perf_counter() - t0) * 1000, 1))
                self._send(200, out)
            except Exception as e:  # noqa: BLE001 - report every failure to the caller
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

    print(f"laya System 1 on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--device", default=None, help="cuda, cpu (default: cuda when available)")
    ap.add_argument("--download", action="store_true", help="download both models and exit")
    ap.add_argument("--no-cua", action="store_true", help="skip laya-cua")
    ap.add_argument("--bench", action="store_true", help="measure load and decision latency, print JSON, exit")
    args = ap.parse_args()

    if args.download:
        download()
        print("models ready", flush=True)
        return
    if args.bench:
        sys.path.insert(0, __file__.rsplit("engine", 1)[0])
        from engine.bench_laya import run

        print(json.dumps(run(args.device), indent=2))
        return
    lb = load(args.device)
    cua = None
    if not args.no_cua:
        try:
            cua = load_cua(args.device)
        except Exception as e:  # noqa: BLE001 - laya-browser still works alone
            print(f"laya-cua unavailable: {e}", file=sys.stderr, flush=True)
    serve(lb, cua, args.port)


if __name__ == "__main__":
    main()
