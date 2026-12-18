"""Benchmark laya-browser on this machine with a real accessibility-tree page.

The page fixture (bench/fixtures/page_*.json) is captured from the Rust agent's
/api/observe on a real window, so the input size matches what HandDive sends.
"""

import glob
import json
import os
import statistics
import time

GOALS = {
    "page_calculator.json": ["Press seven.", "Clear the calculator.", "Show the history.", "Open a new browser tab."],
    "page_edge.json": ["Open the Rust Playground.", "Go to the install page.", "Read the Rust blog.", "Turn on the calculator history."],
}
DEFAULT_GOALS = ["Open the menu.", "Go back.", "Scroll down.", "Close the window."]


def _stats(xs):
    xs = sorted(xs)
    pick = lambda p: xs[round((len(xs) - 1) * p)]  # noqa: E731
    return {"n": len(xs), "mean_ms": round(statistics.mean(xs), 2), "p50_ms": round(pick(0.5), 2),
            "p95_ms": round(pick(0.95), 2), "min_ms": round(xs[0], 2), "max_ms": round(xs[-1], 2)}


def run(device=None, n=50, idle_n=8):
    t0 = time.perf_counter()
    import torch

    import_s = time.perf_counter() - t0
    from engine.laya_worker import load

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pages = sorted(glob.glob(os.path.join(root, "bench", "fixtures", "page_*.json")))
    if not pages:
        raise SystemExit("no bench/fixtures/page_*.json; capture one with bench/capture_page.py")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    lb = load(device)
    load_s = time.perf_counter() - t1

    out = {"model": "cklxx/laya-browser", "torch": torch.__version__,
           "device": "cuda" if torch.cuda.is_available() and device != "cpu" else "cpu",
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "import_torch_s": round(import_s, 2), "load_s": round(load_s, 2), "pages": {}}

    for path in pages:
        page = json.load(open(path, encoding="utf-8"))
        name = os.path.basename(path)
        goals = GOALS.get(name, DEFAULT_GOALS)
        for g in goals[:2]:  # warm-up: first call per length bucket compiles kernels
            lb.decide(page, goal=g)
        warm, decisions = [], []
        for i in range(n):
            d = lb.decide(page, goal=goals[i % len(goals)])
            warm.append(d["latency_ms"])
            if i < len(goals):
                decisions.append({"goal": goals[i], "operation": d["operation"],
                                  "target": (d["action"] or {}).get("label"), "confidence": round(d["confidence"], 3)})
        idle = []
        for i in range(idle_n):  # the real cadence: a pause while the UI reacts
            time.sleep(1.5)
            idle.append(lb.decide(page, goal=goals[i % len(goals)])["latency_ms"])
        out["pages"][name] = {"actions": len(page["actions"]), "back_to_back": _stats(warm),
                              "after_1_5s_idle": _stats(idle), "sample_decisions": decisions}
    if torch.cuda.is_available():
        out["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    try:
        import psutil

        out["process_rss_mb"] = round(psutil.Process().memory_info().rss / 2**20, 1)
    except ImportError:
        pass
    return out
