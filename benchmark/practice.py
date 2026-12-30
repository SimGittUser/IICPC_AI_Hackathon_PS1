"""Replay the two public workloads and write per-token timestamps to results/practice.json.

Each trial starts with a fresh engine. The oracle generates each answer in
isolation before timing starts. For the batching comparison we alternate
which variant goes first to reduce the effect of GPU clock drift.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import deque
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache

from submission import make_engine

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID, REV = "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK = 128
WARMUP = [{"request_id": "warm-17", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
          {"request_id": "warm-21", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3}]
KEYS = {"busy": ("busy_chunks", int), "idle": ("idle_chunks", int), "order": ("prefill_order", str),
        "graphs": ("graphs", lambda v: v not in ("0", "false")), "rows": ("logits_rows", str),
        "pgraphs": ("partial_graphs", lambda v: v not in ("0", "false")),
        "batched_decode": ("batched_decode", lambda v: v not in ("0", "false")),
        "streams": ("streams", lambda v: v not in ("0", "false")),
        "overlap": ("overlap", lambda v: v not in ("0", "false")),
        "prefix": ("prefix", lambda v: v not in ("0", "false")),
        "follow": ("follow", lambda v: v not in ("0", "false")),
        "slice": ("slice_ms", lambda v: None if v in ("none", "0") else float(v)),
        "cap": ("step_ms", lambda v: None if v in ("none", "0") else float(v))}


class Context:
    def __init__(self, model, device, eos_id, max_active=8):
        self.target, self.device, self.eos_id, self.max_active = model, device, eos_id, max_active


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# --------------------------------------------------------------------------- reference engine + oracle


class BaselineEngine:
    """The hackathon reference schedule on plain HF forwards: one request per forward."""

    def __init__(self, ctx, logits_to_keep: int = 1):
        self.model, self.dev, self.max_active, self.ltk = ctx.target, ctx.device, ctx.max_active, logits_to_keep
        self.queue: deque = deque()
        self.active: list[dict] = []
        self.stats = {"steps": 0, "forwards": 0}

    def has_work(self):
        return bool(self.queue or self.active)

    @torch.inference_mode()
    def step(self, arrivals, emit):
        for a in arrivals:
            self.queue.append({"rid": a["request_id"], "ids": list(a["prompt_ids"]), "n": a["output_tokens"],
                               "pre": 0, "out": [], "cache": None})
        while self.queue and len(self.active) < self.max_active:  # FIFO admission
            r = self.queue.popleft()
            r["cache"] = DynamicCache(config=self.model.config)
            self.active.append(r)
        for r in self.active:  # one decode forward per decoding request, admission order
            if r["out"] and len(r["out"]) < r["n"]:
                out = self.model(input_ids=torch.tensor([[r["out"][-1]]], device=self.dev),
                                 past_key_values=r["cache"], use_cache=True, logits_to_keep=1)
                t = int(out.logits[0, -1].argmax())
                r["out"].append(t)
                emit(r["rid"], t)
                self.stats["forwards"] += 1
        self._retire()
        for r in self.active:  # one 128-token chunk for the oldest request still in prefill
            if r["pre"] < len(r["ids"]):
                lo, hi = r["pre"], min(len(r["ids"]), r["pre"] + CHUNK)
                out = self.model(input_ids=torch.tensor([r["ids"][lo:hi]], device=self.dev),
                                 past_key_values=r["cache"], use_cache=True, logits_to_keep=self.ltk)
                r["pre"] = hi
                self.stats["forwards"] += 1
                if hi == len(r["ids"]):
                    t = int(out.logits[0, -1].argmax())
                    r["out"].append(t)
                    emit(r["rid"], t)
                break
        self._retire()
        self.stats["steps"] += 1

    def _retire(self):
        self.active = [r for r in self.active if len(r["out"]) < r["n"]]


@torch.inference_mode()
def oracle(model, dev, ids, n_out, logits_to_keep=1) -> list[int]:
    """Each request alone: 128-token chunks, then one token per forward, greedy (lowest id wins ties)."""
    cache = DynamicCache(config=model.config)
    for lo in range(0, len(ids), CHUNK):
        out = model(input_ids=torch.tensor([ids[lo:lo + CHUNK]], device=dev), past_key_values=cache, use_cache=True,
                    logits_to_keep=logits_to_keep)
    toks = [int(out.logits[0, -1].argmax())]
    while len(toks) < n_out:
        out = model(input_ids=torch.tensor([[toks[-1]]], device=dev), past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
        toks.append(int(out.logits[0, -1].argmax()))
    return toks


# --------------------------------------------------------------------------- driver


def parse_variant(spec: str):
    name, _, rest = spec.partition(":")
    kw = {}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        key, conv = KEYS[k.strip()]
        kw[key] = conv(v.strip())
    return name.strip(), kw


def factory(ctx, spec: str):
    name, kw = parse_variant(spec)
    if name == "baseline":
        return lambda: BaselineEngine(ctx, **({"logits_to_keep": 0} if kw.get("logits_rows") == "all" else {}))
    return lambda: make_engine(ctx, name, **kw)


def trial_groups(specs):
    pair = ("optimized", "optimized:batched_decode=0")
    for spec in specs:
        if spec in pair and all(s in specs for s in pair):
            if spec == pair[0]:
                yield pair
        else:
            yield (spec,)


def replay(make, reqs: list[dict], device: str, timeout_s: float = 90.0) -> dict:
    """One timed replay with a fresh engine and clock. Returns the trial record."""
    eng = make()  # the factory call happens before the clock starts
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n = len(reqs)
    order = sorted(range(n), key=lambda i: (reqs[i]["arrival_ms"], i))
    steady = {i for i in range(n) if reqs[i].get("steady")}
    sched = {i: float(reqs[i]["arrival_ms"]) for i in range(n) if not steady or i in steady}
    held = [i for i in order if i not in sched]
    rid_idx = {reqs[i]["request_id"]: i for i in range(n)}
    tokens = {r["request_id"]: [] for r in reqs}
    commits = {r["request_id"]: [] for r in reqs}
    state = {"trigger": None}
    start_unix_s = time.time()  # align with the Colab GPU clock log
    t0 = time.perf_counter()

    def emit(rid, tok):
        t = (time.perf_counter() - t0) * 1000.0
        if not isinstance(tok, int):
            raise TypeError(f"emit needs a Python int, got {type(tok).__name__}")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if state["trigger"] is None and rid_idx[rid] in steady and len(commits[rid]) == 4:
            state["trigger"] = t

    delivered: set[int] = set()
    peak_mps = 0
    while True:
        if state["trigger"] is not None and held:
            for i in held:
                sched[i] = state["trigger"] + float(reqs[i]["arrival_ms"])
            held = []
        now = (time.perf_counter() - t0) * 1000.0
        due = sorted((i for i in sched if i not in delivered and sched[i] <= now), key=lambda i: (sched[i], i))
        delivered.update(due)
        arrivals = [{"request_id": reqs[i]["request_id"], "arrival_ms": sched[i], "prompt_ids": list(reqs[i]["prompt_ids"]),
                     "output_tokens": reqs[i]["output_tokens"]} for i in due]
        open_work = any(len(tokens[reqs[i]["request_id"]]) < reqs[i]["output_tokens"] for i in delivered)
        if not arrivals and not open_work:
            if len(delivered) == n:
                break
            pending = [sched[i] for i in sched if i not in delivered]
            if pending:  # wait for the next release
                time.sleep(max(0.0, (min(pending) - now) / 1000.0))
            continue
        eng.step(arrivals, emit)
        if device == "mps":
            peak_mps = max(peak_mps, torch.mps.current_allocated_memory())
        if (time.perf_counter() - t0) > timeout_s:
            raise TimeoutError("replay exceeded the 90 s deadline")
    sync(device)
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else peak_mps
    for r in reqs:  # the contract: exactly output_tokens tokens per request
        if len(tokens[r["request_id"]]) != r["output_tokens"]:
            raise RuntimeError(f"{r['request_id']}: emitted {len(tokens[r['request_id']])} of {r['output_tokens']}")
    return {"start_unix_s": start_unix_s, "peak_allocated_mib": peak / 2**20, "token_ids": tokens,
            "scheduled_arrival_ms": {reqs[i]["request_id"]: sched[i] for i in range(n)}, "commit_ms": commits,
            "engine_stats": dict(getattr(eng, "stats", {})),
            # per step: [start ms, duration ms, decode rows, prefill pieces, chunks finished]
            "engine_trace": [[round((a - t0) * 1000, 2), round((b - a) * 1000, 2), *rest]
                             for a, b, *rest in getattr(eng, "trace", [])]}


def p95(xs):
    s = sorted(xs)
    return s[math.ceil(0.95 * len(s)) - 1]


def metrics(rec: dict, reqs: list[dict], oracle_toks: dict) -> dict:
    ids = [r["request_id"] for r in reqs]
    ttft = [rec["commit_ms"][i][0] - rec["scheduled_arrival_ms"][i] for i in ids]
    m = {"exact": sum(rec["token_ids"][i] == oracle_toks[i] for i in ids) / len(ids),
         "makespan_ms": max(rec["commit_ms"][i][-1] for i in ids) - min(rec["scheduled_arrival_ms"][i] for i in ids),
         "p95_ttft_ms": p95(ttft)}
    steady = [r["request_id"] for r in reqs if r.get("steady")]
    if steady:
        m["p95_worst_gap_ms"] = p95([max((b - a for a, b in zip(c, c[1:])), default=0.0)
                                     for c in (rec["commit_ms"][i] for i in steady)])
    m["peak_allocated_mib"] = rec["peak_allocated_mib"]
    return m


def summarize(trials_m: list[dict]) -> dict:
    out = {k: statistics.median(t[k] for t in trials_m) for k in trials_m[0] if k != "exact"}
    out["exact"] = min(t["exact"] for t in trials_m)  # the judge takes the lowest fraction
    out["exact_all_trials"] = all(t["exact"] == 1.0 for t in trials_m)
    return out


def score(summary: dict):
    for wl, rows in summary.items():
        base = rows.get("baseline")
        prim = "p95_worst_gap_ms" if wl == "pressure" else "p95_ttft_ms"
        for m in rows.values():
            if not base:
                continue
            ok = m["exact_all_trials"] and m["makespan_ms"] <= 1.25 * base["makespan_ms"]
            if wl == "pressure":
                ok = ok and m["p95_ttft_ms"] <= 1.25 * base["p95_ttft_ms"]
            m["guards_ok"] = ok
            m["points"] = 20 * min(1, base[prim] / (2 * max(0.001, m[prim]))) if ok else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=ROOT / "benchmark/data/public-inputs.json")
    ap.add_argument("--variants", default="baseline;optimized;optimized:batched_decode=0;ablation")
    ap.add_argument("--workloads", default="burst,pressure")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REV, dtype=torch.float16,
                                                 attn_implementation="sdpa").to(dev).eval()
    ctx = Context(model, dev, eos_id=model.config.eos_token_id if isinstance(model.config.eos_token_id, int) else 151643)
    env = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else dev, "torch": torch.__version__,
           "transformers": transformers.__version__, "target_revision": REV}
    data = json.loads(args.inputs.read_text())
    specs = [s for s in args.variants.split(";" if ";" in args.variants else ",") if s]
    # "optimized:busy=2,order=srpt" contains commas: re-join pieces that are settings
    merged: list[str] = []
    for s in specs:
        if "=" in s.split(":")[0] and merged:
            merged[-1] += "," + s
        else:
            merged.append(s.strip())
    specs = merged
    if "baseline" not in specs:
        specs = ["baseline"] + specs

    results = {"environment": env, "workloads": {}, "summary": {}}
    print(f"{env['gpu']} · torch {env['torch']} · transformers {env['transformers']}", flush=True)
    for wl in [w.strip() for w in args.workloads.split(",") if w.strip()]:
        reqs = data[wl]
        t = time.perf_counter()
        oracle_toks = {r["request_id"]: oracle(model, dev, r["prompt_ids"], r["output_tokens"]) for r in reqs}
        print(f"\n{wl}: oracle ready ({time.perf_counter() - t:.1f} s)", flush=True)
        records = results["workloads"][wl] = {}
        for group in trial_groups(specs):
            makes = {s: factory(ctx, s) for s in group}
            measurements = {s: [] for s in group}
            for spec in group:
                warm = replay(makes[spec], WARMUP, dev)["engine_stats"]
                records[spec] = {"trials": [], "warmup_stats": warm}
            for k in range(args.trials):
                for spec in (group[::-1] if (k + (wl == "pressure")) % 2 else group):
                    rec = replay(makes[spec], reqs, dev)
                    m = metrics(rec, reqs, oracle_toks)
                    records[spec]["trials"].append(rec)
                    measurements[spec].append(m)
                    print(f"  {wl:8s} {spec:30s} trial {k + 1}: " + " · ".join(
                        f"{a} {b:.3f}" if a == "exact" else f"{a} {b:.0f}" for a, b in m.items()), flush=True)
            for spec in group:
                results["summary"].setdefault(wl, {})[spec] = summarize(measurements[spec])
    score(results["summary"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))

    for wl, rows in results["summary"].items():
        prim = "p95_worst_gap_ms" if wl == "pressure" else "p95_ttft_ms"
        print(f"\n{wl.upper()} (median of {args.trials}; primary: {prim})")
        print(f"  {'variant':30s} {'exact':>6s} {'makespan':>9s} {'p95 TTFT':>9s} {'worst gap':>10s} {'peak MiB':>9s}"
              f"  guards  pts/20")
        for spec, m in rows.items():
            gap = f"{m['p95_worst_gap_ms']:.0f}" if "p95_worst_gap_ms" in m else "–"
            print(f"  {spec:30s} {m['exact']:6.3f} {m['makespan_ms']:9.0f} {m['p95_ttft_ms']:9.0f} {gap:>10s} "
                  f"{m['peak_allocated_mib']:9.0f}  {'ok' if m.get('guards_ok') else 'FAIL':6s}  {m.get('points', 0):.1f}")
    print("\nLongest engine steps (median trial): [start ms, duration ms, decode rows, prefill pieces, chunks done]")
    for wl, rows in results["workloads"].items():
        for spec, rec in rows.items():
            tr = rec["trials"][len(rec["trials"]) // 2].get("engine_trace") or []
            if tr:
                top = sorted(tr, key=lambda x: -x[1])[:3]
                print(f"  {wl:8s} {spec:30s} steps {len(tr):4d} · top: {top}")
    print(f"\nraw results: {args.out}")


if __name__ == "__main__":
    main()
