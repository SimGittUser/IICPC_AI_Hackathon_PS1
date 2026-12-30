"""Check every logit against a single-request Transformers forward.

The mixed trace exercises queueing, partial chunks, repeated prompts and
unequal output budgets. On CUDA, also test all short prefill lengths.
Use --fake-graphs on CPU or MPS to check replay logic without CUDA.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

import submission
from submission import CHUNK, make_engine

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID, REV = "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"


class Ctx:
    def __init__(self, model, device):
        self.target, self.device, self.eos_id, self.max_active = model, device, 151643, 8


def trace() -> list[dict]:
    pub = json.loads((ROOT / "benchmark/data/public-inputs.json").read_text())
    src = pub["pressure"][4]["prompt_ids"] + pub["burst"][1]["prompt_ids"]
    spec = [  # (prompt length, output tokens, release step)
        (1, 9, 0), (7, 64, 0), (128, 12, 0), (129, 33, 0), (300, 5, 1), (768, 16, 1), (255, 48, 2), (64, 1, 2),
        (511, 20, 3), (2, 40, 5), (700, 24, 5), (127, 30, 9), (256, 17, 9), (640, 8, 12),
    ]
    reqs = [{"request_id": f"x{i}", "prompt_ids": src[i * 7:i * 7 + n], "output_tokens": o, "step": s}
            for i, (n, o, s) in enumerate(spec)]
    reqs.append({"request_id": "rep", "prompt_ids": list(reqs[3]["prompt_ids"]), "output_tokens": 33, "step": 6})
    reqs.append({"request_id": "rep768", "prompt_ids": list(reqs[5]["prompt_ids"]), "output_tokens": 64, "step": 13})
    # prefix reuse: chunk-aligned prefixes, a prompt ending on a shared chunk, identical twins arriving
    # together, a twin of a long-finished request, followers that need more tokens than their source
    p = {r["request_id"]: r["prompt_ids"] for r in reqs}
    extra = [("short", p["x5"][:128], 3, 2), ("pfx256", p["x5"][:256], 10, 7),
             ("pfx384+", p["x5"][:384] + p["x10"][:50], 12, 8), ("twin", list(p["x8"]), 25, 3),
             ("rep1", list(p["x7"]), 1, 4), ("ext", p["x2"] + p["x4"][:100], 6, 10), ("late", list(p["x0"]), 12, 14)]
    for rid, ids, o, s in extra:
        reqs.append({"request_id": rid, "prompt_ids": list(ids), "output_tokens": o, "step": s})
    for r in reqs:
        r["arrival_ms"] = 0.0
    return reqs


@torch.inference_mode()
def reference(model, ids, n_out, dev, keep_all=False):
    """HF alone: logits rows for every output position, and (for info) the first row with lm_head on the whole chunk."""
    cache = DynamicCache(config=model.config)
    for lo in range(0, len(ids), CHUNK):
        out = model(input_ids=torch.tensor([ids[lo:lo + CHUNK]], device=dev), past_key_values=cache, use_cache=True,
                    logits_to_keep=0 if keep_all else 1)
    rows = [out.logits[0, -1].clone()]
    for _ in range(n_out - 1):
        out = model(input_ids=torch.tensor([[int(rows[-1].argmax())]], device=dev), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        rows.append(out.logits[0, -1].clone())
    return rows


def run_engine(ctx, reqs, **kw):
    eng = make_engine(ctx, "optimized", record_logits=True, **kw)
    got: dict[str, list[int]] = {r["request_id"]: [] for r in reqs}
    step = 0
    while True:
        arrivals = [r for r in reqs if r["step"] == step]
        eng.step(arrivals, lambda rid, t: got[rid].append(t))
        step += 1
        if step > max(r["step"] for r in reqs) and not eng.has_work():
            break
    return got, eng


def compare(reqs, ref, got, eng, label):
    bad, same, total = [], 0, 0
    for r in reqs:
        rid = r["request_id"]
        want = [int(x.argmax()) for x in ref[rid]]
        rows = eng.logits[rid]
        eq = [same_bits(a, b) for a, b in zip(ref[rid], rows)]
        same += sum(eq)
        total += len(ref[rid])
        if got[rid] != want or not all(eq) or len(rows) != len(ref[rid]):
            k = next((i for i, e in enumerate(eq) if not e), len(eq))
            bad.append(f"{rid}@{k}" + ("" if got[rid] == want else " (TOKENS differ)"))
    ok = not bad
    st = eng.stats
    reuse = (f" · reuse: {st.get('prefix_hits', 0)} hits, {st.get('reused_chunks', 0)} chunks, "
             f"{st.get('reused_first_tokens', 0)} first tokens, {st.get('followed_tokens', 0)} followed")
    print(f"   {label:28s} logits bit-identical {same}/{total} · requests exact {len(reqs) - len(bad)}/{len(reqs)}"
          + ("" if ok else f" · first diffs: {', '.join(bad[:6])}") + reuse)
    return {"label": label, "logits_identical": same, "logits_total": total, "bad": bad, "ok": ok,
            "stats": {k: v for k, v in eng.stats.items()}}


class FakeGraph:
    """Stands in for a CUDA graph off CUDA: replay() calls the piece it would have recorded."""

    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()


class FakeGEMV:
    """Test the grouped pieces and buffer routing on Mac using the original row math."""

    def linear(self, module, xs, ys):
        assert 2 <= len(xs) == len(ys) <= 8
        for x, y in zip(xs, ys):
            y.copy_(module(x))


def same_bits(a, b):
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
def decode_sweep(rt, reqs):
    """Vary group sizes, order and KV lengths while switching batching off and on per step."""
    sizes = [1, 8, 3, 7, 2, 6, 4, 5, 1, 5, 4, 6, 2, 7, 3, 8]
    pos, tokens = [], []
    for slot, req in enumerate(reqs[:8]):
        ids = req["prompt_ids"]
        for start in range(0, len(ids), CHUNK):
            last = start + CHUNK >= len(ids)
            logits = rt.prefill(slot, ids[start:start+CHUNK], start, last, graphs=True)
        pos.append(len(ids))
        tokens.append(int(logits.argmax()))

    passed = 0
    for step, b in enumerate(sizes):
        slots = [(step + 3 * i) % 8 for i in range(b)]
        rows = [(s, tokens[s], pos[s]) for s in slots]
        written = [t[s, :, pos[s]] for t in rt.kv.k + rt.kv.v for s in slots]

        def run(enabled):
            for row in written:
                row.fill_(float("nan"))
            rt.decoder.logits.fill_(float("nan"))
            rt.decoder.tok.fill_(-1)
            out = rt.decode(rows, graphs=True, streams=True, batched_decode=enabled)
            return out, rt.decoder.logits[:b].clone(), torch.stack(written), rt.decoder.used_batch

        want, logits, kv, off = run(False)
        got, actual, new_kv, on = run(True)
        checks = {"path": not off and on == (b > 1), "tokens": want == got,
                  "logits": same_bits(logits, actual), "kv": same_bits(kv, new_kv),
                  "written": bool(torch.isfinite(new_kv).all() and torch.isfinite(actual).all())}
        if not all(checks.values()):
            print(f"decode sweep failed at step {step}, batch_size={b}: {checks}")
            return dict(ok=False, step=step, rows=rows, checks=checks, passed=passed, sizes=sizes)
        for s, token in zip(slots, got):
            tokens[s] = token
            pos[s] += 1
        passed += b
    print(f"decode sweep: {passed}/{sum(sizes)} rows bit-identical, including logits and K/V")
    return dict(ok=True, sizes=sizes, passed=passed)


@torch.inference_mode()
def partial_sweep(rt):
    """Compare real replay against eager, including every layer's newly written KV rows."""
    ids = json.loads((ROOT / "benchmark/data/public-inputs.json").read_text())["pressure"][4]["prompt_ids"]
    assert len(ids) >= 640 + CHUNK - 1
    cases = [(start, n) for start in (0, 128, 640) for n in range(1, CHUNK) if start + n <= rt.kv.max_len]
    slot = 0
    prefix = 0
    for passed, (start, n) in enumerate(cases):
        # Build the shared history once, overwriting any earlier test tails with full chunks.
        while prefix < start:
            rt.prefill(slot, ids[prefix:prefix + CHUNK], prefix, False)
            prefix += CHUNK
        rows = [t[slot, :, start:start + n] for t in rt.kv.k + rt.kv.v]

        def run(graphs):
            # An omitted write must not inherit the expected result from the eager pass.
            for row in rows:
                row.fill_(float("nan"))
            logits = rt.prefill(slot, ids[start:start + n], start, True, graphs=graphs)
            return logits.clone(), torch.stack(rows)

        want, kv = run(False)
        got, replay_kv = run(True)
        checks = {"replay": rt.prefiller.used_partial_graph, "logits": same_bits(want, got),
                  "kv": same_bits(kv, replay_kv)}
        if not all(checks.values()):
            print(f"partial sweep: failed n={n}, start={start}, {checks}, graph_error={rt.graph_error}")
            return {"ok": False, "passed": passed, "total": len(cases), "n": n, "start": start, **checks}
    print(f"partial sweep: {len(cases)}/{len(cases)} bit-identical")
    return {"ok": True, "passed": len(cases), "total": len(cases)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake-graphs", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--partial-sweep", action="store_true", help="require the CUDA sweep (automatic on CUDA)")
    args = ap.parse_args()
    fake = args.fake_graphs
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.partial_sweep and dev != "cuda":
        ap.error("--partial-sweep requires CUDA")
    dtype = torch.float32 if dev == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REV, dtype=dtype, attn_implementation="sdpa")
    model = model.to(dev).eval()
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"{gpu} · torch {torch.__version__}")
    ctx = Ctx(model, dev)
    if fake and dev != "cuda":
        submission.capture_pieces = lambda pieces, warm, stream=None, pool=None: (warm(), [FakeGraph(f) for f in pieces])[1]
        submission._load_batched_kernels = lambda info: FakeGEMV()
        submission.get_runtime(model, dev, ctx.max_active, submission.KV_SLOTS_PER_ACTIVE * ctx.max_active).graphs_supported = True
    reqs = trace()
    ref = {r["request_id"]: reference(model, r["prompt_ids"], r["output_tokens"], dev) for r in reqs}
    out = {"gpu": gpu, "torch": torch.__version__, "runs": []}

    print("\nEngine vs HF alone (every logits row):")
    whole = {"slice_ms": None, "step_ms": None}  # whole chunks per step (no layer split)
    runs = [({"graphs": False, "streams": False, "prefix": False, **whole}, "eager pieces, no prefix reuse"),
            ({"graphs": False, "streams": False, **whole}, "eager pieces"),
            ({"graphs": True, "streams": True, "batched_decode": False}, "CUDA graphs + streams, batching off"),
            ({"graphs": True, "streams": True, "follow": False}, "CUDA graphs + streams, prefix w/o follow"),
            ({"graphs": False, "streams": True}, "eager + streams + split prefill"),
            ({"graphs": True, "streams": False, **whole}, "CUDA graphs"),
            ({"graphs": True, "streams": True, "overlap": True, **whole}, "CUDA graphs + streams + overlap"),
            ({"graphs": True, "streams": True}, "CUDA graphs + streams + split prefill"),
            ({"graphs": True, "streams": True, "partial_graphs": False}, "CUDA graphs + streams, eager tails"),
            ({"graphs": True, "streams": True}, "CUDA graphs + streams + split prefill (again)"),
            ({"graphs": True, "streams": True, "batched_decode": False}, "CUDA graphs + streams, batching disabled after capture"),
            ({"graphs": True, "streams": True, "slice_ms": 3.0, "step_ms": None, "idle_chunks": 8,
              "prefill_order": "srpt"}, "graphs, other schedule (tiny slices)")]
    for kw, label in runs:
        if kw.get("graphs") and dev != "cuda" and not fake:
            continue
        if kw.get("graphs") and dev != "cuda":
            label = label.replace("CUDA graphs", "fake graphs") + " (logic only)"
        got, eng = run_engine(ctx, reqs, **kw)
        res = compare(reqs, ref, got, eng, label)
        count = eng.stats["partial_graph_chunks"]
        expect_tails = kw["graphs"] and kw.get("partial_graphs", True)
        expect_batch = kw["graphs"] and kw.get("batched_decode", True)
        sizes = eng.stats["batched_decode_sizes"]
        histogram = {}
        if expect_batch:
            for _, _, b, _, _ in eng.trace:
                if b > 1:
                    histogram[b] = histogram.get(b, 0) + 1
        if (expect_batch != bool(sizes) or sizes != histogram or eng.batched_decode != expect_batch
                or eng.stats["batched_decode_rows"] != sum(b * n for b, n in histogram.items())
                or eng.stats["batched_decode_steps"] != sum(histogram.values())):
            print(f"      batched replay check failed: expected {histogram}, got {sizes}")
            res["ok"] = False
        if kw["graphs"]:
            print(f"      partial graph chunks: {count}, capture: {eng.rt.capture_s:.2f} s, grouped steps: {sizes}")
        if (kw["graphs"] and not eng.graphs) or eng.rt.graph_error or bool(count) != expect_tails:
            print(f"      graph check failed: {eng.rt.graph_error or 'unexpected replay count'}")
            res["ok"] = False
        out["runs"].append(res)
        del got, eng

    rt = submission.get_runtime(model, dev, ctx.max_active, submission.KV_SLOTS_PER_ACTIVE * ctx.max_active)
    if dev == "cuda" or fake:
        out["batch_build"] = rt.decoder.batch_build
        out["decode_sweep"] = decode_sweep(rt, reqs)
    if dev == "cuda":
        out["partial_sweep"] = partial_sweep(rt)

    # informational: does lm_head on the whole last chunk give different first-token logits here?
    diff_bits = diff_tok = 0
    for r in reqs:
        a = ref[r["request_id"]][0]
        b = reference(model, r["prompt_ids"], 1, dev, keep_all=True)[0]
        diff_bits += not torch.equal(a, b)
        diff_tok += int(a.argmax()) != int(b.argmax())
    print(f"\nFirst-token logits, lm_head on last row vs whole chunk: bits differ for {diff_bits}/{len(reqs)} "
          f"requests, argmax differs for {diff_tok}/{len(reqs)}")
    out["first_token_logits_rows"] = {"bits_differ": diff_bits, "argmax_differ": diff_tok, "requests": len(reqs)}

    path = args.out or ROOT / "results" / f"core-{re.sub(r'[^A-Za-z0-9]+', '-', gpu).strip('-')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str))
    print(f"\nwritten: {path}")
    ok = all(r["ok"] for r in out["runs"]) and all(out.get(k, {}).get("ok", True)
                                                  for k in ("partial_sweep", "decode_sweep"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
