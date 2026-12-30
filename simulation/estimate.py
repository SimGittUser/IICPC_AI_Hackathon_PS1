"""Estimate latency on generated traces using Visit 7 T4 operation timings."""
from copy import deepcopy
import json
from pathlib import Path
import random
from statistics import median, mean
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "colab/playground-colab.zip"))
import sim

with ZipFile(ROOT / "colab/t4-results-7.zip") as archive:
    BENCH = json.loads(archive.read("costs-Tesla-T4.json"))
    PRACTICE = json.loads(archive.read("practice-t4.json"))
sim.ROOT = ROOT / "benchmark/data"
PUBLIC = sim.public()
CURRENT = sim.POLICIES["batched"]


def calibrate():
    # The two paths ran at different clocks, even in the alternating test. Estimate
    # each path separately, then repeat with raw timings as a sensitivity check.
    ratios = {k: [] for k in ("hf", "batched", "streams", "pre_on", "pre_off")}
    for kind, reqs in PUBLIC.items():
        pred = sim.run(sim.SimBaseline(sim.Costs(BENCH, graphs=False)), reqs)
        ratios["hf"].append(PRACTICE["summary"][kind]["baseline"]["makespan_ms"] / pred["makespan_ms"])
        prefixes = {tuple(r["prompt_ids"][:n]) for r in reqs for n in range(128, r["P"]+1, 128)}
        full = sum(BENCH["core_prefill"]["True"][f"{len(p)-128}+128"] for p in prefixes)
        for spec, mode, pre in [("optimized", "batched", "pre_on"), ("optimized:batched_decode=0", "streams", "pre_off")]:
            for t in PRACTICE["workloads"][kind][spec]["trials"]:
                st = t["engine_stats"]
                assert st["prefill_chunks"] == len(prefixes) and not st["partial_graph_chunks"]
                ratios[pre].append(st["prefill_ms"] / full)
                # The recorded step only gives row count. Proxy for mixed context lengths as on visit 5.
                prediction = sum(BENCH["core_decode"][mode][f"{b}x512"] for _, _, b, _, _ in t["engine_trace"] if b)
                ratios[mode].append(st["decode_ms"] / prediction)
    return {k: median(v) for k, v in ratios.items()}


class Model(sim.SimExact):
    """Include the 29 pieces per chunk and timing estimate used in submission.py."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unit = 33 / 29

    def _layer_prefill(self, t, budget, commit, L=29, one_chunk=False):
        left = max(1, int(budget / self.unit))
        start, issued = t, 0
        while left:
            r = self.inflight or self._pick()
            if r is None:
                break
            self.inflight = r
            n = min(sim.CHUNK, r.P - r.pre)
            pieces = min(left, L - r.layers)
            t += pieces * self.c.core_prefill(r.pre, n) / L
            left -= pieces
            issued += pieces
            r.layers += pieces
            if r.layers == L:
                r.layers, self.inflight = 0, None
                self._finish(r, n, t, commit)
                if one_chunk:
                    break
        if issued:
            self.unit = .8*self.unit + .2*(t-start)/issued
        return t


def run(factors, samples):
    data = deepcopy(BENCH)
    for key, cost in data["core_decode"]["batched"].items():
        if key.startswith("1x"):
            cost = mean(BENCH["core_decode"][m][key] * factors[m] for m in ("batched", "streams"))
        else:
            cost *= factors["batched"]
        data["core_decode"]["batched"][key] = cost
    for key in data["core_prefill"]["True"]:
        data["core_prefill"]["True"][key] *= factors["pre_on"]
    costs = sim.Costs(data, streams=True, pgraphs=True, batched_decode=True)
    baseline = sim.Costs(BENCH, graphs=False, hf_scale=factors["hf"])
    report = {}
    for family, traces in samples.items():
        points = []
        for trace in traces:
            ref = sim.run(sim.SimBaseline(baseline), trace)
            estimate = sim.run(Model(costs, **CURRENT), trace)
            points.append(sim.points(family, ref, estimate))
        report[family] = mean(points)
    report["total"] = sum(report.values())
    return report


def main():
    rng, topics = random.Random(73), random.Random(74)
    samples = {}
    for family, generate in (("burst", sim.random_burst), ("pressure", sim.random_pressure)):
        traces = [generate(rng) for _ in range(500)]
        sim.add_topics(traces, topics)
        samples[family] = traces
    factors = calibrate()
    shared = dict(factors, pre_on=mean([factors["pre_off"], factors["pre_on"]]))
    scenarios = {"shared_prefill": shared, "separate_prefill": factors,
                 "raw": {k: 1.0 for k in factors},
                 "slower": dict(shared, batched=1.1, streams=1.15, pre_on=1.1)}
    report = {"seed": 73, "traces_per_family": 500, "estimates": {}}
    for name, settings in scenarios.items():
        result = run(settings, samples)
        report["estimates"][name] = result
        print(f"{name:20} {result['total']:.2f}/40")
    print("Synthetic latency only. Correct outputs assumed.")
    if "--save" in sys.argv:
        (ROOT / "results/simulation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
