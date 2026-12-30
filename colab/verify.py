"""Recompute public practice latency from recorded token IDs and host timestamps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def p95(values):
    return sorted(values)[math.ceil(len(values)*0.95)-1]


def measure(trial, requests, reference):
    tokens = trial["token_ids"]
    commits = trial["commit_ms"]
    releases = trial["scheduled_arrival_ms"]
    ids = {r["request_id"] for r in requests}
    require(set(tokens) == set(commits) == set(releases) == ids, "Request IDs differ")
    require(tokens == reference, "Output differs from the recorded baseline")
    waits, gaps = [], []
    for request in requests:
        rid = request["request_id"]
        times = commits[rid]
        require(len(times) == len(tokens[rid]) == request["output_tokens"], rid + " length")
        require(times == sorted(times) and times[0] >= releases[rid], rid + " timing")
        waits.append(times[0] - releases[rid])
        if request.get("steady"):
            gaps.append(max(b-a for a, b in zip(times, times[1:])))
    span = max(c[-1] for c in commits.values()) - min(releases.values())
    require(span <= 90000, "Commit span exceeds deadline")
    return p95(waits), p95(gaps) if gaps else None, span


def score(data, inputs):
    results = {}
    for family in ("burst", "pressure"):
        runs = data["workloads"][family]
        ref = runs["baseline"]["trials"][0]["token_ids"]
        metrics = {}
        for variant in ("baseline", "optimized"):
            trials = runs[variant]["trials"]
            require(len(trials) == 3, "Expected three trials")
            rows = [measure(t, inputs[family], ref) for t in trials]
            require(data["summary"][family][variant]["exact_all_trials"], "Oracle check failed")
            metrics[variant] = [median(col) if col[0] is not None else None for col in zip(*rows)]
        base, fast = metrics["baseline"], metrics["optimized"]
        index = int(family == "pressure")
        eligible = fast[2] <= 1.25*base[2] and (not index or fast[0] <= 1.25*base[0])
        points = 20*min(1, base[index]/(2*max(0.001, fast[index]))) if eligible else 0
        results[family] = (base[index], fast[index], points)
    return results


def archived():
    upload = (HERE / "playground-colab.zip").read_bytes()
    require(hashlib.sha256(upload).hexdigest() == "176abc83af878b715144843fcc723aafec4e1c612ced4d7ce3240af1fcca991b",
            "Cleaned upload differs")
    with ZipFile(HERE / "t4-results-7.zip") as results:
        status = json.loads(results.read("visit7.json"))
        require(status["complete"] and not status["issues"], "Incomplete run")
        digest = "59e1244bbb40e2e6405ae5c0fa6ce046a1c4086319872c2fdaf329dabf11cc6a"
        require(digest == status["submission_sha256"], "Adapter hash differs")
        raw = results.read("practice-t4.json")
        require(raw == (ROOT / "results/practice.json").read_bytes(), "Published JSON differs from archive")
        return json.loads(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("practice", nargs="?", type=Path, help="Check a fresh run instead of the archive")
    path = parser.parse_args().practice
    data = json.loads(path.read_text()) if path else archived()
    inputs = json.loads((ROOT / "benchmark/data/public-inputs.json").read_text())
    results = score(data, inputs)
    for family, (base, fast, points) in results.items():
        print(f"{family:9} {base:8.2f} ms -> {fast:8.2f} ms   {points:.2f}/20")
    print(f"Public practice latency   {sum(r[2] for r in results.values()):.2f}/40")
    print("All optimized sequences match the recorded baseline. Official judging uses private traces.")
