"""Render the README figures with rsvg-convert and FFmpeg."""
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / "results/practice.json").read_text())
INPUTS = json.loads((HERE.parent / "benchmark/data/public-inputs.json").read_text())
INK, MUTED = "#17171c", "#515463"
WIDTH = 1100


def gradient(name, start, end, diagonal=False):
    y = "100%" if diagonal else "0%"
    return (f'<linearGradient id="{name}" x2="100%" y2="{y}">'
            f'<stop stop-color="{start}"/><stop offset="1" stop-color="{end}"/></linearGradient>')


def rect(x, y, w, h, color, radius=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>'


def label(x, y, text, size=20, color=INK, bold=False, anchor="start", spacing=0):
    weight = 700 if bold else 400
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'letter-spacing="{spacing}" fill="{color}" text-anchor="{anchor}">{text}</text>')


def render(parts, height, path, scale=1):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
           f'width="{WIDTH*scale}" height="{height*scale}" font-family="Helvetica Neue,Arial,sans-serif">'
           + "".join(parts) + "</svg>")
    subprocess.run(["rsvg-convert", "-o", path], input=svg.encode(), check=True)


def symbol(x, color, family):
    if family == "burst":
        paths = '<circle cx="0" cy="1" r="14"/><path d="M-4 -17h8 M0 -13v-4 M11 -10l3 -3 M0 1l6 -7"/>'
    else:
        paths = '<path d="M-15 -3v6 M-8 -10v20 M0 -16v32 M8 -8v16 M15 -4v8"/>'
    return (f'<g transform="translate({x} 57)" stroke="{color}" fill="none" '
            f'stroke-width="3.4" stroke-linecap="round">{paths}</g>')


def practice_score():
    import sys
    sys.path.insert(0, str(HERE.parent))
    from colab.verify import score

    results = score(DATA, INPUTS)
    total = sum(row[2] for row in results.values())
    parts = [gradient("score", "#005acc", "#7442ce"),
             gradient("paper", "#e3efff", "#f2edff", True),
             rect(0, 0, WIDTH, 265, "url(#paper)", 38),
             label(44, 60, "Public practice latency", 29, INK, True, spacing=-0.7),
             label(40, 171, f"{total:g}", 116, "url(#score)", True, spacing=-5),
             label(190, 168, "/ 40", 50, MUTED, True, spacing=-2),
             label(46, 221, "Visit 7  ·  NVIDIA T4", 22, MUTED),
             rect(437, 40, 2, 185, "#d2d9eb")]
    for y, family, name, color in [(81, "burst", "Burst", "#0868d1"),
                                   (178, "pressure", "Streaming Pressure", "#7140cd")]:
        points = results[family][2]
        parts.extend([label(494, y, name, 25, INK, True),
                      label(1051, y, f"{points:g} / 20", 25, color, True, "end"),
                      rect(494, y+18, 557, 16, "#dce0ef", 8),
                      rect(494, y+18, 557*points/20, 16, color, 8)])
    render(parts, 265, HERE / "score.png", 2)


def simulated_score():
    report = json.loads((HERE.parent / "results/simulation.json").read_text())
    estimate = report["estimates"]["shared_prefill"]
    parts = [gradient("score", "#005acc", "#7442ce"),
             gradient("paper", "#e3efff", "#f2edff", True),
             rect(0, 0, WIDTH, 265, "url(#paper)", 38),
             label(44, 60, "Synthetic latency estimate", 28, INK, True, spacing=-0.7),
             label(40, 165, f"{estimate['total']:.2f}", 88, "url(#score)", True, spacing=-4),
             label(282, 163, "/ 40", 40, MUTED, True, spacing=-2),
             label(46, 221, f"{report['traces_per_family']*2:,} generated traces", 22, MUTED),
             rect(437, 40, 2, 185, "#d2d9eb")]
    for y, family, name, color in [(81, "burst", "Burst", "#0868d1"),
                                   (178, "pressure", "Streaming Pressure", "#7140cd")]:
        points = estimate[family]
        parts.extend([label(494, y, name, 25, INK, True),
                      label(1051, y, f"{points:.2f} / 20", 25, color, True, "end"),
                      rect(494, y+18, 557, 16, "#dce0ef", 8),
                      rect(494, y+18, 557*points/20, 16, color, 8)])
    render(parts, 265, HERE / "simulation.png", 2)


def comparison():
    parts = []
    for x, family, title, metric, color, end, tint in [
        (0, "burst", "Time to first token", "p95_ttft_ms", "#005cc9", "#008bdb", "#dfedff"),
        (562, "pressure", "Worst token gap", "p95_worst_gap_ms", "#6834cb", "#a04de7", "#eee3ff"),
    ]:
        summary = DATA["summary"][family]
        base, fast = (summary[v][metric] for v in ("baseline", "optimized"))
        fill = f"url(#{family})"
        parts += [gradient(family, color, end), gradient(family+"bg", tint, "#f7f8fb", True),
                  rect(x, 0, 538, 362, f"url(#{family}bg)", 40),
                  symbol(x+53, color, family),
                  label(x+84, 66, title, 28, INK, True, spacing=-0.7),
                  label(x+36, 164, f"{1-fast/base:.1%}", 89, fill, True, spacing=-4),
                  label(x+300, 161, "lower", 32, color, True, spacing=-1)]
        for y, name, value, paint in [(220, "Baseline", base, "#9ca6b7"),
                                       (288, "Optimized", fast, fill)]:
            text = f"{value/1000:.2f} s" if family == "burst" else f"{value:.0f} ms"
            parts += [label(x+40, y, name, 22, MUTED if value == base else color, True),
                      label(x+498, y, text, 23, INK, True, "end"),
                      rect(x+40, y+13, 458*value/base, 15, paint, 7.5)]
    render(parts, 362, HERE / "latency.png", 2)


def scheduler():
    """Illustrative budgets from ExactEngine.step, in milliseconds."""
    blue, purple = "#0066c8", "#7040bc"
    parts = [rect(0, 0, WIDTH, 296, "#f6f7fa", 36),
             label(43, 56, "One scheduling step", 30, INK, True, spacing=-0.8),
             label(950, 54, "110 ms target", 21, MUTED, True, "end"),
             '<path d="M965 39V258" stroke="#9298a7" stroke-width="2" stroke-dasharray="5 6"/>']
    for y, elapsed in [(87, 60), (184, 95)]:
        budget = max(20, 110-elapsed)
        split = 41 + elapsed*8.4
        parts += [rect(41, y, elapsed*8.4-4, 67, "#dcecff", 20),
                  rect(split+4, y, budget*8.4-4, 67, "#ece4fc", 20),
                  label((41+split)/2, y+42, f"Decode  {elapsed} ms", 23, blue, True, "middle"),
                  label(split+budget*4.2+2, y+42, f"Prefill  {budget} ms", 22, purple, True, "middle")]
    parts.append('<path d="M965 174V196 M965 239V262" stroke="#7040bc" stroke-width="2.5"/>')
    render(parts, 296, HERE / "scheduler.png", 2)


def burst_waits():
    """Median time from release to first commit for each public request."""
    from statistics import median

    runs = DATA["workloads"]["burst"]
    requests = [r["request_id"] for r in INPUTS["burst"]]
    variants = [("baseline", "Baseline", "#767f95"), ("optimized", "Optimized", "#006bd9")]
    waits = {}
    for variant, _, _ in variants:
        trials = runs[variant]["trials"]
        waits[variant] = [
            median(t["commit_ms"][rid][0] - t["scheduled_arrival_ms"][rid] for t in trials)/1000
            for rid in requests
        ]

    parts = [rect(0, 0, WIDTH, 432, "#f6f7fa", 36),
             label(42, 56, "Wait for the first token", 30, INK, True, spacing=-0.8)]
    for x, (_, name, color) in zip((707, 879), variants):
        parts += [rect(x, 40, 16, 16, color, 8), label(x+26, 56, name, 22, color, True)]

    tick = max(1, math.ceil(max(map(max, waits.values()))/5))
    for n in range(6):
        y = 340 - n*49
        parts += [rect(100, y, 954, 1.5, "#dce0e9"),
                  label(82, y+7, f"{tick*n} s", 20, MUTED, anchor="end")]
    for k, rid in enumerate(requests):
        x = 135 + k*884/(len(requests)-1)
        ys = [340 - 49*waits[v][k]/tick for v, _, _ in variants]
        parts += [rect(x-3, min(ys), 6, abs(ys[1]-ys[0]), "#cad6e7", 3),
                  label(x, 389, rid, 21, MUTED, anchor="middle")]
        for side, y, (_, _, color) in zip((-1, 1), ys, variants):
            offset = 10*side if abs(ys[0]-ys[1]) < 18 else 0
            parts.append(rect(x+offset-9, y-9, 18, 18, color, 9))
    render(parts, 432, HERE / "burst.png", 2)


def replay():
    ids = [r["request_id"] for r in INPUTS["pressure"] if r.get("steady")]
    runs = DATA["workloads"]["pressure"]
    streams = [[runs[v]["trials"][1]["commit_ms"][i] for i in ids]
               for v in ("baseline", "optimized")]
    finish = [max(row[-1] for row in group) for group in streams]
    seconds = math.ceil(max(finish)/1000)

    def frame(now):
        parts = [gradient("fast", "#469dff", "#59e1da"),
                 gradient("slow", "#7e839b", "#b6bdd0"),
                 rect(0, 0, WIDTH, 410, "#18191e", 40),
                 label(46, 67, "Tokens delivered", 37, "#fafaff", True, spacing=-1.2),
                 rect(880, 26, 174, 56, "#2b2c34", 28)]
        done = now >= max(finish)
        clock = "Complete" if done else f"{now/1000:.2f} s"
        parts.append(label(967, 63, clock, 25, "#e9eaf2", True, "middle"))
        for i, (y, name, paint, accent) in enumerate([
                (124, "Baseline", "url(#slow)", "#c0c6d9"),
                (270, "Optimized", "url(#fast)", "#64e3dc")]):
            group = streams[i]
            count = sum(t <= now for row in group for t in row)
            total = sum(map(len, group))
            parts += [label(46, y+27, name, 26, "#f7f7fb", True, spacing=-0.5),
                      label(46, y+66, f"{count} / {total}", 26, accent, True)]
            for j, row in enumerate(group):
                top = y + 23*j
                width = 600*sum(t <= now for t in row)/len(row)
                parts.append(rect(242, top, 600, 14, "#32343e", 7))
                if width:
                    parts.append(rect(242, top, width, 14, paint, 7))
            if now >= finish[i]:
                parts += [label(1052, y+39, f"{finish[i]/1000:.2f} s", 34, accent, True, "end", -1),
                          label(1052, y+70, "Finished", 20, "#bac0cf", anchor="end")]
            else:
                parts.append(label(1052, y+51, f"{count/total:.0%}", 34, accent, True, "end", -1))
        return parts

    render(frame(finish[1]), 410, HERE / "streams.png", 2)
    with TemporaryDirectory() as tmp:
        # 100 ms of trace time per 50 ms of playback. Hold the final frame.
        for i in range(seconds*10+1):
            render(frame(i*100), 410, Path(tmp) / f"{i:04}.png")
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", "20",
            "-i", str(Path(tmp) / "%04d.png"), "-filter_complex",
            "split[a][b];[a]palettegen=reserve_transparent=1[p];[b][p]paletteuse=dither=none",
            "-loop", "0", "-final_delay", "200", str(HERE / "streams.gif")
        ], check=True)


if __name__ == "__main__":
    practice_score()
    simulated_score()
    comparison()
    scheduler()
    burst_waits()
    replay()
