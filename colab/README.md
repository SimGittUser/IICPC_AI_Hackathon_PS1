# Visit 7 · Public T4 benchmark

[Open in Colab](https://colab.research.google.com/github/SimGittUser/IICPC_AI_Hackathon_PS1/blob/main/colab/verify.ipynb) · [Colab upload](playground-colab.zip) · [Original results](t4-results-7.zip) · [Raw timestamps](../results/practice.json)

![Public practice latency score, 40 out of 40. Burst and Streaming Pressure each earned 20 out of 20.](../figures/score.png)

This is a public practice calculation. IICPC determines the official score using private traces, the report and the live check.

## Verify the result

**Without a GPU**, run the first code cell in [the notebook](verify.ipynb) or run the following from the repository root.

```bash
python colab/verify.py
```

The script checks the cleaned ZIP digest, the logged adapter hash and archived JSON, compares all optimized tokens to the recorded baseline and recomputes the latency scores from three trials. It relies on the recorded oracle checks. Each workload earns up to 20 points when the latency and correctness guards pass. A twofold speedup reaches the cap.

**For a fresh measurement**, select a hosted T4 in Colab and run all cells. The notebook uses the cleaned upload, installs the pinned environment, runs the independent oracle and downloads a new results ZIP. Timings vary.

## Synthetic traces

[38.83/40 estimated latency](../simulation/) across 1,000 generated traces. The first notebook cell also runs this CPU simulation.

## Why Visit 7

Among complete archived practice runs, Visit 7 had the lowest median latency on both workloads. All four runs below matched the recorded baseline.

| Visit | Burst p95 first token | Pressure p95 worst gap | Public latency |
| --- | ---: | ---: | ---: |
| 2 | 4,420 ms | 180 ms | 36.24 / 40 |
| 4 | 4,050 ms | 161 ms | 40 / 40 |
| 5 | 3,370 ms | 160 ms | 40 / 40 |
| **7** | **2,409 ms** | **147 ms** | **40 / 40** |

Visit 3 has a written summary only. Visits 1, 6 and 8 tested individual components. Visit 8 measured stacked prefill without replaying both workloads.

The upload omits source comments. We compared the Python syntax trees and CUDA instructions with the [original upload](https://github.com/SimGittUser/IICPC_AI_Hackathon_PS1/blob/2dcf1ba75881d9da1943017e7c384189cca6432b/colab/playground-colab.zip). The recorded hashes refer to that original. The results ZIP is unchanged. The repository root contains the cleaned judge adapter and a shorter [practice command](../README.md#reproduce-the-run).
