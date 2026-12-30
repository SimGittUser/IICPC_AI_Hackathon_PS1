# Synthetic latency estimate

![Estimated latency score of 38.83 out of 40 from 1,000 generated traces](../figures/simulation.png)

The simulator generates **500 Burst and 500 Streaming Pressure traces** using seed 73 and a separate topic seed of 74. It predicts commit times from [Visit 7 T4 timings](../colab/t4-results-7.zip). It assumes exact tokens and has no access to IICPC's private inputs.

Run from the repository root with Python 3.12. No GPU or model download is needed.

```bash
python simulation/estimate.py
```

The [estimator](estimate.py) uses the scheduler simulator in the Colab ZIP. It compares each trace against a simulated FIFO baseline, applies the latency guards and averages the points within each family. The main estimate uses a common prefill cost across the two decode configurations because they share the same prefill implementation.

| Timing assumptions | Estimated latency points |
| --- | ---: |
| Shared prefill calibration | **38.83 / 40** |
| Separate prefill calibration | 39.11 / 40 |
| Raw T4 operation timings | 39.17 / 40 |
| Slower optimized kernels | 37.88 / 40 |

The earlier 38.78 estimate came from a tuning set of 300 traces per family. The table uses a separate set of generated traces. On the public Pressure trace, the shared model predicted a 122 ms worst gap versus 147 ms measured. The simulator can underestimate stalls.

[Full precision results](../results/simulation.json) · [Measured public results](../colab/)
