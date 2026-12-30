# Drafts on Two Clocks

**IICPC AI Hackathon · Algorithmic Inference & LLM Theory**

We schedule new prompts around active streams on a single NVIDIA T4. Every request matched greedy Qwen2.5-1.5B in all **24 public practice trials**.

![Burst p95 time to first token fell 71.2%. Streaming Pressure p95 worst gap fell 61.3%.](figures/latency.png)

*Median p95 across three trials per variant.*

[**Public practice latency · 40/40**](colab/) · [Verify in Colab](https://colab.research.google.com/github/SimGittUser/IICPC_AI_Hackathon_PS1/blob/main/colab/verify.ipynb) · [Colab ZIP](colab/playground-colab.zip) · [Raw results](results/practice.json)

[**Synthetic latency estimate · 38.83/40**](simulation/) across 1,000 generated traces.

## How the scheduler works

We admit up to eight requests in arrival order. Each step serves active streams first, then spends the remaining budget processing the oldest waiting prompt.

![Two examples of the scheduler budget. A 60 ms decode leaves 50 ms for prefill. A 95 ms decode still reserves 20 ms for prefill.](figures/scheduler.png)

The [scheduler](submission.py#L802) can pause prefill between layers. Its 20 ms minimum prefill budget lets new prompts progress even when a step runs past the 110 ms target.

## Burst

The largest gains came late in the queue. Request **b11** waited **2.41 s** for its first token, down from **8.36 s**. Each pair shows the median wait from arrival across three trials.

![Median wait for each of the 12 Burst requests. Baseline and optimized waits start close together and diverge toward the end of the queue.](figures/burst.png)

## Streaming Pressure

At **5.33 s** in trial 2, all four optimized streams had finished. The baseline had delivered **85 of 192 tokens** and finished at **12.80 s**.

[![Four steady streams per engine at 5.33 seconds. The optimized engine has delivered 100% of tokens and the baseline 44%.](figures/streams.png)](figures/streams.gif)

[Watch the replay at 2× speed](figures/streams.gif) · [Inspect the timestamps](results/practice.json)

<details>
<summary><strong>Full results and batching comparison</strong></summary>

Median times in milliseconds. TTFT measures time to first token. The gap metric takes the longest pause in each steady stream, then the p95 across streams.

| Variant | Burst p95 TTFT | Burst finish | Pressure p95 gap | Pressure p95 TTFT | Pressure finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO baseline | 8,358 | 11,697 | 381 | 12,416 | 13,819 |
| Ablation, graphs and batching off | 7,871 | 10,891 | 376 | 13,534 | 15,007 |
| Graphs on, batching off | 3,345 | 5,189 | 161 | 6,527 | 7,793 |
| **Optimized** | **2,409** | **3,571** | **147** | **4,543** | **5,638** |

With CUDA graphs enabled, batching grouped 226 of 230 decode rows in each Burst trial. Median decode time fell from 4,403 to 2,886 ms. Peak allocated memory rose from 3,044 MiB on the baseline to 3,956 MiB on the optimized engine.

</details>

## Reproduce the run

Select one T4 in a fresh Google Colab runtime. Run these commands from the repository root, adding `!` before each command in a notebook cell.

```bash
python benchmark/setup_t4.py
python -m benchmark.practice
```

Setup removes TorchAudio and verifies the pinned environment. The [practice driver](benchmark/practice.py) downloads the FP16 target and writes [results/practice.json](results/practice.json).

<details>
<summary><strong>Implementation and verification</strong></summary>

- [Judge adapter](submission.py#L1094) — `make_engine(context, variant)` supports `optimized` and `ablation`. The practice setting `optimized:batched_decode=0` isolates batching.
- [Prefix reuse](submission.py#L1004) — check token IDs before copying cached 128-token chunks within a replay.
- [CUDA kernels](kernels/batched_gemv.cu) — share weight reads across two to eight decode rows while keeping separate FP32 sums. The [launcher](kernels/batched_gemv.py) compiles them at runtime.
- `python -m benchmark.check_core` compares logits against single-request inference.
- `python benchmark/prepare_inputs.py` rebuilds the tokenized inputs.
- `python figures/render.py` regenerates the figures with `rsvg-convert` and FFmpeg.

</details>

---

IICPC provided the [public workload](benchmark/data/public-workloads.json) and [setup tools](benchmark/). We built the engine and practice driver with PyTorch and Hugging Face Transformers, with AI assistance for code and documentation.
