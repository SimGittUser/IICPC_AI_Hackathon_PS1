"""Greedy Qwen2.5-1.5B inference on a single T4.

The reference decodes each request alone. Changing the matrix shape can
change the reduction order enough to flip a close argmax. We share weight
reads across decode rows, but each row keeps its own FP32 sums. Attention
still sees only the keys for that request.

Start at ExactEngine.step for scheduling and ExactEngine._reuse for cache
ownership. PrefillRunner and DecodeRunner capture the fixed-shape work
around attention. The driver in benchmark/practice.py owns the clock and arrivals.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


CHUNK = 128  # the reference's prefill chunk size
MAX_LEN = 832  # envelope: prompt <= 768 + output <= 64


# KV slots


class KVSlots:
    """Per layer K and V of shape [slots, kv_heads, max_len, head_dim], written in place."""

    def __init__(self, cfg, slots: int, max_len: int, dtype, device):
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        shape = (slots, cfg.num_key_value_heads, max_len, hd)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]
        # Flat [slots * kv_heads * max_len, head_dim] views: row (slot*KVH + h)*max_len + pos.
        self.kflat = [t.view(-1, hd) for t in self.k]
        self.vflat = [t.view(-1, hd) for t in self.v]
        self.slots, self.max_len, self.kv_heads, self.head_dim = slots, max_len, cfg.num_key_value_heads, hd
        self.free: deque[int] = deque()
        self.gen = [0] * slots  # bumped on every alloc: a (slot, gen) pair names one owner's KV
        self.reset()

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def reset(self, zero: bool = False):
        self.free = deque(range(self.slots))
        if zero:  # fresh state for a new replay (stale values are never read, but start clean anyway)
            for t in self.k + self.v:
                t.zero_()

    def alloc(self) -> int:
        # Least recently released first: a finished request's KV stays readable (for prefix reuse)
        # until every other free slot has been handed out.
        slot = self.free.popleft()
        self.gen[slot] += 1
        return slot

    def release(self, slot: int):
        self.free.append(slot)

    def valid(self, slot: int, gen: int) -> bool:
        return slot >= 0 and self.gen[slot] == gen

    def copy(self, src: int, dst: int, lo: int, hi: int):
        """Copy positions [lo, hi) of every layer's K and V from slot `src` to slot `dst` (same bits)."""
        if hi <= lo or src == dst:
            return
        for t in self.k + self.v:
            t[dst, :, lo:hi].copy_(t[src, :, lo:hi])


# CUDA graphs


def capture_pieces(pieces, warm, stream=None, pool=None) -> list:
    """Record each callable as one CUDA graph on `stream` (a new side stream if None). `warm` runs
    first on that stream, so cuBLAS has its handle and workspace for it before capture. The graphs
    bake in that stream's workspace, so graphs that may replay concurrently must be captured on
    different streams. All graphs of one call share a memory pool (replayed in order, one at a
    time): their outputs live in static buffers allocated outside it, only scratch lives inside."""
    s = stream if stream is not None else torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        warm()
    torch.cuda.current_stream().wait_stream(s)
    if pool is None:
        pool = torch.cuda.graph_pool_handle()
    graphs = []
    for fn in pieces:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=s, capture_error_mode="thread_local"):
            fn()
        graphs.append(g)
    torch.cuda.synchronize()
    return graphs


def interleave(gens):
    """Advance several work generators in turn (one layer each) until all are exhausted, so the GPU
    gets work for all of their streams at the same time."""
    gens = [g for g in gens if g is not None]
    while gens:
        for g in list(gens):
            try:
                next(g)
            except StopIteration:
                gens.remove(g)


# Runtime


class Runtime:
    """Model math with the reference's shapes. One per (process, model): keeps the KV slots and
    the captured CUDA graphs ("compiled code") across `make_engine` calls; request state does not."""

    def __init__(self, model, device: str, slots: int, kv_slots: int | None = None, max_len: int = MAX_LEN):
        self.model, self.m, self.device = model, model.model, device
        cfg = model.config
        self.cfg = cfg
        self.layers = list(self.m.layers)
        self.n_layers = len(self.layers)
        self.dtype = next(model.parameters()).dtype
        # More KV slots than active requests: finished requests' KV stays around for prefix reuse.
        self.kv = KVSlots(cfg, max(slots, kv_slots or slots), max_len, self.dtype, device)
        self.hd = self.kv.head_dim
        self.graphs_supported = device == "cuda"
        self.capture_s = self.partial_capture_s = 0.0
        self.prefill_unit_ms = 33.0 / (self.n_layers + 1)  # EMA of measured prefill time per piece
        self.decoder = DecodeRunner(self, max_rows=slots)
        self.prefiller = PrefillRunner(self)

    def capture(self, batched_decode: bool = False) -> bool:
        """Capture each graph set on first use, even if the unbatched run goes first."""
        if not self.graphs_supported:
            return False
        if not self.capture_s:
            t = time.perf_counter()
            self.decoder.capture()
            self.prefiller.capture()
            self.capture_s = time.perf_counter() - t
        if batched_decode and self.decoder.graphs and not self.decoder.batch_capture_s:
            self.decoder.capture_batched()
            self.capture_s += self.decoder.batch_capture_s
        return bool(self.decoder.graphs or self.prefiller.graphs)

    @property
    def graph_error(self):
        return self.decoder.graph_error or self.prefiller.graph_error or self.decoder.batch_error

    def prefill(self, slot: int, ids: list[int], start: int, want_logits: bool, logits_rows: str = "last",
                graphs: bool = False, streams: bool = False):
        """One reference chunk of one request: writes its K/V into `slot` at [start, start+n) and, if
        `want_logits`, returns the next-token logits of its last token (a [vocab] device tensor, valid
        until the next prefill call)."""
        return self.prefiller.run(slot, ids, start, want_logits, logits_rows, graphs, streams)

    def decode(self, rows: list[tuple[int, int, int]], graphs: bool, streams: bool = False,
               batched_decode: bool = False) -> list[int]:
        """rows: (slot, input token, position). Return the next tokens in input order."""
        interleave([self.decoder.steps(rows, graphs, streams, batched_decode)])
        return self.decoder.tokens(len(rows))

    @torch.inference_mode()
    def head_logits(self, h, logits_rows: str = "last"):
        """Next-token logits from a full chunk's final hidden state h [1, CHUNK, D] (before the final
        norm), with exactly the ops of the chunk's own last piece: norm over all rows, then lm_head
        on the last row (or on all rows, then the last). Same shapes, same kernels, same bits."""
        hn = self.m.norm(h)
        return self.model.lm_head(hn)[0, -1] if logits_rows == "all" else self.model.lm_head(hn[:, -1:, :])[0, -1]


# Prefill runner


class PrefillRunner:
    """One prompt chunk of one request, exactly as `Qwen2ForCausalLM.forward` runs it alone: an
    [1, n, D] hidden state, M=n matmuls, keys = that request's whole history (contiguous, as
    DynamicCache's torch.cat produces), the mask HF builds (none for a first chunk: SDPA is_causal;
    an explicit causal bool mask for a later chunk of more than one token), final norm over all n
    rows, then lm_head on the last row (`logits_to_keep=1`) or on all rows (`logits_rows="all"`).

    Same piece split as DecodeRunner. Each size from 1 to 128 has its own CUDA graphs and static
    buffers. Attention and the causal mask stay eager. The query buffer copies HF's memory layout
    (rotary keeps the transposed
    [1, n, H, hd] layout), so attention sees the same strides as in the reference."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self.static = None  # buffers for n = CHUNK (the graphs read and write these)
        self.graphs: list | None = None  # [first, mid 1..L-1, last, last+logits]
        self.pstatic: dict[int, dict] = {}
        self.pgraphs: dict[int, list] = {}
        self.used_partial_graph = False
        self.graph_error: str | None = None
        self._layouts: dict[int, tuple] = {}
        self.stream = torch.cuda.Stream() if rt.device == "cuda" else None  # prefill's own stream
        self.result = None
        self.hidden = None  # final hidden state [1, CHUNK, D] of the last full chunk (for prefix reuse)
        self._pending = None

    def _q_layout(self, n):
        if n not in self._layouts:  # shape and strides of apply_rotary_pos_emb's q for n tokens
            rt, cfg = self.rt, self.rt.cfg
            with torch.inference_mode():
                q = torch.zeros(1, n, cfg.num_attention_heads * rt.hd, dtype=rt.dtype, device=rt.device)
                q = q.view(1, n, -1, rt.hd).transpose(1, 2)
                k = torch.zeros(1, n, cfg.num_key_value_heads * rt.hd, dtype=rt.dtype, device=rt.device)
                k = k.view(1, n, -1, rt.hd).transpose(1, 2)
                cs = torch.zeros(1, n, rt.hd, dtype=rt.dtype, device=rt.device)
                q, _ = apply_rotary_pos_emb(q, k, cs, cs)
            self._layouts[n] = (tuple(q.size()), tuple(q.stride()))
        return self._layouts[n]

    def _buffers(self, n):
        rt, cfg = self.rt, self.rt.cfg
        dev, dt, hd, KVH = rt.device, rt.dtype, rt.hd, cfg.num_key_value_heads
        size, stride = self._q_layout(n)
        with torch.inference_mode():
            return {"n": n,
                    "meta": torch.zeros(2 + KVH, n, dtype=torch.long, device=dev),  # ids, pos, KV row per head
                    "h": torch.zeros(1, n, cfg.hidden_size, dtype=dt, device=dev),
                    "cos": torch.zeros(1, n, hd, dtype=dt, device=dev),
                    "sin": torch.zeros(1, n, hd, dtype=dt, device=dev),
                    "q": torch.empty_strided(size, stride, dtype=dt, device=dev).zero_(),
                    "att": torch.zeros(1, n, cfg.num_attention_heads, hd, dtype=dt, device=dev),
                    "logits": torch.zeros(cfg.vocab_size, dtype=dt, device=dev)}

    # ---- pieces
    def _pre(self, i, buffers):
        layer, n, hd = self.rt.layers[i], buffers["n"], self.rt.hd
        a = layer.self_attn
        x = layer.input_layernorm(buffers["h"])
        q = a.q_proj(x).view(1, n, -1, hd).transpose(1, 2)
        k = a.k_proj(x).view(1, n, -1, hd).transpose(1, 2)
        v = a.v_proj(x).view(1, n, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, buffers["cos"], buffers["sin"])
        buffers["q"].copy_(q)
        idx = buffers["meta"][2:].reshape(-1)  # row (slot*KVH + h)*max_len + pos, head-major like k[0]
        self.rt.kv.kflat[i].index_copy_(0, idx, k[0].reshape(-1, hd))
        self.rt.kv.vflat[i].index_copy_(0, idx, v[0].reshape(-1, hd))

    def _post(self, i, buffers):
        layer = self.rt.layers[i]
        h = buffers["h"] + layer.self_attn.o_proj(buffers["att"].reshape(1, buffers["n"], -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        buffers["h"].copy_(h)

    def _first(self, buffers):
        e = self.rt.m.embed_tokens(buffers["meta"][0:1])
        buffers["h"].copy_(e)
        cos, sin = self.rt.m.rotary_emb(e, buffers["meta"][1:2])
        buffers["cos"].copy_(cos)
        buffers["sin"].copy_(sin)
        self._pre(0, buffers)

    def _last(self, buffers, logits: str | None):
        self._post(self.rt.n_layers - 1, buffers)
        if logits:
            h = self.rt.m.norm(buffers["h"])
            lg = self.rt.model.lm_head(h)[0, -1] if logits == "all" else self.rt.model.lm_head(h[:, -1:, :])[0, -1]
            buffers["logits"].copy_(lg)

    def _attn(self, i, buffers, slot, start, mask):
        a = self.rt.layers[i].self_attn
        end = start + buffers["n"]
        ks = self.rt.kv.k[i][slot:slot + 1, :, :end].contiguous()  # = DynamicCache's keys for this request
        vs = self.rt.kv.v[i][slot:slot + 1, :, :end].contiguous()
        out, _ = sdpa_attention_forward(a, buffers["q"], ks, vs, mask, dropout=0.0, scaling=a.scaling,
                                        sliding_window=a.sliding_window)
        buffers["att"].copy_(out)

    def _set(self, buffers, slot, ids, start):
        n, KVH, L = buffers["n"], self.rt.kv.kv_heads, self.rt.kv.max_len
        pos = torch.arange(start, start + n)
        rows = [ids if torch.is_tensor(ids) else torch.tensor(ids), pos]
        rows += [(slot * KVH + h) * L + pos for h in range(KVH)]
        buffers["meta"].copy_(torch.stack(rows).to(torch.long), non_blocking=True)

    @torch.inference_mode()
    def steps(self, slot, ids, start, want_logits, logits_rows="last", graphs=False, streams=False,
              partial_graphs=True):
        """Generator: issues the chunk one layer at a time (yields in between, so decode work can be
        issued alongside). With `streams`, the work goes to the prefill's own CUDA stream. When it is
        exhausted, `self.result` holds the logits (or None); `join()` makes the current stream wait
        for the chunk (needed before reading the logits, not before the next decode step)."""
        n, dev, L = len(ids), self.rt.device, self.rt.n_layers
        use = bool(streams) and self.stream is not None
        cur = torch.cuda.current_stream() if use else None
        on = (lambda: torch.cuda.stream(self.stream)) if use else nullcontext
        g = None
        if graphs and logits_rows == "last":
            if n == CHUNK:
                g = self.graphs
            elif n < CHUNK and partial_graphs:
                g = self.pgraphs.get(n)
        self.used_partial_graph = n < CHUNK and bool(g)
        self.result = self.hidden = None
        with on():
            if use:
                self.stream.wait_stream(cur)
            buffers = (self.static if n == CHUNK else self.pstatic[n]) if g else self._buffers(n)
            self._set(buffers, slot, ids, start)
            # HF's mask: none for a first chunk or a single token, else an explicit causal bool mask.
            mask = None
            if start > 0 and n > 1:
                q_idx = torch.arange(n, device=dev)[:, None] + start
                mask = (torch.arange(start + n, device=dev)[None, :] <= q_idx)[None, None]
            if g:
                g[0].replay()
            else:
                self._first(buffers)
        yield
        for i in range(L):
            with on():
                self._attn(i, buffers, slot, start, mask)
                if i + 1 < L:
                    if g:
                        g[i + 1].replay()
                    else:
                        self._post(i, buffers)
                        self._pre(i + 1, buffers)
                elif g:
                    g[L + bool(want_logits)].replay()
                else:
                    self._last(buffers, logits_rows if want_logits else None)
                if i + 1 == L and n == CHUNK:  # keep the chunk's final hidden state (393 KB) for prefix reuse
                    self.hidden = buffers["h"].clone()
                    if use:
                        self.hidden.record_stream(cur)
            yield
        self._pending = (cur, buffers, g is not None) if use else None
        self.result = buffers["logits"] if want_logits else None

    def join(self):
        """Make the current stream wait for the last chunk; returns its logits (or None)."""
        if self._pending is not None:
            cur, buffers, static = self._pending
            cur.wait_stream(self.stream)
            if not static:
                buffers["logits"].record_stream(cur)  # handed over to the caller's stream
            self._pending = None
        return self.result

    def run(self, slot, ids, start, want_logits, logits_rows="last", graphs=False, streams=False):
        interleave([self.steps(slot, ids, start, want_logits, logits_rows, graphs, streams)])
        return self.join()

    def sync(self):
        """Make the current stream wait for everything issued on the prefill stream (before reading
        KV or hidden states that a chunk may have written there)."""
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)

    def _pieces(self, buffers):
        pieces = [lambda buffers=buffers: self._first(buffers)]
        pieces += [lambda i=i, buffers=buffers: (self._post(i - 1, buffers), self._pre(i, buffers)) for i in range(1, self.rt.n_layers)]
        pieces += [lambda buffers=buffers: self._last(buffers, None), lambda buffers=buffers: self._last(buffers, "last")]
        return pieces

    def _capture_size(self, buffers, pool=None):
        dummy = list(range(buffers["n"]))

        def warm():
            for _ in range(2 if buffers["n"] == CHUNK else 1):
                self.run(0, dummy, 0, True)
            self._set(buffers, 0, dummy, 0)

        return capture_pieces(self._pieces(buffers), warm, self.stream, pool=pool)

    @torch.inference_mode()
    def capture(self) -> bool:
        if not self.rt.graphs_supported or self.graph_error is not None or self.graphs is not None:
            return self.graphs is not None
        try:
            self.static = self._buffers(CHUNK)
            self.graphs = self._capture_size(self.static)
        except Exception as e:  # never fail the run: full chunks then run the same pieces eagerly
            self.graph_error = f"prefill: {type(e).__name__}: {e}"
            self.static = None
            return False

        # One prefill chunk in flight. Only piece-local scratch shares this pool.
        # Values needed by later pieces live in pstatic or the KV slots.
        t = time.perf_counter()
        try:
            pool = torch.cuda.graph_pool_handle() if self.rt.device == "cuda" else None
            for n in range(1, CHUNK):
                self.pstatic[n] = self._buffers(n)
                self.pgraphs[n] = self._capture_size(self.pstatic[n], pool)
        except Exception as e:  # retain full-chunk graphs even if partial capture failed
            self.graph_error = f"partial prefill: {type(e).__name__}: {e}"
            self.pgraphs.clear()
            self.pstatic.clear()
        finally:
            self.rt.partial_capture_s = time.perf_counter() - t
        return True


# Decode runner


def _load_batched_kernels(info):
    # Resolve relative to the adapter even when the judge loads it from another working directory.
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parent / "kernels" / "batched_gemv.py"
    spec = spec_from_file_location("batched_gemv", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BatchedGEMV(info)


class DecodeRunner:
    """Decode with either row graphs or a single group graph per piece.

    Per layer the work is split into pieces:  pre(i) = norm + q/k/v + rotary + KV write,
    attn(i) = SDPA over the request's exact keys, post(i) = o_proj + residual + norm + MLP + residual.
    Row r (the r-th request of the step) owns slice r of the static buffers and, on CUDA, its own
    stream. With graphs, row r replays its own CUDA graphs [embed+pre(0)], [post(i-1)+pre(i)] for
    i = 1..L-1 and [post(L-1)+norm+lm_head+argmax], captured on its own stream (so concurrent rows
    never share a cuBLAS workspace); attention runs eagerly in between because its key length
    changes every step. With `streams`, these row graphs run concurrently. The grouped path
    reuses the same static row buffers and runs on the calling stream, preserving the barriers
    between a grouped projection and the per-request attention calls that consume its outputs."""

    def __init__(self, rt: Runtime, max_rows: int):
        self.rt, self.m, self.model = rt, rt.m, rt.model
        cfg, dev, dt = rt.cfg, rt.device, rt.dtype
        D, H, KVH, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, rt.hd
        self.R, self.KVH, self.max_len = max_rows, KVH, rt.kv.max_len
        with torch.inference_mode():
            # meta row: [token, position, flat KV row index for each KV head]
            self.meta = torch.zeros(max_rows, 2 + KVH, dtype=torch.long, device=dev)
            self.h = torch.zeros(max_rows, 1, 1, D, dtype=dt, device=dev)
            self.cos = torch.zeros(max_rows, 1, 1, hd, dtype=dt, device=dev)
            self.sin = torch.zeros(max_rows, 1, 1, hd, dtype=dt, device=dev)
            self.q = torch.zeros(max_rows, 1, H, 1, hd, dtype=dt, device=dev)
            self.att = torch.zeros(max_rows, 1, 1, H, hd, dtype=dt, device=dev)
            self.logits = torch.zeros(max_rows, cfg.vocab_size, dtype=dt, device=dev)
            self.tok = torch.zeros(max_rows, dtype=torch.long, device=dev)
        self.streams = [torch.cuda.Stream() for _ in range(max_rows)] if dev == "cuda" else None
        self.graphs: dict[int, list] = {}  # row -> [first, mid 1..L-1, last]
        self.graph_error: str | None = None
        self.batch_graphs: dict[int, list] = {}  # group size -> same piece boundaries
        self.batch_kernels = None
        self.batch_build = {}
        self.batch_capture_s = 0.0
        self.batch_error: str | None = None
        self.used_batch = False

    # ---- the pieces for row r (every tensor shaped as in a lone decode step)
    def _pre(self, i: int, r: int):
        layer = self.rt.layers[i]
        a, hd = layer.self_attn, self.rt.hd
        x = layer.input_layernorm(self.h[r])  # [1, 1, D]
        q = a.q_proj(x).view(1, 1, -1, hd).transpose(1, 2)
        k = a.k_proj(x).view(1, 1, -1, hd).transpose(1, 2)
        v = a.v_proj(x).view(1, 1, -1, hd).transpose(1, 2)
        self._store_qkv(i, r, q, k, v)

    def _store_qkv(self, i, r, q, k, v):
        q, k = apply_rotary_pos_emb(q, k, self.cos[r], self.sin[r])
        self.q[r].copy_(q)
        idx = self.meta[r, 2:]
        self.rt.kv.kflat[i].index_copy_(0, idx, k[0, :, 0])
        self.rt.kv.vflat[i].index_copy_(0, idx, v[0, :, 0])

    def _post(self, i: int, r: int):
        layer = self.rt.layers[i]
        h = self.h[r] + layer.self_attn.o_proj(self.att[r].reshape(1, 1, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        self.h[r].copy_(h)

    def _embed(self, r: int):
        e = self.m.embed_tokens(self.meta[r, 0:1].view(1, 1))
        self.h[r].copy_(e)
        cos, sin = self.m.rotary_emb(e, self.meta[r, 1:2].view(1, 1))
        self.cos[r].copy_(cos)
        self.sin[r].copy_(sin)

    def _first(self, r: int):
        self._embed(r)
        self._pre(0, r)

    def _mid(self, i: int, r: int):
        self._post(i - 1, r)
        self._pre(i, r)

    def _last(self, r: int):
        self._post(self.rt.n_layers - 1, r)
        lg = self.model.lm_head(self.m.norm(self.h[r]))[0, -1]  # [vocab]
        self.logits[r].copy_(lg)
        self.tok[r].copy_(torch.argmax(lg))  # first maximum = lowest id wins a tie

    def _piece(self, j: int, r: int, graphs: bool):
        """Piece j of row r: 0 = embed+pre(0), 1..L-1 = post(j-1)+pre(j), L = post(L-1)+head."""
        g = self.graphs.get(r) if graphs else None
        if g:
            g[j].replay()
        elif j == 0:
            self._first(r)
        elif j < self.rt.n_layers:
            self._mid(j, r)
        else:
            self._last(r)

    def _batch_linear(self, module, xs, out=None):
        # All intermediate tensors live entirely inside one captured piece. Only
        # static row buffers (including the final logits) and KV survive replay.
        if out is None:
            out = xs[0].new_empty((len(xs), 1, 1, module.out_features))
        ys = out.unbind(0)
        self.batch_kernels.linear(module, xs, ys)
        return ys

    def _batch_piece(self, j, b):
        rows = range(b)
        if j == 0:
            for r in rows:
                self._embed(r)
        else:
            layer = self.rt.layers[j - 1]
            mlp = layer.mlp
            o = self._batch_linear(layer.self_attn.o_proj, [self.att[r].view(1, 1, -1) for r in rows])
            h = [self.h[r] + o[r] for r in rows]
            x = [layer.post_attention_layernorm(t) for t in h]
            gate = self._batch_linear(mlp.gate_proj, x)
            up = self._batch_linear(mlp.up_proj, x)
            down = self._batch_linear(mlp.down_proj, [mlp.act_fn(gate[r]) * up[r] for r in rows])
            for r in rows:
                self.h[r].copy_(h[r] + down[r])

        if j == self.rt.n_layers:
            x = [self.m.norm(self.h[r]) for r in rows]
            self._batch_linear(self.model.lm_head, x, self.logits[:b].view(b, 1, 1, -1))
            for r in rows:
                self.tok[r].copy_(torch.argmax(self.logits[r]))
        else:
            layer = self.rt.layers[j]
            a, hd = layer.self_attn, self.rt.hd
            x = [layer.input_layernorm(self.h[r]) for r in rows]
            q = self._batch_linear(a.q_proj, x)
            k = self._batch_linear(a.k_proj, x)
            v = self._batch_linear(a.v_proj, x)
            for r in rows:
                self._store_qkv(j, r, q[r].view(1, 1, -1, hd).transpose(1, 2),
                                k[r].view(1, 1, -1, hd).transpose(1, 2),
                                v[r].view(1, 1, -1, hd).transpose(1, 2))

    def _attn(self, i: int, r: int, slot: int, pos: int):
        a = self.rt.layers[i].self_attn
        ks = self.rt.kv.k[i][slot:slot + 1, :, :pos + 1].contiguous()  # = DynamicCache's keys
        vs = self.rt.kv.v[i][slot:slot + 1, :, :pos + 1].contiguous()
        out, _ = sdpa_attention_forward(a, self.q[r], ks, vs, None, dropout=0.0, scaling=a.scaling,
                                        sliding_window=a.sliding_window)
        self.att[r].copy_(out)

    def _set_rows(self, rows):
        KVH, L = self.KVH, self.max_len
        vals = []
        for slot, tok, pos in rows:
            vals += [tok, pos] + [(slot * KVH + h) * L + pos for h in range(KVH)]
        self.meta[:len(rows)].copy_(torch.tensor(vals, dtype=torch.long).view(len(rows), -1), non_blocking=True)

    @torch.inference_mode()
    def steps(self, rows: list[tuple[int, int, int]], graphs: bool, streams: bool = False,
              batched_decode: bool = False):
        """Generator: issues one decode step for `rows` = [(slot, input token, position)], one layer
        (for all rows) per iteration. When exhausted, the current stream has waited for every row;
        `tokens(b)` then returns the next tokens."""
        b, L = len(rows), self.rt.n_layers
        self._set_rows(rows)
        group = self.batch_graphs.get(b) if graphs and batched_decode else None
        self.used_batch = group is not None
        if group is not None:
            for j, piece in enumerate(group):
                if j:
                    for r, (slot, _tok, pos) in enumerate(rows):
                        self._attn(j - 1, r, slot, pos)
                piece.replay()
                yield
            return
        use = bool(streams) and self.streams is not None
        cur = torch.cuda.current_stream() if use else None
        if use:
            for r in range(b):
                self.streams[r].wait_stream(cur)
        for j in range(L + 1):
            for r, (slot, _tok, pos) in enumerate(rows):
                with torch.cuda.stream(self.streams[r]) if use else nullcontext():
                    if j:
                        self._attn(j - 1, r, slot, pos)
                    self._piece(j, r, graphs)
            yield
        if use:
            for r in range(b):
                cur.wait_stream(self.streams[r])

    def tokens(self, b: int) -> list[int]:
        return self.tok[:b].tolist()  # host sync: the tokens are host-ready after this

    def run(self, rows, graphs: bool, streams: bool = False, batched_decode: bool = False) -> list[int]:
        interleave([self.steps(rows, graphs, streams, batched_decode)])
        return self.tokens(len(rows))

    # ---- CUDA graph capture (once per process; outside the timed replay)
    @torch.inference_mode()
    def capture_batched(self):
        """Only one decode group is live at once. Its pieces share a scratch pool."""
        if self.R < 2 or self.batch_capture_s:
            return
        t = time.perf_counter()
        try:
            self.batch_kernels = _load_batched_kernels(self.batch_build)
            pool = torch.cuda.graph_pool_handle() if self.streams else None
            for b in range(2, min(self.R, 8) + 1):
                pieces = [lambda j=j, b=b: self._batch_piece(j, b) for j in range(self.rt.n_layers + 1)]

                def warm(b=b, pieces=pieces):
                    self._set_rows([(r, 17 + r, 0) for r in range(b)])
                    for j, piece in enumerate(pieces):
                        if j:
                            for r in range(b):
                                self._attn(j - 1, r, r, 0)
                        piece()

                self.batch_graphs[b] = capture_pieces(pieces, warm, self.streams[0] if self.streams else None,
                                                      pool=pool)
        except Exception as e:  # never leave a partially captured set enabled
            self.batch_graphs.clear()
            self.batch_error = f"batched decode: {type(e).__name__}: {e}"
        finally:
            self.batch_capture_s = time.perf_counter() - t

    @torch.inference_mode()
    def capture(self) -> bool:
        if not self.rt.graphs_supported or self.graph_error is not None:
            return bool(self.graphs)
        L = self.rt.n_layers
        try:
            for r in range(self.R):
                if r in self.graphs:
                    continue

                def warm(r=r):  # row r alone, slot 0 position 0: harmless writes, attention over 1 key
                    self._set_rows([(0, 0, 0)] * (r + 1))
                    for _ in range(2):
                        for j in range(L + 1):
                            if j:
                                self._attn(j - 1, r, 0, 0)
                            self._piece(j, r, graphs=False)

                pieces = [lambda r=r: self._first(r)]
                pieces += [lambda i=i, r=r: self._mid(i, r) for i in range(1, L)]
                pieces += [lambda r=r: self._last(r)]
                self.graphs[r] = capture_pieces(pieces, warm, self.streams[r] if self.streams else None)
            return True
        except Exception as e:  # never fail the run: fall back to the eager pieces (same kernels)
            self.graph_error = f"decode: {type(e).__name__}: {e}"
            self.graphs.clear()
            return False


_RUNTIMES: dict[int, Runtime] = {}


def get_runtime(model, device: str, slots: int, kv_slots: int | None = None) -> Runtime:
    kv_slots = max(slots, kv_slots or slots)
    rt = _RUNTIMES.get(id(model))
    if rt is None or rt.decoder.R != slots or rt.kv.slots != kv_slots:
        rt = _RUNTIMES[id(model)] = Runtime(model, device, slots, kv_slots)
    return rt


# Engine


MAX_COMMITS = 8  # contract: at most 8 commits per request per call to step
KV_SLOTS_PER_ACTIVE = 4  # KV slots = 4 x max_active (32 x 24 MB): finished requests' KV stays reusable


@dataclass(eq=False)
class _Req:
    rid: str
    prompt: list[int]
    n_out: int
    seq: int  # arrival order
    slot: int = -1
    gen: int = 0  # the slot's generation when this request got it (its KV is valid while unchanged)
    prefilled: int = 0  # prompt tokens scheduled (a chunk in flight counts as scheduled)
    done: int = 0  # prompt tokens whose K/V sit in `slot` (computed here or copied): reusable by others
    out: list[int] = field(default_factory=list)
    keys: list[int] = field(default_factory=list)  # keys[c] = hash of prompt[:CHUNK*(c+1)], full chunks
    hidden: dict = field(default_factory=dict)  # full chunk index -> its final hidden state [1, CHUNK, D]
    src: "_Req | None" = None  # an earlier identical prompt whose output tokens this request takes over
    followers: list = field(default_factory=list)


class ExactEngine:
    """The adapter object: `step(arrivals, emit)`. Request state lives here (fresh per make_engine).

    Scheduler and runtime options
      graphs       CUDA graphs for the pieces around attention
      partial_graphs  replay graphs for short prompt tails when graphs are enabled
      batched_decode  grouped T4 projection graphs for 2..8 decoding requests
      streams      concurrent row streams for the ungrouped path
      slice_ms, step_ms
                   time-budgeted, layer-split prefill. While some request is decoding, each step
                   runs prefill pieces (one 128-token reference chunk at a time; a chunk may span
                   several steps, its math is unchanged) for max(slice_ms, step_ms - decode time)
                   of estimated GPU time. With slice_ms=None: whole chunks, `busy_chunks` per step.
      idle_chunks  whole chunks per step while no request is decoding
      overlap      (slice_ms=None only) the step's chunk runs on its own stream alongside decode
      prefill_order "fifo" = oldest request first (the reference's rule); "srpt" = fewest remaining
                   prompt tokens first
      prefix       exact prefix reuse within this replay (see _reuse): a request whose prompt starts
                   with whole 128-token chunks another request of this replay already prefilled copies
                   their K/V instead of recomputing them. The oracle computes those chunks with the same
                   tokens, positions and shapes, so the copied bits are the bits it would compute. If
                   the prompt ends on such a chunk, its first token comes from that chunk's stored
                   final hidden state (norm + lm_head, the chunk's own last ops).
      follow       (with prefix) an identical earlier prompt hands over its output tokens as they
                   appear (the same computation would give the same tokens); the copy decodes itself
                   once they run out. Without follow, an identical prompt still takes the first
                   token and all prompt K/V (that is reuse of its last chunk), then decodes itself."""

    def __init__(self, context, graphs: bool = True, streams: bool = True, overlap: bool = False,
                 slice_ms: float | None = 20.0, step_ms: float | None = 110.0, busy_chunks: int = 1,
                 idle_chunks: int = 4, prefill_order: str = "fifo", logits_rows: str = "last",
                 prefix: bool = True, follow: bool = True, record_logits: bool = False, partial_graphs: bool = True,
                 batched_decode: bool = True):
        self.max_active = int(context.max_active)
        self.rt = get_runtime(context.target, str(context.device), self.max_active,
                              KV_SLOTS_PER_ACTIVE * self.max_active)
        self.graphs = bool(graphs) and self.rt.capture(batched_decode=batched_decode)
        decoder = self.rt.decoder
        self.batched_decode = self.graphs and bool(batched_decode) and bool(decoder.batch_graphs)
        self.partial_graphs = self.graphs and bool(partial_graphs)
        self.rt.kv.reset(zero=True)  # fresh, empty KV state for this replay
        self.rt.prefill_unit_ms = 33.0 / (self.rt.n_layers + 1)  # identical starting estimate on/off
        self.streams = bool(streams) and self.rt.device == "cuda"
        self.overlap = bool(overlap) and slice_ms is None
        self.slice_ms, self.step_ms = slice_ms, step_ms
        self.busy_chunks, self.idle_chunks = busy_chunks, idle_chunks
        self.prefill_order, self.logits_rows = prefill_order, logits_rows
        self.prefix, self.follow = bool(prefix), bool(prefix) and bool(follow)
        self._queue: deque[_Req] = deque()
        self._active: list[_Req] = []
        self._known: list[_Req] = []  # every request admitted in this replay (prefix-reuse sources)
        self._seq = 0
        self._inflight = None  # [chunk, generator, pieces issued] of a chunk spanning steps
        self._emit = None
        self._n_commit: dict[str, int] = {}
        # counters for the report: what each step did and how long it took (host wall clock)
        self.stats = {"steps": 0, "decode_steps": 0, "decode_rows": 0, "prefill_chunks": 0, "prefill_pieces": 0,
                      "partial_graphs": self.partial_graphs, "partial_graph_chunks": 0, "capture_s": self.rt.capture_s,
                      "batched_decode": self.batched_decode, "batched_decode_steps": 0, "batched_decode_rows": 0,
                      "batched_decode_sizes": {}, "batched_capture_s": decoder.batch_capture_s,
                      "batched_compile_s": decoder.batch_build.get("compile_load_s", 0.0),
                      "batched_error": decoder.batch_error,
                      "overlapped_chunks": 0, "decode_ms": 0.0, "prefill_ms": 0.0, "graphs": self.graphs,
                      "streams": self.streams, "overlap": self.overlap, "slice_ms": slice_ms, "step_ms": step_ms,
                      "prefix": self.prefix, "follow": self.follow, "prefix_hits": 0, "reused_chunks": 0,
                      "reused_first_tokens": 0, "followed_tokens": 0, "graph_error": self.rt.graph_error}
        self.trace: list[tuple] = []  # (t_start_s, t_end_s, rows decoded, prefill pieces, chunks finished)
        self.record_logits = record_logits
        self.logits: dict[str, list[torch.Tensor]] = {}

    # Driver interface
    def step(self, arrivals, emit):
        t0 = time.perf_counter()
        self._emit, self._n_commit = emit, {}
        for a in arrivals:
            ids = list(a["prompt_ids"])
            r = _Req(str(a["request_id"]), ids, int(a["output_tokens"]), self._seq)
            if self.prefix:
                r.keys = [hash(tuple(ids[:CHUNK * (c + 1)])) for c in range(len(ids) // CHUNK)]
            self._queue.append(r)
            self._seq += 1
        self._admit()
        n_rows = n_chunks = n_pieces = 0

        dec = [r for r in self._active if self._decoding(r)]
        if dec:
            td = time.perf_counter()
            rows = [(r.slot, r.out[-1], len(r.prompt) + len(r.out) - 1) for r in dec]
            chunk = self._pick_chunk() if self.overlap and self.busy_chunks > 0 else None
            # with overlap, issue decode rows and the chunk layer by layer so the GPU works on both
            interleave([self.rt.decoder.steps(rows, self.graphs, self.streams, self.batched_decode),
                        self._chunk_work(chunk, on_stream=True) if chunk else None])
            toks = self.rt.decoder.tokens(len(rows))  # waits for the decode rows only
            for k, (r, t) in enumerate(zip(dec, toks)):
                self._commit(r, t, self.rt.decoder.logits[k].clone() if self.record_logits else None)
            n_rows = len(dec)
            if self.rt.decoder.used_batch:
                self.stats["batched_decode_steps"] += 1
                self.stats["batched_decode_rows"] += n_rows
                sizes = self.stats["batched_decode_sizes"]
                sizes[n_rows] = sizes.get(n_rows, 0) + 1
            if chunk:
                self._finish_chunk(chunk, emit)
                n_chunks += 1
                self.stats["overlapped_chunks"] += 1
            self.stats["decode_ms"] += (time.perf_counter() - td) * 1000
            self._retire()
            self._admit()
        self._follow()

        tp = time.perf_counter()
        if self.slice_ms is not None and self._any_decoding():
            # time-budgeted, layer-split prefill while requests decode
            budget = self.slice_ms
            if self.step_ms is not None:
                budget = max(budget, self.step_ms - (tp - t0) * 1000)
            unit = self.rt.prefill_unit_ms
            while n_pieces == 0 or (n_pieces + 1) * unit <= budget:
                done = self._advance(emit)
                if done is None:
                    break
                n_pieces += 1
                n_chunks += done
        else:
            if self._inflight is not None:  # nobody decodes: finish the chunk in flight first
                while True:
                    done = self._advance(emit)
                    n_pieces += done is not None
                    if done is None or done:
                        n_chunks += bool(done)
                        break
            while True:
                # Budget re-checked before every chunk: the moment any request is decoding (including
                # one that just got its first token in this step), only `busy_chunks` fit in the step.
                limit = self.busy_chunks if self._any_decoding() else self.idle_chunks
                chunk = self._pick_chunk()
                if chunk is None or n_chunks >= limit:
                    break
                interleave([self._chunk_work(chunk, on_stream=False)])
                self._finish_chunk(chunk, emit)
                n_chunks += 1
                n_pieces += self.rt.n_layers + 1
        if n_pieces:
            if self.rt.device == "cuda":  # count the prefill's GPU time in this step, not the next
                torch.cuda.synchronize()
            elif self.rt.device == "mps":
                torch.mps.synchronize()
            ms = (time.perf_counter() - tp) * 1000
            self.stats["prefill_ms"] += ms
            self.rt.prefill_unit_ms = 0.8 * self.rt.prefill_unit_ms + 0.2 * ms / n_pieces
        self._follow()  # tokens that became known during this step's prefill
        self.stats["steps"] += 1
        self.stats["decode_steps"] += bool(n_rows)
        self.stats["decode_rows"] += n_rows
        self.stats["prefill_chunks"] += n_chunks
        self.stats["prefill_pieces"] += n_pieces
        self.trace.append((t0, time.perf_counter(), n_rows, n_pieces, n_chunks))

    # Request lifecycle
    def has_work(self) -> bool:
        return bool(self._queue or self._active)

    def _commit(self, r: _Req, t: int, logits=None):
        r.out.append(t)
        if self.record_logits and logits is not None:
            self.logits.setdefault(r.rid, []).append(logits)
        self._n_commit[r.rid] = self._n_commit.get(r.rid, 0) + 1
        self._emit(r.rid, t)

    @staticmethod
    def _decoding(r: _Req) -> bool:
        """Needs a decode row this step (followers get their tokens from their source instead)."""
        return bool(r.out) and r.src is None

    def _any_decoding(self) -> bool:
        return any(self._decoding(r) for r in self._active)

    def _pick_chunk(self):
        """The next reference chunk to prefill: (request, lo, hi), or None."""
        waiting = [r for r in self._active if r.prefilled < len(r.prompt)]
        if not waiting:
            return None
        r = min(waiting, key=self._prefill_key)
        return r, r.prefilled, min(len(r.prompt), r.prefilled + CHUNK)

    def _advance(self, emit):
        """Issue the next prefill piece (embed+layer 0, or one more layer) of the chunk in flight,
        starting the next chunk if none is. Returns None if there is no prefill work, True if this
        piece completed a chunk, else False."""
        if self._inflight is None:
            chunk = self._pick_chunk()
            if chunk is None:
                return None
            chunk[0].prefilled = chunk[2]  # reserved: no other step picks the same chunk again
            self._inflight = [chunk, self._chunk_work(chunk, on_stream=False), 0]
        chunk, gen, issued = self._inflight
        next(gen)
        self._inflight[2] = issued = issued + 1
        if issued < self.rt.n_layers + 1:
            return False
        for _ in gen:  # exhaust: the generator's epilogue sets the result
            pass
        self._inflight = None
        self._finish_chunk(chunk, emit)
        return True

    def _chunk_work(self, chunk, on_stream: bool):
        r, lo, hi = chunk
        return self.rt.prefiller.steps(r.slot, r.prompt[lo:hi], lo, hi == len(r.prompt), self.logits_rows,
                                       self.graphs, self.streams and on_stream, partial_graphs=self.partial_graphs)

    def _finish_chunk(self, chunk, emit):
        r, lo, hi = chunk
        r.prefilled = r.done = hi
        self.stats["partial_graph_chunks"] += self.rt.prefiller.used_partial_graph
        if hi - lo == CHUNK and self.prefix and self.rt.prefiller.hidden is not None:
            r.hidden[lo // CHUNK] = self.rt.prefiller.hidden
        if hi == len(r.prompt):  # the prompt's last chunk: its logits give the first token
            logits = self.rt.prefiller.join()
            t = int(torch.argmax(logits))  # host sync
            self._commit(r, t, logits.clone() if self.record_logits else None)
            self._retire()
        self._admit()  # also runs prefix reuse: this chunk may be what a waiting request can reuse

    def _prefill_key(self, r: _Req):
        if self.prefill_order == "srpt":  # fewest remaining prompt tokens first
            return (len(r.prompt) - r.prefilled, r.seq)
        return r.seq  # FIFO: the oldest request still in prefill (the reference's rule)

    def _admit(self):
        while True:
            while self._queue and len(self._active) < self.max_active:
                r = self._queue.popleft()
                r.slot = self.rt.kv.alloc()
                r.gen = self.rt.kv.gen[r.slot]
                self._active.append(r)
                self._known.append(r)
            if not (self.prefix and self._reuse()):
                return
            self._retire()  # a reused first token finished a request: its slot may admit another

    def _retire(self):
        keep = []
        for r in self._active:
            if len(r.out) >= r.n_out:
                P = len(r.prompt)
                for f in r.followers:  # followers that need more tokens than r made decode on their own:
                    if f.src is r and f.n_out > len(r.out) and f.done == P:  # they need r's decode K/V
                        self.rt.kv.copy(r.slot, f.slot, P, P + len(r.out) - 1)
                self.rt.kv.release(r.slot)
            else:
                keep.append(r)
        self._active = keep

    def _follow(self):
        """Followers take their source's output tokens as they appear (up to MAX_COMMITS per step)."""
        finished = False
        for r in self._active:
            s = r.src
            if s is None:
                continue
            while len(r.out) < min(r.n_out, len(s.out)) and self._n_commit.get(r.rid, 0) < MAX_COMMITS:
                k = len(r.out)
                self._commit(r, s.out[k], self.logits[s.rid][k] if self.record_logits else None)
                self.stats["followed_tokens"] += 1
            if len(r.out) >= r.n_out:
                finished = True
            elif len(r.out) >= len(s.out) >= s.n_out:  # source done (its decode K/V were copied here)
                r.src = None  # decode on our own from here
        if finished:
            self._retire()
            self._admit()

    def _reuse(self) -> bool:
        """Exact prefix reuse for active requests still in prefill (none of their chunks in flight).
        Returns True if a request got its last token here (the caller retires it).

        The oracle computes a request alone in 128-token chunks from position 0. Chunk c's K/V (and
        final hidden state) depend only on prompt[:128(c+1)] and the chunk shapes before it, so two
        prompts that agree on that prefix, with chunk c full in both, get identical bits for it.
          A. identical prompt, already prefilled: copy all its prompt K/V (and decode K/V once it is
             done), take its first token now and, with `follow`, its output tokens as they appear.
          B. otherwise: copy the longest run of leading full chunks some request already has; if that
             covers the whole prompt, the first token is norm + lm_head of the last chunk's stored
             final hidden state (the ops the chunk's own last piece runs)."""
        inflight = self._inflight[0][0] if self._inflight is not None else None
        kv, finished, synced = self.rt.kv, False, False
        for r in self._active:
            P = len(r.prompt)
            if r.prefilled >= P or r is inflight or r.src is not None:
                continue
            if not synced:  # K/V or hidden states written on the prefill stream must be complete
                self.rt.prefiller.sync()
                synced = True
            # A. an identical prompt that already has its first token
            twins = [d for d in self._known if d is not r and d.src is None and d.out and d.done == P
                     and d.prompt == r.prompt]
            if twins:
                s = max(twins, key=lambda d: (d.n_out, kv.valid(d.slot, d.gen)))
                s_live = kv.valid(s.slot, s.gen)
                # Without `follow`, r decodes itself after its first token, so it needs s's prompt K/V.
                # With it, K/V are needed only past s's known tokens.
                if s_live or (self.follow and r.n_out <= len(s.out)):
                    if s_live:
                        kv.copy(s.slot, r.slot, r.prefilled, P)
                        if self.follow and s not in self._active:  # s is finished: its decode K/V are final
                            kv.copy(s.slot, r.slot, P, P + len(s.out) - 1)
                        r.done = P
                        r.hidden.update(s.hidden)
                    r.prefilled = P
                    if self.follow:
                        r.src = s
                        s.followers.append(r)
                    self.stats["prefix_hits"] += 1
                    self.stats["reused_chunks"] += -(-P // CHUNK)
                    self.stats["reused_first_tokens"] += 1
                    # s's first token = argmax of the same last-chunk logits r would compute
                    self._commit(r, s.out[0], self.logits[s.rid][0] if self.record_logits else None)
                    finished |= len(r.out) >= r.n_out
                    continue
            # B. the longest run of leading full chunks another request already has
            best_m, best = r.prefilled, None
            for d in self._known:
                if d is r or d.done < CHUNK or not kv.valid(d.slot, d.gen):
                    continue
                lim = min(d.done // CHUNK, len(r.keys), len(d.keys))
                c = 0
                while c < lim and r.keys[c] == d.keys[c]:
                    c += 1
                m = c * CHUNK
                if m == P and (c - 1) not in d.hidden:  # no stored hidden state: compute the last chunk
                    m -= CHUNK
                if m > best_m:
                    best_m, best = m, d
            if best is None or r.prompt[:best_m] != best.prompt[:best_m]:  # (guards against a hash clash)
                continue
            lo = r.prefilled
            kv.copy(best.slot, r.slot, lo, best_m)
            for c in range(lo // CHUNK, best_m // CHUNK):
                if c in best.hidden:
                    r.hidden[c] = best.hidden[c]
            r.prefilled = r.done = best_m
            self.stats["prefix_hits"] += 1
            self.stats["reused_chunks"] += (best_m - lo) // CHUNK
            if best_m == P:
                logits = self.rt.head_logits(r.hidden[P // CHUNK - 1], self.logits_rows)
                t = int(torch.argmax(logits))  # host sync
                self._commit(r, t, logits.clone() if self.record_logits else None)
                self.stats["reused_first_tokens"] += 1
                finished |= len(r.out) >= r.n_out
        return finished


VARIANTS = {
    "optimized": {"graphs": True, "partial_graphs": True, "batched_decode": True,
                  "streams": True, "slice_ms": 20.0, "step_ms": 110.0,
                  "prefix": True},
    # The eager path disables both optimizations. Use batched_decode=False alone to isolate batching.
    "ablation": {"graphs": False, "batched_decode": False, "streams": True, "slice_ms": 20.0,
                 "step_ms": 110.0, "prefix": True},
}


def make_engine(context: Context, variant: Literal["optimized", "ablation"] = "optimized", **overrides) -> Engine:
    """Adapter factory: a fresh engine (empty queue and KV state) for one replay. Uses context.target,
    context.device and context.max_active; EOS (context.eos_id) is an ordinary token here, every
    request emits exactly output_tokens tokens. `overrides` (experiments only) replace settings."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    return ExactEngine(context, **{**VARIANTS[variant], **overrides})
