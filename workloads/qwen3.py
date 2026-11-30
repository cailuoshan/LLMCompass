from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from software_model.elementwise import (
    EmbeddingLookup,
    KVCacheUpdate,
    ResidualAdd,
    SwiGLU,
)
from software_model.matmul import BatchedMatmul, Matmul
from software_model.operators import Operator
from software_model.quant_dequant import DtypeCast
from software_model.rmsnorm import RMSNorm
from software_model.rope import RoPE
from software_model.softmax import Softmax
from software_model.utils import Tensor, data_type_dict
from workloads.model_spec import ModelSpec, RunSpec


@dataclass
class OpNode:
    """A single scheduled operator node in a workload graph (hardware-agnostic)."""

    name: str
    stage: str
    op: Operator
    repeat: int = 1
    residency: str = "cold_dram"
    writeback_to_dram: Optional[bool] = None


def _append_matmul(
    nodes: List[OpNode],
    name: str,
    stage: str,
    x: Tensor,
    w_shape: List[int],
    repeat: int,
    run: RunSpec,
    enable_cast: bool,
) -> Tensor:
    in_dt = x.data_type
    fp32 = data_type_dict["fp32"]
    store_dt = fp32 if enable_cast else in_dt

    mm = Matmul(in_dt, store_dt)
    out = mm(x, Tensor(w_shape, in_dt))
    nodes.append(
        OpNode(
            name=name,
            stage=stage,
            op=mm,
            repeat=repeat,
            residency=run.residency,
            writeback_to_dram=run.writeback_to_dram,
        )
    )
    if enable_cast:
        cast_op = DtypeCast(fp32, in_dt)
        out = cast_op(out)
        nodes.append(
            OpNode(
                name=f"{name}_cast",
                stage=stage,
                op=cast_op,
                repeat=repeat,
                residency=run.residency,
                writeback_to_dram=run.writeback_to_dram,
            )
        )
    return out


def _append_bmm(
    nodes: List[OpNode],
    name: str,
    stage: str,
    x1: Tensor,
    x2: Tensor,
    repeat: int,
    run: RunSpec,
    enable_cast: bool,
) -> Tensor:
    in_dt = x1.data_type
    fp32 = data_type_dict["fp32"]
    store_dt = fp32 if enable_cast else in_dt

    bmm = BatchedMatmul(in_dt, store_dt)
    out = bmm(x1, x2)
    nodes.append(
        OpNode(
            name=name,
            stage=stage,
            op=bmm,
            repeat=repeat,
            residency=run.residency,
            writeback_to_dram=run.writeback_to_dram,
        )
    )
    if enable_cast:
        cast_op = DtypeCast(fp32, in_dt)
        out = cast_op(out)
        nodes.append(
            OpNode(
                name=f"{name}_cast",
                stage=stage,
                op=cast_op,
                repeat=repeat,
                residency=run.residency,
                writeback_to_dram=run.writeback_to_dram,
            )
        )
    return out


def build_qwen3_graph(model: ModelSpec, run: RunSpec) -> List[OpNode]:
    """Build llama.cpp-aligned Qwen3 Dense inference graph as a flat list of OpNodes."""
    if model.architecture != "qwen3":
        raise ValueError(f"build_qwen3_graph expects 'qwen3', got '{model.architecture}'")

    dt = data_type_dict[model.dtype]
    kv_dt = data_type_dict[run.kv_dtype]
    enable_cast = True if run.enable_bf16_cast is None else run.enable_bf16_cast

    L = model.num_hidden_layers
    D = model.hidden_size
    F = model.intermediate_size
    Hq = model.num_attention_heads
    Hkv = model.num_key_value_heads
    dh = model.head_dim
    V = model.vocab_size

    # Slice prompt into llama.cpp microbatches (prefill) or single step (decode)
    microbatches = []
    if run.mode == "prefill":
        remaining = run.prompt_len
        cur_past = run.past_len
        while remaining > 0:
            t = min(remaining, run.n_ubatch)
            remaining -= t
            microbatches.append((t, cur_past, remaining == 0))
            cur_past += t
    else:
        microbatches.append((1, run.past_len, True))

    nodes: List[OpNode] = []

    for T, cur_past, is_last_ubatch in microbatches:
        S = cur_past + T

        # 1. Embedding lookup (GET_ROWS)
        emb = EmbeddingLookup(dt, V, D)
        hidden = emb(T)
        nodes.append(
            OpNode(
                name="embedding",
                stage="embedding",
                op=emb,
                repeat=1,
                residency=run.residency,
                writeback_to_dram=run.writeback_to_dram,
            )
        )

        # 2. L homogeneous Qwen3 Transformer layers
        attn_norm = RMSNorm(dt)
        h_norm = attn_norm(hidden)
        nodes.append(OpNode("attn_norm", "attention", attn_norm, L, run.residency, run.writeback_to_dram))

        q_flat = _append_matmul(nodes, "q_proj", "attention", h_norm, [D, Hq * dh], L, run, enable_cast)
        k_flat = _append_matmul(nodes, "k_proj", "attention", h_norm, [D, Hkv * dh], L, run, enable_cast)
        v_flat = _append_matmul(nodes, "v_proj", "attention", h_norm, [D, Hkv * dh], L, run, enable_cast)

        q_heads = Tensor([T, Hq, dh], dt)
        k_heads = Tensor([T, Hkv, dh], dt)
        v_heads = Tensor([T, Hkv, dh], dt)

        if model.qk_norm:
            q_norm = RMSNorm(dt)
            q_heads = q_norm(q_heads)
            nodes.append(OpNode("q_norm", "attention", q_norm, L, run.residency, run.writeback_to_dram))

            k_norm = RMSNorm(dt)
            k_heads = k_norm(k_heads)
            nodes.append(OpNode("k_norm", "attention", k_norm, L, run.residency, run.writeback_to_dram))

        q_rope = RoPE(dt, rotary_dim=dh)
        q_heads = q_rope(q_heads)
        nodes.append(OpNode("q_rope", "attention", q_rope, L, run.residency, run.writeback_to_dram))

        k_rope = RoPE(dt, rotary_dim=dh)
        k_heads = k_rope(k_heads)
        nodes.append(OpNode("k_rope", "attention", k_rope, L, run.residency, run.writeback_to_dram))

        kv_upd = KVCacheUpdate(kv_dt)
        kv_upd(Tensor([T, Hkv, dh], kv_dt), Tensor([T, Hkv, dh], kv_dt))
        nodes.append(OpNode("kv_cache_update", "attention", kv_upd, L, run.residency, run.writeback_to_dram))

        # GQA causal attention: persistent KV uses Hkv, logical compute spans Hq heads
        q_attn = Tensor([Hq, T, dh], dt)
        k_attn = Tensor([Hq, dh, S], dt)
        v_attn = Tensor([Hq, S, dh], dt)
        scores = _append_bmm(nodes, "qk_matmul", "attention", q_attn, k_attn, L, run, enable_cast)

        sm = Softmax(dt)
        probs = sm(scores)
        nodes.append(OpNode("attn_softmax", "attention", sm, L, run.residency, run.writeback_to_dram))

        ctx = _append_bmm(nodes, "av_matmul", "attention", probs, v_attn, L, run, enable_cast)
        ctx_flat = Tensor([T, Hq * dh], dt)

        attn_out = _append_matmul(nodes, "o_proj", "attention", ctx_flat, [Hq * dh, D], L, run, enable_cast)

        res1 = ResidualAdd(dt)
        hidden = res1(hidden, attn_out)
        nodes.append(OpNode("attn_residual", "attention", res1, L, run.residency, run.writeback_to_dram))

        # FFN (RMSNorm + SwiGLU + Down + Residual)
        ffn_norm = RMSNorm(dt)
        h_ffn = ffn_norm(hidden)
        nodes.append(OpNode("ffn_norm", "ffn", ffn_norm, L, run.residency, run.writeback_to_dram))

        gate = _append_matmul(nodes, "ffn_gate", "ffn", h_ffn, [D, F], L, run, enable_cast)
        up = _append_matmul(nodes, "ffn_up", "ffn", h_ffn, [D, F], L, run, enable_cast)

        swiglu = SwiGLU(dt)
        act = swiglu(gate, up)
        nodes.append(OpNode("ffn_swiglu", "ffn", swiglu, L, run.residency, run.writeback_to_dram))

        ffn_out = _append_matmul(nodes, "ffn_down", "ffn", act, [F, D], L, run, enable_cast)

        res2 = ResidualAdd(dt)
        hidden = res2(hidden, ffn_out)
        nodes.append(OpNode("ffn_residual", "ffn", res2, L, run.residency, run.writeback_to_dram))

        # 3. Final RMSNorm & LM head (only on the last microbatch, for R requested rows)
        if is_last_ubatch:
            R = min(run.output_logits_rows, T)
            h_last = Tensor([R, D], dt)
            final_norm = RMSNorm(dt)
            h_last = final_norm(h_last)
            nodes.append(OpNode("final_norm", "lm_head", final_norm, 1, run.residency, run.writeback_to_dram))
            _ = _append_matmul(nodes, "lm_head", "lm_head", h_last, [D, V], 1, run, enable_cast)

    return nodes


GRAPH_BUILDERS: Dict[str, Callable[[ModelSpec, RunSpec], List[OpNode]]] = {
    "qwen3": build_qwen3_graph,
}


def build_graph(model: ModelSpec, run: RunSpec) -> List[OpNode]:
    if model.architecture not in GRAPH_BUILDERS:
        raise ValueError(
            f"No graph builder registered for architecture '{model.architecture}'. "
            f"Available: {list(GRAPH_BUILDERS.keys())}"
        )
    return GRAPH_BUILDERS[model.architecture](model, run)
