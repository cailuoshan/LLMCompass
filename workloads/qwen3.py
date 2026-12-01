from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from software_model.elementwise import (
    ContiguousCopy,
    ElementwiseMul,
    EmbeddingLookup,
    KVCacheUpdate,
    ResidualAdd,
    SetRows,
    SwiGLU,
)
from software_model.matmul import BatchedMatmul, Matmul
from software_model.operators import Operator
from software_model.quant_dequant import DtypeCast
from software_model.rmsnorm import RMSNorm
from software_model.rope import RoPE
from software_model.softmax import Softmax
from software_model.utils import DataType, Tensor, data_type_dict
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
    exec_stream: str = "vector"  # "matrix" (CUTE) or "vector" (CPU/VPU)
    deps: Tuple[str, ...] = ()


def _append_matmul(
    nodes: List[OpNode],
    name: str,
    stage: str,
    x: Tensor,
    w_shape: List[int],
    repeat: int,
    run: RunSpec,
    enable_cast: bool,
    compute_dt: Optional[DataType] = None,
    weight_dt: Optional[DataType] = None,
    allow_rvv_fallback: bool = False,
    deps: Tuple[str, ...] = (),
) -> Tuple[Tensor, str]:
    in_dt = x.data_type
    w_dt = weight_dt if weight_dt is not None else in_dt
    comp_dt = compute_dt if compute_dt is not None else in_dt
    fp32 = data_type_dict["fp32"]
    store_dt = fp32 if (enable_cast or in_dt.name == "fp32") else in_dt

    # When weight is Q8_0 (llama.cpp convention: W [M=out, K] * X [K, N=T] = Y [M, N]),
    # orient as M=out_features, N=T, K=in_features to match llama.cpp AME dispatch.
    if w_dt.name == "q8_0":
        T = x.shape[0]
        K, out_features = w_shape
        mm = Matmul(
            comp_dt,
            store_dt,
            input1_data_type=w_dt,
            input2_data_type=in_dt,
            allow_rvv_fallback=allow_rvv_fallback,
        )
        _ = mm(Tensor([out_features, K], w_dt), Tensor([K, T], in_dt))
        out = Tensor([T, out_features], store_dt)
    else:
        mm = Matmul(
            comp_dt,
            store_dt,
            input1_data_type=in_dt,
            input2_data_type=w_dt,
            allow_rvv_fallback=allow_rvv_fallback,
        )
        out = mm(x, Tensor(w_shape, w_dt))

    nodes.append(
        OpNode(
            name=name,
            stage=stage,
            op=mm,
            repeat=repeat,
            residency=run.residency,
            writeback_to_dram=run.writeback_to_dram,
            exec_stream="matrix",
            deps=deps,
        )
    )
    last_name = name
    if enable_cast and store_dt.name != in_dt.name:
        cast_op = DtypeCast(store_dt, in_dt)
        out = cast_op(out)
        cast_name = f"{name}_cast"
        nodes.append(
            OpNode(
                name=cast_name,
                stage=stage,
                op=cast_op,
                repeat=repeat,
                residency=run.residency,
                writeback_to_dram=run.writeback_to_dram,
                exec_stream="vector",
                deps=(name,),
            )
        )
        last_name = cast_name
    return out, last_name


def _append_bmm(
    nodes: List[OpNode],
    name: str,
    stage: str,
    x1: Tensor,
    x2: Tensor,
    repeat: int,
    run: RunSpec,
    enable_cast: bool,
    compute_dt: Optional[DataType] = None,
    output_dt: Optional[DataType] = None,
    src0_unique_batches: Optional[int] = None,
    deps: Tuple[str, ...] = (),
) -> Tuple[Tensor, str]:
    comp_dt = compute_dt if compute_dt is not None else x1.data_type
    fp32 = data_type_dict["fp32"]
    if output_dt is not None:
        store_dt = output_dt
    else:
        store_dt = fp32 if enable_cast else x1.data_type

    bmm = BatchedMatmul(
        comp_dt,
        store_dt,
        input1_data_type=x1.data_type,
        input2_data_type=x2.data_type,
        src0_unique_batches=src0_unique_batches,
    )
    out = bmm(x1, x2)
    nodes.append(
        OpNode(
            name=name,
            stage=stage,
            op=bmm,
            repeat=repeat,
            residency=run.residency,
            writeback_to_dram=run.writeback_to_dram,
            exec_stream="matrix",
            deps=deps,
        )
    )
    last_name = name
    if enable_cast and output_dt is None and store_dt.name != x1.data_type.name:
        cast_op = DtypeCast(store_dt, x1.data_type)
        out = cast_op(out)
        cast_name = f"{name}_cast"
        nodes.append(
            OpNode(
                name=cast_name,
                stage=stage,
                op=cast_op,
                repeat=repeat,
                residency=run.residency,
                writeback_to_dram=run.writeback_to_dram,
                exec_stream="vector",
                deps=(name,),
            )
        )
        last_name = cast_name
    return out, last_name


def _append_norm(
    nodes: List[OpNode],
    prefix: str,
    stage: str,
    x: Tensor,
    scale_dim: int,
    repeat: int,
    run: RunSpec,
    deps: Tuple[str, ...] = (),
) -> Tuple[Tensor, str]:
    dt = x.data_type
    if run.split_norm_scale:
        rms = RMSNorm(dt, with_scale=False)
        y = rms(x)
        rms_name = f"{prefix}_rms"
        nodes.append(
            OpNode(rms_name, stage, rms, repeat, run.residency, run.writeback_to_dram, "vector", deps)
        )
        mul = ElementwiseMul(dt)
        y = mul(y, Tensor([scale_dim], dt))
        scale_name = f"{prefix}_scale"
        nodes.append(
            OpNode(scale_name, stage, mul, repeat, run.residency, run.writeback_to_dram, "vector", (rms_name,))
        )
        return y, scale_name
    rms = RMSNorm(dt, with_scale=True)
    y = rms(x)
    nodes.append(
        OpNode(prefix, stage, rms, repeat, run.residency, run.writeback_to_dram, "vector", deps)
    )
    return y, prefix


def build_qwen3_graph(model: ModelSpec, run: RunSpec) -> List[OpNode]:
    """Build llama.cpp-aligned Qwen3 Dense inference graph as a flat list of OpNodes."""
    if model.architecture != "qwen3":
        raise ValueError(f"build_qwen3_graph expects 'qwen3', got '{model.architecture}'")

    w_dt = data_type_dict[model.dtype]
    act_dt = data_type_dict[run.act_dtype] if run.act_dtype is not None else w_dt
    kv_dt = data_type_dict[run.kv_dtype]
    linear_comp_dt = data_type_dict["int8"] if w_dt.name == "q8_0" else act_dt
    attn_comp_dt = (
        data_type_dict[run.attn_compute_dtype]
        if run.attn_compute_dtype is not None
        else act_dt
    )
    if run.enable_bf16_cast is None:
        enable_cast = act_dt.name != "fp32"
    else:
        enable_cast = run.enable_bf16_cast
    use_rvv_fallback = run.split_norm_scale or (w_dt.name == "q8_0")

    L = (
        run.num_layers_override
        if run.num_layers_override is not None
        else model.num_hidden_layers
    )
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
        S = run.kv_len if run.kv_len is not None else (cur_past + T)

        # 1. Embedding lookup (GET_ROWS)
        if not run.block_only:
            emb = EmbeddingLookup(w_dt, V, D, output_data_type=act_dt)
            hidden = emb(T)
            nodes.append(
                OpNode(
                    name="embedding",
                    stage="embedding",
                    op=emb,
                    repeat=1,
                    residency=run.residency,
                    writeback_to_dram=run.writeback_to_dram,
                    exec_stream="vector",
                    deps=(),
                )
            )
            block_in_deps: Tuple[str, ...] = ("embedding",)
        else:
            hidden = Tensor([T, D], act_dt)
            block_in_deps = ()

        # 2. L homogeneous Qwen3 Transformer layers (explicit DAG deps & matrix/vector streams)
        h_norm, h_norm_node = _append_norm(
            nodes, "attn_norm", "attention", hidden, D, L, run, deps=block_in_deps
        )

        q_flat, q_proj_node = _append_matmul(
            nodes,
            "q_proj",
            "attention",
            h_norm,
            [D, Hq * dh],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(h_norm_node,),
        )
        q_heads = Tensor([T, Hq, dh], act_dt)
        q_cur_node = q_proj_node
        if model.qk_norm:
            q_heads, q_cur_node = _append_norm(
                nodes, "q_norm", "attention", q_heads, dh, L, run, deps=(q_cur_node,)
            )
        q_rope = RoPE(act_dt, rotary_dim=dh)
        q_heads = q_rope(q_heads)
        nodes.append(
            OpNode(
                "q_rope",
                "attention",
                q_rope,
                L,
                run.residency,
                run.writeback_to_dram,
                "vector",
                (q_cur_node,),
            )
        )

        # Follow llama.cpp Qwen3 order: v_proj before k_proj (also exposes Q post-proc || v_proj overlap)
        v_flat, v_proj_node = _append_matmul(
            nodes,
            "v_proj",
            "attention",
            h_norm,
            [D, Hkv * dh],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(h_norm_node,),
        )

        k_flat, k_proj_node = _append_matmul(
            nodes,
            "k_proj",
            "attention",
            h_norm,
            [D, Hkv * dh],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(h_norm_node,),
        )
        k_heads = Tensor([T, Hkv, dh], act_dt)
        k_cur_node = k_proj_node
        if model.qk_norm:
            k_heads, k_cur_node = _append_norm(
                nodes, "k_norm", "attention", k_heads, dh, L, run, deps=(k_cur_node,)
            )
        k_rope = RoPE(act_dt, rotary_dim=dh)
        k_heads = k_rope(k_heads)
        nodes.append(
            OpNode(
                "k_rope",
                "attention",
                k_rope,
                L,
                run.residency,
                run.writeback_to_dram,
                "vector",
                (k_cur_node,),
            )
        )

        if run.split_norm_scale:
            # llama.cpp non-FA: separate K & V SET_ROWS (V uses v_trans=true -> elementwise indices)
            k_set = SetRows(act_dt, kv_dt)
            k_set(Tensor([T, Hkv * dh], act_dt), num_indices=T)
            nodes.append(
                OpNode(
                    "k_cache_write",
                    "attention",
                    k_set,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    ("k_rope",),
                )
            )

            v_set = SetRows(act_dt, kv_dt)
            v_set(Tensor([T * Hkv * dh], act_dt), num_indices=T * Hkv * dh)
            nodes.append(
                OpNode(
                    "v_cache_write",
                    "attention",
                    v_set,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    (v_proj_node,),
                )
            )

            # kq: depends only on q_rope & k_cache_write (independent of v_cache_write!)
            k_attn = Tensor([Hq, S, dh], kv_dt)
            q_attn = Tensor([Hq, dh, T], act_dt)
            scores, kq_node = _append_bmm(
                nodes,
                "kq",
                "attention",
                k_attn,
                q_attn,
                L,
                run,
                enable_cast=False,
                compute_dt=attn_comp_dt,
                output_dt=act_dt,
                src0_unique_batches=Hkv,
                deps=("q_rope", "k_cache_write"),
            )

            sm = Softmax(act_dt)
            probs = sm(Tensor([Hq, T, S], act_dt), mask=Tensor([T, S], act_dt))
            nodes.append(
                OpNode(
                    "attn_softmax",
                    "attention",
                    sm,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    (kq_node,),
                )
            )

            # kqv: depends on attn_softmax & v_cache_write
            v_attn = Tensor([Hq, dh, S], kv_dt)
            probs_t = Tensor([Hq, S, T], act_dt)
            ctx, kqv_node = _append_bmm(
                nodes,
                "kqv",
                "attention",
                v_attn,
                probs_t,
                L,
                run,
                enable_cast=False,
                compute_dt=attn_comp_dt,
                output_dt=act_dt,
                src0_unique_batches=Hkv,
                deps=("attn_softmax", "v_cache_write"),
            )

            reorder = ContiguousCopy(act_dt)
            ctx_flat = reorder(ctx, output_shape=[T, Hq * dh])
            nodes.append(
                OpNode(
                    "attention_reorder",
                    "attention",
                    reorder,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    (kqv_node,),
                )
            )
            o_in_node = "attention_reorder"
        else:
            kv_upd = KVCacheUpdate(kv_dt)
            kv_upd(Tensor([T, Hkv, dh], kv_dt), Tensor([T, Hkv, dh], kv_dt))
            nodes.append(
                OpNode(
                    "kv_cache_update",
                    "attention",
                    kv_upd,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    ("k_rope", v_proj_node),
                )
            )

            # GQA causal attention: persistent KV uses Hkv, logical compute spans Hq heads
            q_attn = Tensor([Hq, T, dh], act_dt)
            k_attn = Tensor([Hq, dh, S], act_dt)
            v_attn = Tensor([Hq, S, dh], act_dt)
            scores, qk_node = _append_bmm(
                nodes,
                "qk_matmul",
                "attention",
                q_attn,
                k_attn,
                L,
                run,
                enable_cast,
                deps=("q_rope", "kv_cache_update"),
            )

            sm = Softmax(act_dt)
            probs = sm(scores)
            nodes.append(
                OpNode(
                    "attn_softmax",
                    "attention",
                    sm,
                    L,
                    run.residency,
                    run.writeback_to_dram,
                    "vector",
                    (qk_node,),
                )
            )

            ctx, av_node = _append_bmm(
                nodes,
                "av_matmul",
                "attention",
                probs,
                v_attn,
                L,
                run,
                enable_cast,
                deps=("attn_softmax", "kv_cache_update"),
            )
            ctx_flat = Tensor([T, Hq * dh], act_dt)
            o_in_node = av_node

        attn_out, o_proj_node = _append_matmul(
            nodes,
            "o_proj",
            "attention",
            ctx_flat,
            [Hq * dh, D],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(o_in_node,),
        )

        res1 = ResidualAdd(act_dt)
        hidden = res1(hidden, attn_out)
        nodes.append(
            OpNode(
                "attn_residual",
                "attention",
                res1,
                L,
                run.residency,
                run.writeback_to_dram,
                "vector",
                (o_proj_node,),
            )
        )

        # FFN (RMSNorm + SwiGLU + Down + Residual)
        h_ffn, h_ffn_node = _append_norm(
            nodes, "ffn_norm", "ffn", hidden, D, L, run, deps=("attn_residual",)
        )

        gate, gate_node = _append_matmul(
            nodes,
            "ffn_gate",
            "ffn",
            h_ffn,
            [D, F],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(h_ffn_node,),
        )
        up, up_node = _append_matmul(
            nodes,
            "ffn_up",
            "ffn",
            h_ffn,
            [D, F],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=(h_ffn_node,),
        )

        swiglu = SwiGLU(act_dt)
        act = swiglu(gate, up)
        nodes.append(
            OpNode(
                "ffn_swiglu",
                "ffn",
                swiglu,
                L,
                run.residency,
                run.writeback_to_dram,
                "vector",
                (gate_node, up_node),
            )
        )

        ffn_out, ffn_down_node = _append_matmul(
            nodes,
            "ffn_down",
            "ffn",
            act,
            [F, D],
            L,
            run,
            enable_cast,
            compute_dt=linear_comp_dt,
            weight_dt=w_dt,
            allow_rvv_fallback=use_rvv_fallback,
            deps=("ffn_swiglu",),
        )

        res2 = ResidualAdd(act_dt)
        hidden = res2(hidden, ffn_out)
        nodes.append(
            OpNode(
                "ffn_residual",
                "ffn",
                res2,
                L,
                run.residency,
                run.writeback_to_dram,
                "vector",
                ("attn_residual", ffn_down_node),
            )
        )

        # 3. Final RMSNorm & LM head (only on the last microbatch, for R requested rows)
        if is_last_ubatch and not run.block_only:
            R = min(run.output_logits_rows, T)
            h_last = Tensor([R, D], act_dt)
            h_last, final_norm_node = _append_norm(
                nodes, "final_norm", "lm_head", h_last, D, 1, run, deps=("ffn_residual",)
            )
            _, _ = _append_matmul(
                nodes,
                "lm_head",
                "lm_head",
                h_last,
                [D, V],
                1,
                run,
                enable_cast,
                compute_dt=linear_comp_dt,
                weight_dt=w_dt,
                allow_rvv_fallback=use_rvv_fallback,
                deps=(final_norm_node,),
            )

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
