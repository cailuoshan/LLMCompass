import argparse
from dataclasses import asdict
import json
from math import ceil
import os
import sys
from typing import Any, Dict, List, Tuple

LLMCOMPASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LLMCOMPASS_ROOT not in sys.path:
    sys.path.insert(0, LLMCOMPASS_ROOT)

from design_space_exploration.dse import read_architecture_template, template_to_system
from hardware_model.system import System
from workloads.model_spec import ModelSpec, RunSpec, load_model_spec
from workloads.qwen3 import OpNode, build_graph


def _op_cache_key(node: OpNode) -> Tuple[Any, ...]:
    op = node.op
    op_cls = type(op).__name__
    shape = getattr(op, "shape", None)
    if shape is None:
        in1 = getattr(op, "input1_shape", None)
        in2 = getattr(op, "input2_shape", None)
        shape = (tuple(in1) if in1 else None, tuple(in2) if in2 else None)
    else:
        shape = tuple(shape)
    in_dt = op.data_type.name if getattr(op, "data_type", None) is not None else None
    out_dt = (
        op.output_data_type.name
        if getattr(op, "output_data_type", None) is not None
        else (
            op.dst_data_type.name
            if getattr(op, "dst_data_type", None) is not None
            else in_dt
        )
    )
    in1_dt = (
        op.input1_data_type.name
        if getattr(op, "input1_data_type", None) is not None
        else in_dt
    )
    in2_dt = (
        op.input2_data_type.name
        if getattr(op, "input2_data_type", None) is not None
        else in_dt
    )
    extra = (
        getattr(op, "with_scale", None),
        getattr(op, "num_indices", None),
        getattr(op, "mask_bytes", None),
        getattr(op, "scale_elems", None),
        getattr(op, "src0_unique_batches", None),
        getattr(op, "allow_rvv_fallback", None),
    )
    return (
        op_cls,
        shape,
        in_dt,
        in1_dt,
        in2_dt,
        out_dt,
        extra,
        node.residency,
        node.writeback_to_dram,
    )


def _schedule_async_dag_segment(
    seg_items: List[Tuple[OpNode, Dict[str, Any]]],
    device,
) -> Tuple[int, int, Dict[str, Dict[str, int]]]:
    """2-stream (matrix/CUTE + vector/CPU-VPU) DAG list scheduler with shared L3/DRAM BW arbitration.

    Returns (makespan_cycles, bw_contention_cycles, per_node_stats).
    """
    cm = device.compute_module
    dram_bw = device.io_module.bandwidth / cm.clock_freq
    has_l3 = cm.l3_size > 0
    l3_bw = (
        cm.l3_bandwidth_per_cycle
        if cm.l3_bandwidth_per_cycle is not None
        else dram_bw
    )

    stream_free = {"matrix": 0, "vector": 0}
    finish_t: Dict[str, int] = {}
    intervals: List[Dict[str, Any]] = []

    for node, bd in seg_items:
        exec_unit = str(bd.get("exec_unit", ""))
        stream = "vector" if exec_unit.startswith("RVV") else node.exec_stream
        dur = int(bd.get("node_ideal_cycles_pipelined", bd["total_cycles"]))
        dep_finish = max((finish_t[d] for d in node.deps if d in finish_t), default=0)
        start = max(stream_free[stream], dep_finish)
        end = start + dur
        stream_free[stream] = end
        finish_t[node.name] = end
        intervals.append(
            {
                "name": node.name,
                "stream": stream,
                "start": start,
                "end": end,
                "dur": dur,
                "l3_bytes": int(bd.get("l3_moved_bytes", 0)),
                "dram_bytes": int(bd.get("dram_moved_bytes", 0)),
                "overlapped": 0,
                "bw_stall": 0,
            }
        )

    if not intervals:
        return 0, 0, {}

    # Elementary interval sweep for shared L3 / DRAM bus bandwidth arbitration
    events = sorted({iv["start"] for iv in intervals} | {iv["end"] for iv in intervals})
    makespan = 0
    total_bw_contention = 0

    for t_a, t_b in zip(events[:-1], events[1:]):
        dt = t_b - t_a
        if dt <= 0:
            continue
        active_m = None
        active_v = None
        for iv in intervals:
            if iv["start"] <= t_a and t_b <= iv["end"]:
                if iv["stream"] == "matrix":
                    active_m = iv
                else:
                    active_v = iv

        if active_m is not None and active_v is not None:
            fm = dt / active_m["dur"] if active_m["dur"] > 0 else 0.0
            fv = dt / active_v["dur"] if active_v["dur"] > 0 else 0.0
            l3_b = active_m["l3_bytes"] * fm + active_v["l3_bytes"] * fv
            dram_b = active_m["dram_bytes"] * fm + active_v["dram_bytes"] * fv
            l3_need = ceil(l3_b / l3_bw) if (has_l3 and l3_b > 0) else 0
            dram_need = ceil(dram_b / dram_bw) if dram_b > 0 else 0
            dt_eff = max(dt, l3_need, dram_need)
            stall = dt_eff - dt
            total_bw_contention += stall
            active_m["overlapped"] += dt
            active_v["overlapped"] += dt
            active_m["bw_stall"] += stall
            active_v["bw_stall"] += stall
            makespan += dt_eff
        else:
            makespan += dt

    per_node = {
        iv["name"]: {
            "stream": iv["stream"],
            "async_op_cycles": iv["dur"],
            "overlapped_cycles": iv["overlapped"],
            "bw_stall_cycles": iv["bw_stall"],
        }
        for iv in intervals
    }
    return makespan, total_bw_contention, per_node


def run_workload(
    model: ModelSpec,
    run: RunSpec,
    system: System,
    compile_mode: str = "heuristic-XSAI",
) -> Dict[str, Any]:
    """Execute a decoupled workload graph on a target LLMCompass System."""
    device = system.device
    clock_freq = device.compute_module.clock_freq
    nodes = build_graph(model, run)

    sim_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    stage_totals: Dict[str, Dict[str, Any]] = {}
    op_totals: Dict[str, Dict[str, Any]] = {}

    total_cycles = 0
    total_node_ideal_serial = 0
    total_latency_s = 0.0
    total_dram_bytes = 0

    node_bds: List[Tuple[OpNode, Dict[str, Any]]] = []
    for node in nodes:
        key = _op_cache_key(node)
        if key not in sim_cache:
            lat = node.op.compile_and_simulate(
                device,
                compile_mode,
                residency=node.residency,
                writeback_to_dram=node.writeback_to_dram,
            )
            bd = dict(node.op.breakdown)
            bd["latency_s"] = lat
            sim_cache[key] = bd

        bd = sim_cache[key]
        node_bds.append((node, bd))
        rep = node.repeat
        node_cycles = int(bd["total_cycles"]) * rep
        node_matrix_cycles = int(bd.get("matrix_ideal_cycles", bd["total_cycles"])) * rep
        node_pre_cvt = int(bd.get("pre_convert_cycles", 0)) * rep
        node_post_cvt = int(bd.get("post_convert_cycles", 0)) * rep
        node_ideal_serial = int(bd.get("node_ideal_cycles_serial", bd["total_cycles"])) * rep
        node_ideal_pipe = int(bd.get("node_ideal_cycles_pipelined", bd["total_cycles"])) * rep
        node_lat = bd["latency_s"] * rep
        node_dram_b = int(bd.get("dram_moved_bytes", 0)) * rep

        total_cycles += node_cycles
        total_node_ideal_serial += node_ideal_serial
        total_latency_s += node_lat
        total_dram_bytes += node_dram_b

        st = stage_totals.setdefault(
            node.stage, {"cycles": 0, "latency_s": 0.0, "dram_moved_bytes": 0}
        )
        st["cycles"] += node_cycles
        st["latency_s"] += node_lat
        st["dram_moved_bytes"] += node_dram_b

        exec_unit = str(bd.get("exec_unit", ""))
        eff_stream = "vector" if exec_unit.startswith("RVV") else node.exec_stream
        ot = op_totals.setdefault(
            node.name,
            {
                "name": node.name,
                "stage": node.stage,
                "op_type": bd["op_type"],
                "exec_stream": eff_stream,
                "count": 0,
                "cycles": 0,
                "matrix_ideal_cycles": 0,
                "pre_convert_cycles": 0,
                "post_convert_cycles": 0,
                "node_ideal_cycles_serial": 0,
                "node_ideal_cycles_pipelined": 0,
                "async_overlapped_cycles": 0,
                "async_bw_stall_cycles": 0,
                "latency_s": 0.0,
                "dram_moved_bytes": 0,
            },
        )
        ot["count"] += rep
        ot["cycles"] += node_cycles
        ot["matrix_ideal_cycles"] += node_matrix_cycles
        ot["pre_convert_cycles"] += node_pre_cvt
        ot["post_convert_cycles"] += node_post_cvt
        ot["node_ideal_cycles_serial"] += node_ideal_serial
        ot["node_ideal_cycles_pipelined"] += node_ideal_pipe
        ot["latency_s"] += node_lat
        ot["dram_moved_bytes"] += node_dram_b

    # Always compute 2-stream async_dag makespan (grouping contiguous segments of identical repeat)
    async_dag_cycles = 0
    async_bw_contention_cycles = 0
    idx = 0
    while idx < len(node_bds):
        seg_rep = node_bds[idx][0].repeat
        seg: List[Tuple[OpNode, Dict[str, Any]]] = []
        seen_names = set()
        while idx < len(node_bds) and node_bds[idx][0].repeat == seg_rep and node_bds[idx][0].name not in seen_names:
            seen_names.add(node_bds[idx][0].name)
            seg.append(node_bds[idx])
            idx += 1
        seg_ms, seg_stall, seg_stats = _schedule_async_dag_segment(seg, device)
        async_dag_cycles += seg_ms * seg_rep
        async_bw_contention_cycles += seg_stall * seg_rep
        for name, st_info in seg_stats.items():
            op_totals[name]["async_overlapped_cycles"] += st_info["overlapped_cycles"] * seg_rep
            op_totals[name]["async_bw_stall_cycles"] += st_info["bw_stall_cycles"] * seg_rep

    effective_total_cycles = (
        async_dag_cycles if run.schedule_mode == "async_dag" else total_cycles
    )
    effective_latency_s = effective_total_cycles / clock_freq

    num_tokens = run.prompt_len if run.mode == "prefill" else 1
    total_ctx = (run.past_len + run.prompt_len) if run.mode == "prefill" else (run.past_len + 1)
    kv_per_tok = model.kv_bytes_per_token(run.kv_dtype)

    return {
        "model": asdict(model),
        "run": asdict(run),
        "memory": {
            "weight_bytes": model.weight_bytes(),
            "kv_bytes_per_token": kv_per_tok,
            "kv_bytes_total": kv_per_tok * total_ctx,
            "total_dram_moved_bytes": total_dram_bytes,
        },
        "summary": {
            "schedule_mode": run.schedule_mode,
            "total_cycles": effective_total_cycles,
            "serial_cycles": total_cycles,
            "node_ideal_serial_cycles": total_node_ideal_serial,
            "async_dag_cycles": async_dag_cycles,
            "async_bw_contention_cycles": async_bw_contention_cycles,
            "total_latency_ms": effective_latency_s * 1e3,
            "tokens_per_second": (num_tokens / effective_latency_s) if effective_latency_s > 0 else 0.0,
        },
        "stages": stage_totals,
        "operators": list(op_totals.values()),
    }


def print_workload_report(result: Dict[str, Any]):
    m = result["model"]
    r = result["run"]
    mem = result["memory"]
    s = result["summary"]

    print(
        f"\n================ {m['name']} ({m['architecture']}, {m['num_hidden_layers']}L, "
        f"D={m['hidden_size']}, Hq/Hkv={m['num_attention_heads']}/{m['num_key_value_heads']}, "
        f"dh={m['head_dim']}, F={m['intermediate_size']}) ================"
    )
    print(
        f"Mode={r['mode']} | prompt_len={r['prompt_len']}, past_len={r['past_len']}, "
        f"ubatch={r['n_ubatch']}, logits_rows={r['output_logits_rows']}, residency={r['residency']}"
    )
    print(
        f"Weights={mem['weight_bytes']/1e6:.2f} MB | KV/tok={mem['kv_bytes_per_token']/1024:.1f} KiB | "
        f"KV total={mem['kv_bytes_total']/1e6:.2f} MB | DRAM moved={mem['total_dram_moved_bytes']/1e6:.2f} MB"
    )
    print(
        f"Total Cycles={s['total_cycles']:,} | Latency={s['total_latency_ms']:.4f} ms | "
        f"Throughput={s['tokens_per_second']:.2f} tok/s"
    )

    print("\n--- Stage Breakdown ---")
    for stage, st in result["stages"].items():
        share = (st["cycles"] / s["total_cycles"] * 100.0) if s["total_cycles"] > 0 else 0.0
        print(
            f"  {stage:<12} {st['cycles']:>14,} cyc  {st['latency_s']*1e3:>10.4f} ms  "
            f"({share:>5.2f}%)  DRAM={st['dram_moved_bytes']/1e6:>8.2f} MB"
        )

    print("\n--- Operator Breakdown ---")
    print(f"{'Name':<22} {'Stage':<10} {'Count':>5} {'Cycles':>14} {'Latency(ms)':>12} {'Share':>7} {'DRAM(MB)':>10}")
    print("-" * 86)
    for op in result["operators"]:
        share = (op["cycles"] / s["total_cycles"] * 100.0) if s["total_cycles"] > 0 else 0.0
        print(
            f"{op['name']:<22} {op['stage']:<10} {op['count']:>5} {op['cycles']:>14,} "
            f"{op['latency_s']*1e3:>12.4f} {share:>6.2f}% {op['dram_moved_bytes']/1e6:>10.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run decoupled LLM workload simulation on LLMCompass.")
    parser.add_argument("--model", required=True, help="Path to HF config.json or GGUF file")
    parser.add_argument(
        "--hardware",
        default=os.path.join(LLMCOMPASS_ROOT, "configs", "XSAI_single_core_bf16.json"),
        help="Path to hardware config JSON",
    )
    parser.add_argument("--mode", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--past-len", type=int, default=0)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--logits-rows", type=int, default=1)
    parser.add_argument("--residency", choices=["cold_dram", "l3_warm", "l2_warm"], default="cold_dram")
    parser.add_argument("--weight-dtype", default=None, help="Override model weight dtype (e.g. q8_0, bf16)")
    parser.add_argument("--act-dtype", default=None, help="Override activation dtype (e.g. fp32, bf16)")
    parser.add_argument("--kv-dtype", default="bf16", help="KV cache dtype (e.g. fp16, bf16)")
    parser.add_argument("--attn-compute-dtype", default=None, help="Attention MatMul compute dtype (e.g. bf16)")
    parser.add_argument("--kv-len", type=int, default=None, help="Override visible KV length (e.g. 256)")
    parser.add_argument("--split-norm-scale", action="store_true", help="Align with llama.cpp 26-node non-FA block")
    parser.add_argument("--layers", type=int, default=None, help="Override number of layers (e.g. 1 or 3)")
    parser.add_argument("--block-only", action="store_true", help="Simulate only Transformer blocks (skip embd/lm_head)")
    parser.add_argument("--schedule-mode", choices=["serial", "async_dag"], default="serial", help="Execution schedule mode")
    parser.add_argument("--dram-bpc", type=float, default=None, help="Override off-chip DRAM bandwidth in Bytes/core-cycle (for FPGA calibration)")
    parser.add_argument("--no-cast", action="store_true", help="Disable standalone FP32->BF16 cast (fused store)")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    model = load_model_spec(args.model, dtype=args.weight_dtype)
    run = RunSpec(
        mode=args.mode,
        prompt_len=args.prompt_len,
        past_len=args.past_len,
        n_ubatch=args.ubatch,
        output_logits_rows=args.logits_rows,
        kv_dtype=args.kv_dtype,
        residency=args.residency,
        enable_bf16_cast=(False if args.no_cast else None),
        act_dtype=args.act_dtype,
        attn_compute_dtype=args.attn_compute_dtype,
        kv_len=args.kv_len,
        split_norm_scale=args.split_norm_scale,
        num_layers_override=args.layers,
        block_only=args.block_only,
        schedule_mode=args.schedule_mode,
    )
    hw_specs = read_architecture_template(args.hardware)
    system = template_to_system(hw_specs)
    if args.dram_bpc is not None:
        system.device.io_module.bandwidth = args.dram_bpc * system.device.compute_module.clock_freq

    result = run_workload(model, run, system, compile_mode="heuristic-XSAI")
    print_workload_report(result)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
