import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Any, Dict, Tuple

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
    return (op_cls, shape, in_dt, out_dt, node.residency, node.writeback_to_dram)


def run_workload(
    model: ModelSpec,
    run: RunSpec,
    system: System,
    compile_mode: str = "heuristic-XSAI",
) -> Dict[str, Any]:
    """Execute a decoupled workload graph on a target LLMCompass System."""
    device = system.device
    nodes = build_graph(model, run)

    sim_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    stage_totals: Dict[str, Dict[str, Any]] = {}
    op_totals: Dict[str, Dict[str, Any]] = {}

    total_cycles = 0
    total_latency_s = 0.0
    total_dram_bytes = 0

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
        rep = node.repeat
        node_cycles = int(bd["total_cycles"]) * rep
        node_lat = bd["latency_s"] * rep
        node_dram_b = int(bd.get("dram_moved_bytes", 0)) * rep

        total_cycles += node_cycles
        total_latency_s += node_lat
        total_dram_bytes += node_dram_b

        st = stage_totals.setdefault(
            node.stage, {"cycles": 0, "latency_s": 0.0, "dram_moved_bytes": 0}
        )
        st["cycles"] += node_cycles
        st["latency_s"] += node_lat
        st["dram_moved_bytes"] += node_dram_b

        ot = op_totals.setdefault(
            node.name,
            {
                "name": node.name,
                "stage": node.stage,
                "op_type": bd["op_type"],
                "count": 0,
                "cycles": 0,
                "latency_s": 0.0,
                "dram_moved_bytes": 0,
            },
        )
        ot["count"] += rep
        ot["cycles"] += node_cycles
        ot["latency_s"] += node_lat
        ot["dram_moved_bytes"] += node_dram_b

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
            "total_cycles": total_cycles,
            "total_latency_ms": total_latency_s * 1e3,
            "tokens_per_second": (num_tokens / total_latency_s) if total_latency_s > 0 else 0.0,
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
    parser.add_argument("--no-cast", action="store_true", help="Disable standalone FP32->BF16 cast (fused store)")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    model = load_model_spec(args.model)
    run = RunSpec(
        mode=args.mode,
        prompt_len=args.prompt_len,
        past_len=args.past_len,
        n_ubatch=args.ubatch,
        output_logits_rows=args.logits_rows,
        residency=args.residency,
        enable_bf16_cast=(False if args.no_cast else True),
    )
    hw_specs = read_architecture_template(args.hardware)
    system = template_to_system(hw_specs)

    result = run_workload(model, run, system, compile_mode="heuristic-XSAI")
    print_workload_report(result)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
