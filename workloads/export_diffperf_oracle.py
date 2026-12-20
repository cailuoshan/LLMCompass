"""Export full DiffPerf OracleSnapshot JSON directly from LLMCompass.

This keeps LLMCompass as an independent Oracle Provider communicating with
DiffPerf_Workflow strictly through the standard `oracle_snapshot.json` contract.
"""

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

LLMCOMPASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LLMCOMPASS_ROOT not in sys.path:
    sys.path.insert(0, LLMCOMPASS_ROOT)

from design_space_exploration.dse import read_architecture_template, template_to_system
from workloads.model_spec import RunSpec, load_model_spec
from workloads.qwen3 import build_graph
from workloads.runner import run_workload


# Kernel family classification matching llama.cpp shared implementations
QWEN3_NODE_FAMILY: Dict[str, str] = {
    "attn_norm_rms": "rmsnorm_family",
    "q_norm_rms": "rmsnorm_family",
    "k_norm_rms": "rmsnorm_family",
    "ffn_norm_rms": "rmsnorm_family",
    "attn_norm_scale": "norm_scale_family",
    "q_norm_scale": "norm_scale_family",
    "k_norm_scale": "norm_scale_family",
    "ffn_norm_scale": "norm_scale_family",
    "q_proj": "q8_linear_family",
    "k_proj": "q8_linear_family",
    "v_proj": "q8_linear_family",
    "o_proj": "q8_linear_family",
    "ffn_gate": "q8_linear_family",
    "ffn_up": "q8_linear_family",
    "ffn_down": "q8_linear_family",
    "q_rope": "rope_family",
    "k_rope": "rope_family",
    "k_cache_write": "kv_cache_write_family",
    "v_cache_write": "kv_cache_write_family",
    "kq": "attn_bf16_family",
    "kqv": "attn_bf16_family",
    "attn_softmax": "softmax_family",
    "attention_reorder": "memory_reorder_family",
    "attn_residual": "residual_add_family",
    "ffn_residual": "residual_add_family",
    "ffn_swiglu": "swiglu_family",
    "embedding": "embedding_family",
}


def _git_head_short(repo_dir: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _extract_mapping(op: Any) -> Dict[str, Any]:
    m = getattr(op, "best_mapping", None)
    if m is None:
        return {}
    keys = [
        "l2_tile_M",
        "l2_tile_N",
        "l2_tile_K",
        "is_l2_double_buffering",
        "l1_tile_M",
        "l1_tile_N",
        "l1_tile_K",
        "l2_loop_order",
        "l1_loop_order",
        "dataflow",
    ]
    return {k: getattr(m, k) for k in keys if hasattr(m, k)}


def export_oracle_snapshot(
    model_path: str,
    hardware_path: str,
    run_id: str,
    out_path: str,
    mode: str = "prefill",
    prompt_len: int = 128,
    past_len: int = 0,
    kv_len: int = 256,
    weight_dtype: str = "q8_0",
    act_dtype: str = "fp32",
    kv_dtype: str = "fp16",
    attn_compute_dtype: str = "bf16",
    layers: int = 3,
    block_only: bool = True,
    split_norm_scale: bool = True,
    residency: str = "cold_dram",
    dram_bpc: float = None,
) -> Dict[str, Any]:
    system = template_to_system(read_architecture_template(hardware_path))
    cm = system.device.compute_module
    if dram_bpc is not None:
        system.device.io_module.bandwidth = dram_bpc * cm.clock_freq
    eff_dram_bpc = system.device.io_module.bandwidth / cm.clock_freq
    eff_l3_bpc = (
        cm.l3_bandwidth_per_cycle
        if cm.l3_bandwidth_per_cycle is not None
        else eff_dram_bpc
    )

    model = load_model_spec(model_path, dtype=weight_dtype)

    def make_run(schedule_mode: str) -> RunSpec:
        return RunSpec(
            mode=mode,
            prompt_len=prompt_len,
            past_len=past_len,
            n_ubatch=512,
            kv_dtype=kv_dtype,
            act_dtype=act_dtype,
            attn_compute_dtype=attn_compute_dtype,
            kv_len=kv_len,
            split_norm_scale=split_norm_scale,
            num_layers_override=layers,
            block_only=block_only,
            residency=residency,
            schedule_mode=schedule_mode,
        )

    run_serial = make_run("serial")
    run_async = make_run("async_dag")

    # Run official runner for serial & async summary
    res_serial = run_workload(model, run_serial, system, compile_mode="heuristic-XSAI")
    res_async = run_workload(model, run_async, system, compile_mode="heuristic-XSAI")
    ops_s = {o["name"]: o for o in res_serial["operators"]}
    ops_a = {o["name"]: o for o in res_async["operators"]}

    # Also build graph directly to extract full per-node breakdown & best_mapping
    graph_nodes = build_graph(model, run_serial)
    oracle_nodes: List[Dict[str, Any]] = []

    for node in graph_nodes:
        node.op.compile_and_simulate(
            system.device,
            "heuristic-XSAI",
            residency=node.residency,
            writeback_to_dram=node.writeback_to_dram,
        )
        bd = dict(getattr(node.op, "breakdown", {}) or {})
        rep = node.repeat
        os_info = ops_s[node.name]
        oa_info = ops_a[node.name]

        oracle_nodes.append(
            {
                "name": node.name,
                "exec_stream": oa_info["exec_stream"],
                "deps": list(node.deps),
                "family": QWEN3_NODE_FAMILY.get(node.name, "other"),
                "serial_cycles": int(os_info["node_ideal_cycles_serial"]),
                "pipelined_cycles": int(oa_info["node_ideal_cycles_pipelined"]),
                "matrix_ideal_cycles": (
                    int(os_info["matrix_ideal_cycles"])
                    if oa_info["exec_stream"] == "matrix"
                    else None
                ),
                "pre_convert_cycles": int(os_info.get("pre_convert_cycles", 0)),
                "post_convert_cycles": int(os_info.get("post_convert_cycles", 0)),
                "l2_moved_bytes": int(bd.get("l2_moved_bytes", 0)) * rep,
                "l3_moved_bytes": int(bd.get("l3_moved_bytes", 0)) * rep,
                "dram_moved_bytes": int(os_info.get("dram_moved_bytes", 0)),
                "repeat": rep,
                "source_category": node.name,
                "mapping": _extract_mapping(node.op),
                "extra": {
                    "op_type": bd.get("op_type"),
                    "shape": list(bd["shape"]) if "shape" in bd else None,
                    "exec_unit": bd.get("exec_unit"),
                    "compute_dtype": bd.get("compute_dtype"),
                    "store_dtype": bd.get("store_dtype"),
                    "matrix_compute_cycles": int(bd.get("matrix_compute_cycles", 0)) * rep,
                    "vector_compute_cycles": int(bd.get("vector_compute_cycles", 0)) * rep,
                    "l1d_io_cycles": int(bd.get("l1d_io_cycles", 0)) * rep,
                    "l2_to_mreg_cycles": int(bd.get("l2_to_mreg_cycles", 0)) * rep,
                    "l3_to_l2_cycles": int(bd.get("l3_to_l2_cycles", 0)) * rep,
                    "dram_to_l3_cycles": int(bd.get("dram_to_l3_cycles", 0)) * rep,
                    "async_overlapped_cycles": int(oa_info.get("async_overlapped_cycles", 0)),
                    "async_bw_stall_cycles": int(oa_info.get("async_bw_stall_cycles", 0)),
                },
            }
        )

    payload = {
        "schema_version": "1.0",
        "provider": "LLMCompass",
        "run_id": run_id,
        "metadata": {
            "source_type": "llmcompass_direct_export",
            "git_commit": _git_head_short(LLMCOMPASS_ROOT),
            "model_path": os.path.abspath(model_path),
            "hardware_path": os.path.abspath(hardware_path),
            "mode": mode,
            "prompt_len": prompt_len,
            "past_len": past_len,
            "kv_len": kv_len,
            "weight_dtype": weight_dtype,
            "act_dtype": act_dtype,
            "kv_dtype": kv_dtype,
            "attn_compute_dtype": attn_compute_dtype,
            "layers": layers,
            "block_only": block_only,
            "split_norm_scale": split_norm_scale,
            "residency": residency,
        },
        "nodes": oracle_nodes,
        "e2e_serial_cycles": int(res_serial["summary"]["node_ideal_serial_cycles"]),
        "e2e_async_cycles": int(res_async["summary"]["async_dag_cycles"]),
        "hardware_bw": {
            "l2_bpc": float(cm.l2_bandwidth_per_cycle),
            "l3_bpc": float(eff_l3_bpc),
            "dram_bpc": float(eff_dram_bpc),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export full DiffPerf oracle_snapshot.json directly from LLMCompass."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="prefill")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--past-len", type=int, default=0)
    parser.add_argument("--kv-len", type=int, default=256)
    parser.add_argument("--weight-dtype", default="q8_0")
    parser.add_argument("--act-dtype", default="fp32")
    parser.add_argument("--kv-dtype", default="fp16")
    parser.add_argument("--attn-compute-dtype", default="bf16")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--block-only", action="store_true", default=True)
    parser.add_argument("--split-norm-scale", action="store_true", default=True)
    parser.add_argument("--residency", default="cold_dram")
    parser.add_argument("--dram-bpc", type=float, default=None)
    args = parser.parse_args()

    payload = export_oracle_snapshot(
        model_path=args.model,
        hardware_path=args.hardware,
        run_id=args.run_id,
        out_path=args.out,
        mode=args.mode,
        prompt_len=args.prompt_len,
        past_len=args.past_len,
        kv_len=args.kv_len,
        weight_dtype=args.weight_dtype,
        act_dtype=args.act_dtype,
        kv_dtype=args.kv_dtype,
        attn_compute_dtype=args.attn_compute_dtype,
        layers=args.layers,
        block_only=args.block_only,
        split_norm_scale=args.split_norm_scale,
        residency=args.residency,
        dram_bpc=args.dram_bpc,
    )
    print(
        f"[OK] Exported LLMCompass oracle_snapshot.json -> {args.out} "
        f"({len(payload['nodes'])} nodes, serial={payload['e2e_serial_cycles']/1e6:.3f} M, "
        f"async={payload['e2e_async_cycles']/1e6:.3f} M)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
