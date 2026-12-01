import argparse
import csv
import os
import sys

LLMCOMPASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if LLMCOMPASS_ROOT not in sys.path:
    sys.path.insert(0, LLMCOMPASS_ROOT)

from design_space_exploration.dse import read_architecture_template, template_to_system
from software_model.matmul import Matmul
from software_model.utils import Tensor, data_type_dict
from workloads.model_spec import RunSpec, load_model_spec
from workloads.qwen3 import build_graph
from workloads.runner import run_workload


# Strictly single-run pre-optimization baseline 3-layer diagnostic data (GGML node cycles, in M cycles)
# Source: "Qwen3 0.6B prefill 128 FPGA minimalmatrix 性能分析报告.pdf" (§2.5 - §2.9)
# Run metadata: graphs=2, nodes=79 (1 embd + 3x26 block nodes), total=309,937,400 cycles
# Block 3-layer sum = 309.937 - 0.786 (embd) = 309.151 M cycles (L0=104.415, L1=102.201, L2=102.535)
BASELINE_RUN_META = {
    "run_id": "pre-opt-baseline-3L-diag",
    "timing_boundary": "GGML node",
    "total_graph_cycles_m": 309.937,
    "embd_cycles_m": 0.786,
    "block_3l_cycles_m": 309.151,
    # Separate AME internal profile from the same baseline run (NOT mixed into GGML node sum):
    "q8_ame_internal_op_m": 50.680,
    "q8_ame_tile_call_m": 14.124,
}

# Every entry below belongs to the SAME pre-optimization 3-layer diagnostic run (GGML node boundary).
# Categories where the PDF only reports a combined sum (4x RMS_NORM, 2x ADD) are kept at category level.
BASELINE_3L_BLOCK_ROWS = [
    ("q_proj", ["q_proj"], 7.488),
    ("v_proj", ["v_proj"], 3.270),
    ("k_proj", ["k_proj"], 3.095),
    ("o_proj", ["o_proj"], 8.067),
    ("ffn_gate", ["ffn_gate"], 9.606),
    ("ffn_up", ["ffn_up"], 8.216),
    ("ffn_down", ["ffn_down"], 11.417),
    ("kq", ["kq"], 54.047),
    ("kqv", ["kqv"], 52.960),
    ("attn_softmax", ["attn_softmax"], 39.749),
    ("ffn_swiglu", ["ffn_swiglu"], 21.943),
    ("attn_norm_scale", ["attn_norm_scale"], 3.577),
    ("q_norm_scale", ["q_norm_scale"], 9.972),
    ("k_norm_scale", ["k_norm_scale"], 3.686),
    ("ffn_norm_scale", ["ffn_norm_scale"], 3.573),
    ("RMS_NORM (4x sum)", ["attn_norm_rms", "q_norm_rms", "k_norm_rms", "ffn_norm_rms"], 20.137),
    ("q_rope", ["q_rope"], 7.812),
    ("k_rope", ["k_rope"], 4.432),
    ("ADD (2x residual sum)", ["attn_residual", "ffn_residual"], 9.929),
    ("k_cache_write", ["k_cache_write"], 1.214),
    ("v_cache_write", ["v_cache_write"], 21.962),
    ("attention_reorder", ["attention_reorder"], 3.001),
]


def test_minimal_hardware_and_dtypes():
    hw_path = os.path.join(LLMCOMPASS_ROOT, "configs", "XSAI_minimal_1core.json")
    system = template_to_system(read_architecture_template(hw_path))
    cm = system.device.compute_module
    sa = cm.core.systolic_array
    mreg = cm.core.matrix_reg

    assert sa.array_height == 4 and sa.array_width == 4
    assert mreg.tensor_mn == 64 and mreg.total_bytes(4) == 80 * 1024
    assert cm.core.vector_unit.l1d_size == 32 * 1024
    assert cm.l2_size == 2 * 1024 * 1024
    assert cm.l3_size == 4 * 1024 * 1024

    # Check multi-precision resolution on the same core
    assert sa.resolve_precision("int8") == ("int8", "int32", 1, 4, 32)
    assert sa.resolve_precision("q8_0") == ("int8", "int32", 1, 4, 32)
    assert sa.resolve_precision("bf16") == ("bf16", "fp32", 2, 4, 16)

    # Check Q8_0 block byte accounting (34 B / 32 elem)
    q8 = data_type_dict["q8_0"]
    assert q8.num_bytes(32) == 34
    assert q8.num_bytes(1024 * 2048) == (1024 * 2048 // 32) * 34

    # Check INT8 CUTE vs BF16 CUTE issue groups on 64x64x64 tile
    mm_i8 = Matmul(data_type_dict["int8"], data_type_dict["fp32"])
    _ = mm_i8(Tensor([64, 64], data_type_dict["int8"]), Tensor([64, 64], data_type_dict["int8"]))
    mm_i8.compile_and_simulate(system.device, "heuristic-XSAI", residency="l2_warm")
    assert mm_i8.breakdown["physical_issue_groups"] == 512
    assert mm_i8.breakdown["exec_unit"] == "CUTE_INT8"

    mm_bf16 = Matmul(data_type_dict["bf16"], data_type_dict["fp32"])
    _ = mm_bf16(Tensor([64, 64], data_type_dict["bf16"]), Tensor([64, 64], data_type_dict["bf16"]))
    mm_bf16.compile_and_simulate(system.device, "heuristic-XSAI", residency="l2_warm")
    assert mm_bf16.breakdown["physical_issue_groups"] == 1024
    assert mm_bf16.breakdown["exec_unit"] == "CUTE_BF16"

    # Check RVV fallback when N < 64 (e.g. decode T=1)
    mm_dec = Matmul(
        data_type_dict["int8"],
        data_type_dict["fp32"],
        input1_data_type=data_type_dict["q8_0"],
        input2_data_type=data_type_dict["fp32"],
        allow_rvv_fallback=True,
    )
    _ = mm_dec(Tensor([2048, 1024], data_type_dict["q8_0"]), Tensor([1024, 1], data_type_dict["fp32"]))
    mm_dec.compile_and_simulate(system.device, "heuristic-XSAI", residency="cold_dram")
    assert mm_dec.breakdown["exec_unit"] == "RVV_INT8"

    # Structural guard: baseline reference rows must partition the exact 3-layer 78-node sum
    ref_sum = sum(actual for _, _, actual in BASELINE_3L_BLOCK_ROWS)
    assert abs(ref_sum - BASELINE_RUN_META["block_3l_cycles_m"]) < 0.005, (
        f"Baseline rows sum {ref_sum:.3f} M != expected {BASELINE_RUN_META['block_3l_cycles_m']:.3f} M"
    )
    print("[PASS] MinimalMatrixConfig multi-precision, Q8_0 bytes, RVV fallback, and baseline sum verified.")


def run_fpga_comparison(fpga_dram_bpc: float = None, csv_path: str = None):
    hw_path = os.path.join(LLMCOMPASS_ROOT, "configs", "XSAI_minimal_1core.json")
    model_path = os.path.join(LLMCOMPASS_ROOT, "configs", "models", "qwen3_0.6b.json")
    system = template_to_system(read_architecture_template(hw_path))
    if fpga_dram_bpc is not None:
        system.device.io_module.bandwidth = fpga_dram_bpc * system.device.compute_module.clock_freq
    dram_bpc = system.device.io_module.bandwidth / system.device.compute_module.clock_freq

    model = load_model_spec(model_path, dtype="q8_0")

    def make_run(schedule_mode: str) -> RunSpec:
        return RunSpec(
            mode="prefill",
            prompt_len=128,
            past_len=0,
            n_ubatch=512,
            kv_dtype="fp16",
            act_dtype="fp32",
            attn_compute_dtype="bf16",
            kv_len=256,
            split_norm_scale=True,
            num_layers_override=3,
            block_only=True,
            residency="cold_dram",
            schedule_mode=schedule_mode,
        )

    run_serial = make_run("serial")
    run_async = make_run("async_dag")

    nodes = build_graph(model, run_serial)
    assert len(nodes) == 26, f"Expected exact 26 Transformer Block nodes, got {len(nodes)}"

    # Ensure BASELINE_3L_BLOCK_ROWS covers all 26 block nodes exactly once
    covered_nodes = [n for _, names, _ in BASELINE_3L_BLOCK_ROWS for n in names]
    assert len(covered_nodes) == 26 and set(covered_nodes) == {nd.name for nd in nodes}

    res_serial = run_workload(model, run_serial, system, compile_mode="heuristic-XSAI")
    res_async = run_workload(model, run_async, system, compile_mode="heuristic-XSAI")

    ops_s = {o["name"]: o for o in res_serial["operators"]}
    ops_a = {o["name"]: o for o in res_async["operators"]}

    # Sanity check: async_dag makespan must be <= serial complete-node sum
    serial_e2e_cyc = res_serial["summary"]["node_ideal_serial_cycles"]
    async_e2e_cyc = res_async["summary"]["async_dag_cycles"]
    bw_stall_cyc = res_async["summary"]["async_bw_contention_cycles"]
    assert async_e2e_cyc <= serial_e2e_cyc, (
        f"async_dag ({async_e2e_cyc}) should not exceed serial ({serial_e2e_cyc})"
    )

    def cyc_m(ops, names, field):
        return sum(ops[n][field] for n in names) / 1e6

    print("\n" + "=" * 116)
    print("Qwen3-0.6B (Q8_0, Prefill 128, -fa 0, kv_len=256) | Pre-Opt Baseline 3-Layer Diagnostic (78 Nodes)")
    print(f"Run={BASELINE_RUN_META['run_id']} | Boundary={BASELINE_RUN_META['timing_boundary']} | Metric=cycles (M)")
    print(f"Hardware=XSAI MinimalMatrixConfig | Residency=ColdDRAM ({dram_bpc:.1f} B/cyc) | Schedule: serial vs async_dag")
    print("=" * 116)
    print(
        f"{'Node / Category':<22} {'Stream':<7} {'Baseline':>9} "
        f"{'Serial(M)':>10} {'Act/Ser':>8} "
        f"{'AsyncOp(M)':>11} {'Overlap(M)':>11} {'Act/AsyOp':>10}"
    )
    print("-" * 100)

    for label, names, actual in BASELINE_3L_BLOCK_ROWS:
        stream = ops_a[names[0]]["exec_stream"]
        ser_m = cyc_m(ops_s, names, "node_ideal_cycles_serial")
        asy_op_m = cyc_m(ops_a, names, "node_ideal_cycles_pipelined")
        ov_m = cyc_m(ops_a, names, "async_overlapped_cycles")
        print(
            f"{label:<22} {stream:<7} {actual:>9.3f} "
            f"{ser_m:>10.3f} {actual/ser_m:>7.2f}x "
            f"{asy_op_m:>11.3f} {ov_m:>11.3f} {actual/asy_op_m:>9.2f}x"
        )

    tot_actual = sum(actual for _, _, actual in BASELINE_3L_BLOCK_ROWS)
    ser_e2e_m = serial_e2e_cyc / 1e6
    asy_e2e_m = async_e2e_cyc / 1e6
    bw_stall_m = bw_stall_cyc / 1e6
    all_names = [n for _, names, _ in BASELINE_3L_BLOCK_ROWS for n in names]
    asy_op_sum_m = cyc_m(ops_a, all_names, "node_ideal_cycles_pipelined")
    intra_saved_m = ser_e2e_m - asy_op_sum_m
    cross_saved_m = asy_op_sum_m - asy_e2e_m

    print("-" * 100)
    print(
        f"{'Op-Sum (78 nodes)':<22} {'all':<7} {tot_actual:>9.3f} "
        f"{ser_e2e_m:>10.3f} {tot_actual/ser_e2e_m:>7.2f}x "
        f"{asy_op_sum_m:>11.3f} {'--':>11} {tot_actual/asy_op_sum_m:>9.2f}x"
    )
    print(
        f"{'End-to-End Makespan':<22} {'2-strm':<7} {tot_actual:>9.3f} "
        f"{ser_e2e_m:>10.3f} {tot_actual/ser_e2e_m:>7.2f}x "
        f"{asy_e2e_m:>11.3f} {cross_saved_m:>11.3f} {tot_actual/asy_e2e_m:>9.2f}x"
    )

    print("\n--- ColdDRAM Schedule Comparison Summary (3 Layers, M cycles) ---")
    print(
        f"  FPGA Pre-Opt Baseline (78 nodes) : {tot_actual:.3f} M"
    )
    print(
        f"  LLMCompass serial    (ColdDRAM)  : {ser_e2e_m:.3f} M | "
        f"Actual/Serial = {tot_actual/ser_e2e_m:.2f}x"
    )
    print(
        f"  LLMCompass async_dag (ColdDRAM)  : {asy_e2e_m:.3f} M | "
        f"Actual/AsyncDAG = {tot_actual/asy_e2e_m:.2f}x | "
        f"Serial/AsyncDAG = {ser_e2e_m/asy_e2e_m:.2f}x"
    )
    print(
        f"    ├─ Intra-op pipelining saved   : {intra_saved_m:.3f} M (VPU quant/dequant/cvt || CUTE)"
    )
    print(
        f"    ├─ Cross-op async net saved    : {cross_saved_m:.3f} M (matrix || vector DAG overlap)"
    )
    print(
        f"    └─ Shared L3/DRAM BW stall     : {bw_stall_m:.3f} M (bus contention during overlap)"
    )

    # Separate Q8 AME macro check
    q8_names = ["q_proj", "k_proj", "v_proj", "o_proj", "ffn_gate", "ffn_up", "ffn_down"]
    q8_mat_m = cyc_m(ops_s, q8_names, "matrix_ideal_cycles")
    print(
        f"  Q8 ame_tile_call (AME macro)     : Actual={BASELINE_RUN_META['q8_ame_tile_call_m']:.3f} M | "
        f"MatrixIdeal={q8_mat_m:.3f} M ({BASELINE_RUN_META['q8_ame_tile_call_m']/q8_mat_m:.2f}x)"
    )

    if csv_path:
        def cyc_int(ops, names, field):
            return int(sum(ops[n][field] for n in names))

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "node_or_category",
                "exec_stream",
                "timing_boundary",
                "baseline_actual_m_cycles",
                "serial_cold_cycles",
                "serial_cold_m_cycles",
                "actual_over_serial",
                "async_op_cold_cycles",
                "async_op_cold_m_cycles",
                "async_overlapped_cycles",
                "async_bw_stall_cycles",
                "actual_over_async_op",
            ])
            for label, names, actual in BASELINE_3L_BLOCK_ROWS:
                stream = ops_a[names[0]]["exec_stream"]
                s_c = cyc_int(ops_s, names, "node_ideal_cycles_serial")
                a_c = cyc_int(ops_a, names, "node_ideal_cycles_pipelined")
                ov_c = cyc_int(ops_a, names, "async_overlapped_cycles")
                st_c = cyc_int(ops_a, names, "async_bw_stall_cycles")
                writer.writerow([
                    label,
                    stream,
                    "GGML node",
                    f"{actual:.3f}",
                    s_c,
                    f"{s_c/1e6:.6f}",
                    f"{actual/(s_c/1e6):.2f}",
                    a_c,
                    f"{a_c/1e6:.6f}",
                    ov_c,
                    st_c,
                    f"{actual/(a_c/1e6):.2f}",
                ])
            writer.writerow([
                "End-to-End Makespan (78)",
                "2-stream",
                "GGML node",
                f"{tot_actual:.3f}",
                serial_e2e_cyc,
                f"{ser_e2e_m:.6f}",
                f"{tot_actual/ser_e2e_m:.2f}",
                async_e2e_cyc,
                f"{asy_e2e_m:.6f}",
                int(cross_saved_m * 1e6),
                bw_stall_cyc,
                f"{tot_actual/asy_e2e_m:.2f}",
            ])
        print(f"Saved CSV comparison table to {csv_path}")

    print("[PASS] ColdDRAM serial vs async_dag comparison completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare LLMCompass MinimalMatrixConfig (serial vs async_dag) against pre-opt FPGA 3L baseline.")
    parser.add_argument(
        "--dram-bpc",
        type=float,
        default=None,
        help="Optional FPGA-calibrated DRAM bandwidth in Bytes/core-cycle (default: ASIC 2 GHz 25.6 B/cyc).",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to save the comparison table as CSV.",
    )
    args = parser.parse_args()
    test_minimal_hardware_and_dtypes()
    run_fpga_comparison(fpga_dram_bpc=args.dram_bpc, csv_path=args.csv)
