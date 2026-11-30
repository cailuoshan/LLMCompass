import copy
import os
import sys

# Ensure LLMCompass root is on sys.path when run from any directory
LLMCOMPASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if LLMCOMPASS_ROOT not in sys.path:
    sys.path.insert(0, LLMCOMPASS_ROOT)

from design_space_exploration.dse import read_architecture_template, template_to_system
from software_model.matmul import Matmul
from software_model.softmax import Softmax
from software_model.layernorm import LayerNorm
from software_model.gelu import GeLU
from software_model.quant_dequant import DtypeCast
from software_model.transformer import (
    TransformerBlockInitComputationTP,
    TransformerBlockAutoRegressionTP,
)
from software_model.utils import data_type_dict, Tensor


def print_breakdown_table(title, report, total_latency_s):
    print(f"\n=== {title} (Total: {total_latency_s * 1e3:.4f} ms) ===")
    print(
        f"{'Operator':<26} {'Count':>5} {'Cycles':>12} {'Latency(ms)':>12} {'Share':>7} {'DRAM(B)':>12}"
    )
    print("-" * 80)
    for item in report:
        lat_ms = item["latency_s"] * 1e3
        share = (item["latency_s"] / total_latency_s * 100.0) if total_latency_s > 0 else 0.0
        dram_b = item.get("dram_moved_bytes", 0)
        print(
            f"{item['name']:<26} {item['count']:>5} {int(item['total_cycles']):>12} "
            f"{lat_ms:>12.4f} {share:>6.2f}% {int(dram_b):>12}"
        )


def run_sanity_checks(specs_legacy):
    """Verify the 4 review fixes: CUTE tile constraints, slot scheduling, residency, dtype guards."""
    bf16 = data_type_dict["bf16"]
    fp16 = data_type_dict["fp16"]
    fp32 = data_type_dict["fp32"]

    sys_leg = template_to_system(specs_legacy)
    dev = sys_leg.device

    # 1) CUTE (1, 1, 1) enforces M->8, N->128, K->32B group => 1 * 16 * 1 = 16 issue groups
    mm_tiny = Matmul(bf16, fp32)
    out_tiny = mm_tiny(Tensor([1, 1], bf16), Tensor([1, 1], bf16))
    assert out_tiny.data_type == fp32
    _ = mm_tiny.compile_and_simulate(dev, "heuristic-XSAI", residency="l3_warm")
    assert mm_tiny.breakdown["physical_issue_groups"] == 16, mm_tiny.breakdown

    # 2) Reducing ab_reg_count from 4 to 2 disables AB double-buffering overlap
    specs_no_db = copy.deepcopy(specs_legacy)
    specs_no_db["device"]["compute_chiplet"]["core"]["matrix_reg"]["ab_reg_count"] = 2
    sys_no_db = template_to_system(specs_no_db)
    mm_db = Matmul(bf16, fp32)
    _ = mm_db(Tensor([128, 128], bf16), Tensor([128, 128], bf16))
    _ = mm_db.compile_and_simulate(dev, "heuristic-XSAI", residency="l2_warm")
    mm_nodb = Matmul(bf16, fp32)
    _ = mm_nodb(Tensor([128, 128], bf16), Tensor([128, 128], bf16))
    _ = mm_nodb.compile_and_simulate(sys_no_db.device, "heuristic-XSAI", residency="l2_warm")
    assert mm_nodb.best_cycle_count > mm_db.best_cycle_count

    # 3) Unified residency: GeLU with 524,289 BF16 elems (~2MB) in l3_warm has 0 DRAM traffic
    g_warm = GeLU(bf16)
    _ = g_warm(Tensor([524289], bf16))
    _ = g_warm.compile_and_simulate(dev, "heuristic-XSAI", residency="l3_warm")
    assert g_warm.breakdown["dram_to_l3_cycles"] == 0

    # 4) Reject FP16 on BF16-only CUTE config
    mm_fp16 = Matmul(fp16)
    _ = mm_fp16(Tensor([128, 128], fp16), Tensor([128, 128], fp16))
    try:
        mm_fp16.compile_and_simulate(dev, "heuristic-XSAI")
        raise AssertionError("Expected ValueError for FP16 input on BF16 CUTE config")
    except ValueError:
        pass

    print("[Sanity Checks] All 4 review-fix assertions PASSED!")


def run_single_op_suite(system, label):
    device = system.device
    bf16 = data_type_dict["bf16"]
    fp32 = data_type_dict["fp32"]

    print(f"\n================ Single-Op Suite [{label}] ================")
    for M, N, K in [
        (128, 128, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
        (1, 64, 256),
        (1, 1024, 1024),
    ]:
        op = Matmul(bf16, fp32)
        _ = op(Tensor([M, K], bf16), Tensor([K, N], bf16))
        lat = op.compile_and_simulate(device, "heuristic-XSAI", residency="cold_dram")
        bd = op.breakdown
        print(
            f"Matmul ({M}x{N}x{K}, BF16->FP32): {bd['total_cycles']:>10} cyc ({lat*1e3:.4f} ms) | "
            f"IssueGrp={bd['physical_issue_groups']}, Comp={bd['matrix_compute_cycles']}, "
            f"L2-MReg={bd['l2_to_mreg_cycles']}, L3-L2={bd['l3_to_l2_cycles']}, "
            f"DRAM={bd['dram_to_l3_cycles']} ({bd['dram_moved_bytes']} B)"
        )

    sm = Softmax(bf16)
    _ = sm(Tensor([16, 256, 256], bf16))
    lat = sm.compile_and_simulate(device, "heuristic-XSAI", residency="cold_dram")
    print(
        f"Softmax (16x256x256): {sm.breakdown['total_cycles']} cyc ({lat*1e3:.4f} ms) | "
        f"Comp={sm.breakdown['vector_compute_cycles']} (Cast={sm.breakdown['cast_cycles']}), "
        f"DRAM={sm.breakdown['dram_to_l3_cycles']}"
    )

    ln = LayerNorm(bf16)
    _ = ln(Tensor([1, 256, 1024], bf16))
    lat = ln.compile_and_simulate(device, "heuristic-XSAI", residency="cold_dram")
    print(
        f"LayerNorm (1x256x1024): {ln.breakdown['total_cycles']} cyc ({lat*1e3:.4f} ms) | "
        f"Comp={ln.breakdown['vector_compute_cycles']} (Cast={ln.breakdown['cast_cycles']}), "
        f"DRAM={ln.breakdown['dram_to_l3_cycles']}"
    )

    gl = GeLU(bf16)
    _ = gl(Tensor([1, 256, 4096], bf16))
    lat = gl.compile_and_simulate(device, "heuristic-XSAI", residency="cold_dram")
    print(
        f"GeLU (1x256x4096): {gl.breakdown['total_cycles']} cyc ({lat*1e3:.4f} ms) | "
        f"Comp={gl.breakdown['vector_compute_cycles']} (Cast={gl.breakdown['cast_cycles']}), "
        f"DRAM={gl.breakdown['dram_to_l3_cycles']}"
    )

    cast = DtypeCast(fp32, bf16)
    _ = cast(Tensor([1, 256, 1024], fp32))
    lat = cast.compile_and_simulate(device, "heuristic-XSAI", residency="cold_dram")
    print(
        f"DtypeCast FP32->BF16 (1x256x1024): {cast.breakdown['total_cycles']} cyc ({lat*1e3:.4f} ms) | "
        f"Comp={cast.breakdown['vector_compute_cycles']}, DRAM={cast.breakdown['dram_to_l3_cycles']}"
    )


def run_transformer_suite(system, label, d_model, n_heads, bs, seq_len):
    bf16 = data_type_dict["bf16"]

    prefill = TransformerBlockInitComputationTP(
        d_model=d_model,
        n_heads=n_heads,
        device_count=1,
        data_type=bf16,
    )
    _ = prefill(Tensor([bs, seq_len, d_model], bf16))
    prefill_lat = prefill.compile_and_simulate(system, "heuristic-XSAI")
    print_breakdown_table(
        f"Prefill [{label}] d={d_model}, h={n_heads}, bs={bs}, seq={seq_len}",
        prefill.get_breakdown_report(),
        prefill_lat,
    )

    decode = TransformerBlockAutoRegressionTP(
        d_model=d_model,
        n_heads=n_heads,
        device_count=1,
        data_type=bf16,
    )
    _ = decode(Tensor([bs, 1, d_model], bf16), seq_len)
    decode_lat = decode.compile_and_simulate(system, "heuristic-XSAI")
    print_breakdown_table(
        f"Decode [{label}] d={d_model}, h={n_heads}, bs={bs}, ctx={seq_len}",
        decode.get_breakdown_report(),
        decode_lat,
    )
    return prefill_lat, decode_lat


def main():
    config_path = os.path.join(LLMCOMPASS_ROOT, "configs", "XSAI_single_core_bf16.json")
    specs_legacy = read_architecture_template(config_path)
    run_sanity_checks(specs_legacy)

    system_legacy = template_to_system(specs_legacy)

    specs_multi = copy.deepcopy(specs_legacy)
    specs_multi["device"]["io"]["l2_loader_channel_mode"] = "multi"
    specs_multi["device"]["io"]["l2_per_loader_bandwidth_per_cycle_byte"] = 512
    system_multi = template_to_system(specs_multi)

    run_single_op_suite(system_legacy, "Legacy ALBLCLLCSL 64B/cyc")
    run_single_op_suite(system_multi, "Multi A8B8CL8CS8 512B/cyc")

    p_leg, d_leg = run_transformer_suite(
        system_legacy, "Legacy 64B/cyc", d_model=1024, n_heads=16, bs=1, seq_len=256
    )
    p_mul, d_mul = run_transformer_suite(
        system_multi, "Multi 512B/cyc", d_model=1024, n_heads=16, bs=1, seq_len=256
    )
    print(
        f"\n[Summary d=1024, bs=1, seq=256] "
        f"Prefill Legacy={p_leg*1e3:.4f}ms vs Multi={p_mul*1e3:.4f}ms (speedup={p_leg/p_mul:.2f}x) | "
        f"Decode Legacy={d_leg*1e3:.4f}ms vs Multi={d_mul*1e3:.4f}ms (speedup={d_leg/d_mul:.2f}x)"
    )

    p_gpt_leg, d_gpt_leg = run_transformer_suite(
        system_legacy, "Legacy 64B/cyc", d_model=12288, n_heads=96, bs=1, seq_len=256
    )
    p_gpt_mul, d_gpt_mul = run_transformer_suite(
        system_multi, "Multi 512B/cyc", d_model=12288, n_heads=96, bs=1, seq_len=256
    )
    print(
        f"\n[Summary GPT-3 d=12288, bs=1, seq=256] "
        f"Prefill Legacy={p_gpt_leg*1e3:.4f}ms vs Multi={p_gpt_mul*1e3:.4f}ms (speedup={p_gpt_leg/p_gpt_mul:.2f}x) | "
        f"Decode Legacy={d_gpt_leg*1e3:.4f}ms vs Multi={d_gpt_mul*1e3:.4f}ms (speedup={d_gpt_leg/d_gpt_mul:.2f}x)"
    )


if __name__ == "__main__":
    main()
