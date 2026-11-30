import os
import struct
import sys
import tempfile

LLMCOMPASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if LLMCOMPASS_ROOT not in sys.path:
    sys.path.insert(0, LLMCOMPASS_ROOT)

from design_space_exploration.dse import read_architecture_template, template_to_system
from software_model.elementwise import EmbeddingLookup, KVCacheUpdate, ResidualAdd, SwiGLU
from software_model.rmsnorm import RMSNorm
from software_model.rope import RoPE
from software_model.utils import Tensor, data_type_dict
from workloads.model_spec import ModelSpec, RunSpec, load_model_spec
from workloads.qwen3 import build_graph
from workloads.runner import print_workload_report, run_workload


def _write_synthetic_gguf_qwen3(path: str):
    """Write a minimal GGUF v3 header (no weights) to verify GGUF metadata parsing."""
    kvs = [
        ("general.architecture", 8, "qwen3"),
        ("general.name", 8, "Qwen3-0.6B-synthetic"),
        ("qwen3.block_count", 4, 28),
        ("qwen3.embedding_length", 4, 1024),
        ("qwen3.feed_forward_length", 4, 3072),
        ("qwen3.attention.head_count", 4, 16),
        ("qwen3.attention.head_count_kv", 4, 8),
        ("qwen3.attention.key_length", 4, 128),
        ("qwen3.vocab_size", 4, 151936),
        ("qwen3.tie_word_embeddings", 7, True),
        ("qwen3.attention.layer_norm_rms_epsilon", 6, 1e-6),
        ("qwen3.rope.freq_base", 6, 1000000.0),
    ]
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, vtype, val in kvs:
            kb = k.encode("utf-8")
            f.write(struct.pack("<Q", len(kb)) + kb)
            f.write(struct.pack("<I", vtype))
            if vtype == 8:
                vb = val.encode("utf-8")
                f.write(struct.pack("<Q", len(vb)) + vb)
            elif vtype == 4:
                f.write(struct.pack("<I", val))
            elif vtype == 6:
                f.write(struct.pack("<f", val))
            elif vtype == 7:
                f.write(struct.pack("<?", val))


def test_model_specs_and_gguf():
    p06 = os.path.join(LLMCOMPASS_ROOT, "configs", "models", "qwen3_0.6b.json")
    p8 = os.path.join(LLMCOMPASS_ROOT, "configs", "models", "qwen3_8b.json")

    m06 = load_model_spec(p06)
    assert m06.architecture == "qwen3"
    assert m06.num_hidden_layers == 28
    assert m06.hidden_size == 1024
    assert m06.q_proj_dim == 2048  # 16 * 128 != 1024
    assert m06.kv_proj_dim == 1024  # 8 * 128
    assert m06.intermediate_size == 3072
    assert m06.tie_word_embeddings is True
    assert m06.kv_bytes_per_token("bf16") == 28 * 2 * 8 * 128 * 2  # 114,688 B = 112 KiB

    m8 = load_model_spec(p8)
    assert m8.num_hidden_layers == 36
    assert m8.q_proj_dim == 4096
    assert m8.kv_proj_dim == 1024
    assert m8.intermediate_size == 12288
    assert m8.tie_word_embeddings is False

    # Synthetic GGUF v3 header round-trip
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
        gguf_path = tmp.name
    try:
        _write_synthetic_gguf_qwen3(gguf_path)
        m_gguf = load_model_spec(gguf_path)
        assert m_gguf.num_hidden_layers == 28
        assert m_gguf.q_proj_dim == 2048
        assert m_gguf.kv_proj_dim == 1024
        assert m_gguf.vocab_size == 151936
        assert m_gguf.tie_word_embeddings is True
    finally:
        os.remove(gguf_path)

    # Reject unknown architecture and invalid Hq/Hkv
    try:
        ModelSpec("bad", "qwen3moe", 28, 1024, 3072, 16, 8, 128, 151936)
        raise AssertionError("Expected ValueError for unsupported architecture")
    except ValueError:
        pass
    try:
        ModelSpec("bad_gqa", "qwen3", 28, 1024, 3072, 16, 6, 128, 151936)
        raise AssertionError("Expected ValueError for Hq % Hkv != 0")
    except ValueError:
        pass

    print("[PASS] ModelSpec (HF JSON + GGUF header + validation)")


def test_graph_microbatch_and_ops(system):
    dev = system.device
    bf16 = data_type_dict["bf16"]

    # Single-op sanity & unified residency check
    for op, args in [
        (RMSNorm(bf16), (Tensor([128, 1024], bf16),)),
        (RoPE(bf16, 128), (Tensor([128, 16, 128], bf16),)),
        (SwiGLU(bf16), (Tensor([128, 3072], bf16), Tensor([128, 3072], bf16))),
        (ResidualAdd(bf16), (Tensor([128, 1024], bf16), Tensor([128, 1024], bf16))),
        (EmbeddingLookup(bf16, 151936, 1024), (128,)),
        (KVCacheUpdate(bf16), (Tensor([128, 8, 128], bf16), Tensor([128, 8, 128], bf16))),
    ]:
        op(*args)
        _ = op.compile_and_simulate(dev, "heuristic-XSAI", residency="cold_dram")
        assert op.breakdown["dram_to_l3_cycles"] > 0
        _ = op.compile_and_simulate(dev, "heuristic-XSAI", residency="l3_warm")
        assert op.breakdown["dram_to_l3_cycles"] == 0

    # Microbatch splitting: prompt=129, ubatch=128 -> 2 batches (128 + 1), single LM head with R=1
    m06 = load_model_spec(os.path.join(LLMCOMPASS_ROOT, "configs", "models", "qwen3_0.6b.json"))
    nodes = build_graph(
        m06, RunSpec(mode="prefill", prompt_len=129, past_len=0, n_ubatch=128, output_logits_rows=1)
    )
    emb_nodes = [n for n in nodes if n.name == "embedding"]
    assert [n.op.num_tokens for n in emb_nodes] == [128, 1]
    lm_nodes = [n for n in nodes if n.name == "lm_head"]
    assert len(lm_nodes) == 1 and lm_nodes[0].op.M == 1 and lm_nodes[0].op.N == 151936
    q_nodes = [n for n in nodes if n.name == "q_proj"]
    assert len(q_nodes) == 2 and q_nodes[0].op.N == 2048 and q_nodes[1].op.M == 1

    print("[PASS] Core ops + Qwen3 microbatch graph (129 = 128 + 1, R=1 LM head)")


def main():
    hw_path = os.path.join(LLMCOMPASS_ROOT, "configs", "XSAI_single_core_bf16.json")
    system = template_to_system(read_architecture_template(hw_path))

    test_model_specs_and_gguf()
    test_graph_microbatch_and_ops(system)

    for model_file in ("qwen3_0.6b.json", "qwen3_8b.json"):
        model = load_model_spec(os.path.join(LLMCOMPASS_ROOT, "configs", "models", model_file))
        # Prefill matrix: 32, 128, 129 (ubatch=128)
        for plen in (32, 128, 129):
            res = run_workload(
                model,
                RunSpec(mode="prefill", prompt_len=plen, past_len=0, n_ubatch=128),
                system,
            )
            if plen == 128:
                print_workload_report(res)
            else:
                s = res["summary"]
                print(
                    f"[{model.name} Prefill pp={plen}, ubatch=128] "
                    f"{s['total_cycles']:,} cyc | {s['total_latency_ms']:.2f} ms | {s['tokens_per_second']:.2f} tok/s"
                )
        # Decode matrix: past=0, 128, 512
        for past in (0, 128, 512):
            res = run_workload(
                model,
                RunSpec(mode="decode", prompt_len=1, past_len=past),
                system,
            )
            if past == 128:
                print_workload_report(res)
            else:
                s = res["summary"]
                print(
                    f"[{model.name} Decode past={past}] "
                    f"{s['total_cycles']:,} cyc | {s['total_latency_ms']:.2f} ms | {s['tokens_per_second']:.2f} tok/s"
                )


if __name__ == "__main__":
    main()
