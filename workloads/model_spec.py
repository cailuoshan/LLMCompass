from dataclasses import dataclass
import json
import os
import struct
from typing import Any, Dict, Optional

from software_model.utils import data_type_dict

SUPPORTED_ARCHITECTURES = ("qwen3",)


@dataclass
class ModelSpec:
    """Normalized LLM architecture specification, decoupled from graph & hardware."""

    name: str
    architecture: str
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool = False
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    dtype: str = "bf16"
    source: str = "unknown"

    def __post_init__(self):
        self.architecture = self.architecture.lower()
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{self.architecture}'. "
                f"Supported: {SUPPORTED_ARCHITECTURES}"
            )
        for field_name in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{field_name} must be a positive int, got {val}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.dtype not in data_type_dict:
            raise ValueError(
                f"Unsupported dtype '{self.dtype}', expected one of {list(data_type_dict.keys())}"
            )

    @property
    def q_proj_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def weight_bytes(self) -> int:
        """Total model parameter bytes (deduplicating embedding/LM head when tied)."""
        dt = data_type_dict[self.dtype]
        d = self.hidden_size
        f = self.intermediate_size
        q_dim = self.q_proj_dim
        kv_dim = self.kv_proj_dim

        # Per layer: Q, K, V, O + Gate, Up, Down + attn/ffn RMSNorm (+ Q/K RMSNorm)
        per_layer_params = (
            d * q_dim
            + d * kv_dim
            + d * kv_dim
            + q_dim * d
            + d * f * 2
            + f * d
            + d * 2
            + (self.head_dim * 2 if self.qk_norm else 0)
        )
        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d
        final_norm_params = d
        total_params = (
            self.num_hidden_layers * per_layer_params
            + embed_params
            + lm_head_params
            + final_norm_params
        )
        return dt.num_bytes(total_params)

    def kv_bytes_per_token(self, kv_dtype: str = "bf16") -> int:
        """Logical persistent KV cache bytes per token across all layers (uses Hkv)."""
        kv_dt = data_type_dict[kv_dtype]
        return kv_dt.num_bytes(
            self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim
        )


@dataclass
class RunSpec:
    """Inference workload execution parameters, decoupled from model structure."""

    mode: str = "prefill"  # "prefill" or "decode"
    prompt_len: int = 128
    past_len: int = 0
    n_ubatch: int = 512
    output_logits_rows: int = 1
    kv_dtype: str = "bf16"
    residency: str = "cold_dram"
    writeback_to_dram: Optional[bool] = None
    enable_bf16_cast: Optional[bool] = None
    act_dtype: Optional[str] = None
    attn_compute_dtype: Optional[str] = None
    kv_len: Optional[int] = None
    split_norm_scale: bool = False
    num_layers_override: Optional[int] = None
    block_only: bool = False
    schedule_mode: str = "serial"  # "serial" or "async_dag"

    def __post_init__(self):
        if self.mode not in ("prefill", "decode"):
            raise ValueError(f"Unsupported mode '{self.mode}', expected 'prefill' or 'decode'")
        if self.mode == "prefill" and self.prompt_len <= 0:
            raise ValueError(f"prompt_len must be > 0 for prefill, got {self.prompt_len}")
        if self.past_len < 0:
            raise ValueError(f"past_len must be >= 0, got {self.past_len}")
        if self.n_ubatch <= 0:
            raise ValueError(f"n_ubatch must be > 0, got {self.n_ubatch}")
        if self.output_logits_rows <= 0:
            raise ValueError(f"output_logits_rows must be > 0, got {self.output_logits_rows}")
        if self.kv_dtype not in data_type_dict:
            raise ValueError(f"Unsupported kv_dtype '{self.kv_dtype}'")
        if self.act_dtype is not None and self.act_dtype not in data_type_dict:
            raise ValueError(f"Unsupported act_dtype '{self.act_dtype}'")
        if (
            self.attn_compute_dtype is not None
            and self.attn_compute_dtype not in data_type_dict
        ):
            raise ValueError(f"Unsupported attn_compute_dtype '{self.attn_compute_dtype}'")
        if self.kv_len is not None and self.kv_len <= 0:
            raise ValueError(f"kv_len must be > 0, got {self.kv_len}")
        if self.num_layers_override is not None and self.num_layers_override <= 0:
            raise ValueError(
                f"num_layers_override must be > 0, got {self.num_layers_override}"
            )
        if self.schedule_mode not in ("serial", "async_dag"):
            raise ValueError(
                f"Unsupported schedule_mode '{self.schedule_mode}', expected 'serial' or 'async_dag'"
            )


def _normalize_dtype(raw_dtype: Optional[str], fallback: str = "bf16") -> str:
    if not raw_dtype:
        return fallback
    low = raw_dtype.lower()
    if "bfloat16" in low or "bf16" in low:
        return "bf16"
    if "float16" in low or "fp16" in low:
        return "fp16"
    if "float32" in low or "fp32" in low:
        return "fp32"
    return fallback


def load_from_hf_config(path: str, dtype: Optional[str] = None) -> ModelSpec:
    """Load ModelSpec from a HuggingFace config.json file."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    arch = cfg.get("model_type")
    if not arch and cfg.get("architectures"):
        arch_cls = cfg["architectures"][0].lower()
        if "qwen3" in arch_cls and "moe" not in arch_cls:
            arch = "qwen3"
    if not arch:
        raise ValueError(f"Missing 'model_type' / 'architectures' in {path}")

    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    # Explicit head_dim is mandatory for Qwen3-0.6B (hidden=1024, Hq=16, head_dim=128)
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))

    resolved_dtype = dtype if dtype is not None else _normalize_dtype(cfg.get("torch_dtype"), "bf16")
    return ModelSpec(
        name=os.path.splitext(os.path.basename(path))[0],
        architecture=arch,
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        hidden_size=hidden_size,
        intermediate_size=int(cfg["intermediate_size"]),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=int(cfg["vocab_size"]),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        qk_norm=(arch.lower() == "qwen3"),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg.get("rope_theta", 1000000.0)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 32768)),
        dtype=resolved_dtype,
        source=f"hf_config:{path}",
    )


# Minimal zero-dependency GGUF v2/v3 metadata header reader
_GGUF_SCALAR_FORMATS = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_gguf_str(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FORMATS:
        fmt = _GGUF_SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:  # STRING
        return _read_gguf_str(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        # For large tokenizer arrays, skip decoding payloads while recording length
        if elem_type == 8 and count > 1024:
            for _ in range(count):
                (slen,) = struct.unpack("<Q", f.read(8))
                f.seek(slen, os.SEEK_CUR)
            return {"_array_len": count}
        if elem_type in _GGUF_SCALAR_FORMATS and count > 1024:
            f.seek(struct.calcsize(_GGUF_SCALAR_FORMATS[elem_type]) * count, os.SEEK_CUR)
            return {"_array_len": count}
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_metadata(path: str) -> Dict[str, Any]:
    """Read only the GGUF v2/v3 header metadata KV dictionary (does not load weights)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        meta: Dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = _read_gguf_value(f, vtype)
    return meta


def load_from_gguf(path: str, dtype: str = "bf16") -> ModelSpec:
    """Load ModelSpec from a GGUF file header."""
    meta = read_gguf_metadata(path)
    arch = str(meta.get("general.architecture", "")).lower()
    if not arch:
        raise ValueError(f"Missing 'general.architecture' in GGUF metadata: {path}")

    hidden_size = int(meta[f"{arch}.embedding_length"])
    num_heads = int(meta[f"{arch}.attention.head_count"])
    num_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", num_heads))
    head_dim = int(meta.get(f"{arch}.attention.key_length", hidden_size // num_heads))

    vocab_size = meta.get(f"{arch}.vocab_size")
    if vocab_size is None:
        tokens = meta.get("tokenizer.ggml.tokens")
        if isinstance(tokens, dict) and "_array_len" in tokens:
            vocab_size = tokens["_array_len"]
        elif isinstance(tokens, list):
            vocab_size = len(tokens)
        else:
            raise ValueError(f"Cannot infer vocab_size from GGUF metadata: {path}")

    return ModelSpec(
        name=str(meta.get("general.name", os.path.splitext(os.path.basename(path))[0])),
        architecture=arch,
        num_hidden_layers=int(meta[f"{arch}.block_count"]),
        hidden_size=hidden_size,
        intermediate_size=int(meta[f"{arch}.feed_forward_length"]),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=int(vocab_size),
        tie_word_embeddings=bool(meta.get(f"{arch}.tie_word_embeddings", False)),
        qk_norm=(arch == "qwen3"),
        rms_norm_eps=float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
        rope_theta=float(meta.get(f"{arch}.rope.freq_base", 1000000.0)),
        max_position_embeddings=int(meta.get(f"{arch}.context_length", 32768)),
        dtype=dtype,
        source=f"gguf:{path}",
    )


def load_model_spec(path: str, dtype: Optional[str] = None) -> ModelSpec:
    """Unified entry point supporting both HF config.json and GGUF header."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return load_from_hf_config(path, dtype=dtype)
    if ext == ".gguf":
        return load_from_gguf(path, dtype=dtype or "bf16")
    raise ValueError(f"Unsupported model spec file '{path}', expected .json or .gguf")
