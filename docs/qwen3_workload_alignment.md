# LLMCompass Qwen3 / llama.cpp Workload Alignment Notes

本文档简明记录 `LLMCompass` 为支持 **Qwen3 Dense（0.6B / 8B 等）+ llama.cpp 推理路径** 所新增的解耦负载框架、核心算子与使用方式。

---

## 1. 三层解耦架构

为避免模型结构、计算图与硬件仿真相互耦合，新增负载层划分为三个独立层级：

```text
HF config.json / GGUF header
        │
        ▼
[Layer 1] workloads/model_spec.py     -> ModelSpec + RunSpec（纯数据与维度校验）
        │
        ▼
[Layer 2] workloads/qwen3.py          -> List[OpNode]（纯构图 + 架构注册表 GRAPH_BUILDERS）
        │
        ▼
[Layer 3] software_model/*.py         -> 核心算子性能建模（复用 heuristic-XSAI 4 级存储与 VPU/CUTE 模型）
        │
        ▼
[Runner]  workloads/runner.py         -> 节点缓存执行 + 阶段/算子汇总 + CLI / JSON 导出
```

---

## 2. 新增与修改文件清单

| 模块层级 | 文件路径 | 核心内容 |
| :--- | :--- | :--- |
| **模型配置** | `configs/models/qwen3_0.6b.json`<br>`configs/models/qwen3_8b.json` | Qwen3-0.6B（28L, D=1024, Hq/Hkv=16/8, dh=128, F=3072, 权重共享）与 Qwen3-8B（36L, D=4096, Hq/Hkv=32/8, dh=128, F=12288）标准配置。 |
| **配置解析** | `workloads/model_spec.py` | 定义 `ModelSpec`、`RunSpec`；提供 `load_model_spec()`，自动支持 **HF `config.json`** 与**零依赖 GGUF v2/v3 header 解析**（仅读 metadata，不加载权重）；显式读取 `head_dim`，校验 `Hq % Hkv == 0`，计算权重占用（支持共享去重）与按 `Hkv` 计的 KV Cache 容量。 |
| **计算图构建** | `workloads/qwen3.py` | 定义 `OpNode` 与 `build_qwen3_graph()`：按 `n_ubatch` 切分 Prefill 序列、推进 Decode `past_len`，构建 `Embedding → L × (RMSNorm + Q/K/V + Q/K-Norm + RoPE + KVUpdate + GQA Attention + O + Residual + FFN RMSNorm + SwiGLU + Down + Residual) → 末批 R 行 Final RMSNorm + LM Head`；通过 `GRAPH_BUILDERS` 注册表支持后续扩展其他架构。 |
| **执行器与 CLI** | `workloads/runner.py` | 提供 `run_workload()`（按算子类型/形状/精度/驻留策略缓存同形节点加速仿真）、`print_workload_report()` 与命令行入口（支持切换模型、硬件、Prefill/Decode、驻留策略、融合开关与 JSON 导出）。 |
| **核心算子** | `software_model/rmsnorm.py` | 新增 `RMSNorm`（5 FLOPs/elem + `BF16↔FP32` cast 周期 + L1D/L2/L3/DRAM）。 |
| **核心算子** | `software_model/rope.py` | 新增 `RoPE`（支持 `rotary_dim` 成对旋转 + cast 周期 + 4 级存储）。 |
| **核心算子** | `software_model/elementwise.py` | 合并新增 `SwiGLU`（融合 `SiLU(gate) * up`）、`ResidualAdd`、`EmbeddingLookup`（`GET_ROWS`）、`KVCacheUpdate` 四个轻量算子，全部复用统一 `calc_xsai_offchip_io_cycles` 与 `breakdown` 格式。 |
| **验证脚本** | `ae/cls_test/test_qwen3_workloads.py` | 覆盖 HF/GGUF 解析校验、单算子驻留测试、`129 = 128 + 1` microbatch 与 `R=1` LM head 断言，以及 Qwen3-0.6B / 8B 的 Prefill & Decode 端到端测试。 |

---

## 3. 快速使用

### 命令行运行任意 Qwen3 配置或 GGUF 文件
```bash
cd LLMCompass

# Prefill 示例（含 microbatch 切分）
python workloads/runner.py \
  --model configs/models/qwen3_0.6b.json \
  --hardware configs/XSAI_single_core_bf16.json \
  --mode prefill --prompt-len 129 --ubatch 128

# Decode 示例（导出 JSON 报告）
python workloads/runner.py \
  --model configs/models/qwen3_8b.json \
  --hardware configs/XSAI_single_core_bf16.json \
  --mode decode --past-len 128 --residency cold_dram --output qwen3_8b_decode.json
```

### 运行验收测试
```bash
cd LLMCompass
python ae/cls_test/test_qwen3_workloads.py
```

---

## 4. 当前边界与后续扩展点

* **当前覆盖**：单核单序列 BF16 Dense Qwen3 推理（含非融合 `FP32+Cast` 与 `--no-cast` 融合落存两种模式），不破坏原有 GPT Transformer 测试。
* **后续扩展**：
  1. 新增其他 Dense 架构（如 LLaMA / Mistral / Gemma）：在 `workloads/` 新增构图函数并注册到 `GRAPH_BUILDERS` 即可，无需改配置解析器、算子库或执行器；
  2. 对接锁定版 `llama.cpp` 实测 trace 后，按需补充量化 GGUF（如 `Q8_0` / `Q4_K_M` 块流量与反量化）、FlashAttention 融合路径及 Decode GEMV 的实际 CUTE/RVV 路由策略。
