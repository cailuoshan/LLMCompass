# LLMCompass XSAI Alignment Log

本文档以**增量日志**形式记录 `LLMCompass` 为对齐 XSAI 硬件架构与 `llama.cpp` 推理负载所做的全部核心改动（按时间倒序排列，最新改动位于最前）。

> **定位与边界**：仅修改性能建模（不改 `cost_model/`，不建模乱序核/TLB/一致性协议/Bank 冲突等微架构细节）；以 LLMCompass 仿真周期作为架构级上限，与 XSAI RTL 实测做对比以定位优化空间。

---

## [2026-12-07] 更新 MinimalMatrixConfig 3 层实测基线至 `XSAI-261203` `llama.cpp` 并重命名对比 CSV

**改动总述**：以最新 Palladium Z1 上 `XSAI-261203` 运行 `llama.cpp`（`build: 4aefac05 (7922)`, `xsai-llama-run.log`）的 3 层实测数据替换原 FPGA 优化前基线。

### 主要更新

**基线数据更新（[ae/cls_test/test_qwen3_minimal_actual_compare.py]）**
   * `BASELINE_RUN_META` 更新为 `xsai-261203-llama-3L`（`graphs=2, nodes=79`，总计 `812.191 M`，扣除 `embd 0.613 M` 后 78 个 Block 节点合计 `811.578 M`；`[AME_PROFILE]` 内部 `packed_total = 496.585 M`、`ame_tile_call = 38.466 M`）。
   * `BASELINE_3L_BLOCK_ROWS` 全部 22 项算子/类别周期更新为最新实测值（3 层 78 节点合计 `811.579 M` vs ColdDRAM `serial 25.316 M` / `32.06x`，`async_dag 19.882 M` / `40.82x`；Q8 `ame_tile_call` `38.466 M` vs `MatrixIdeal 13.116 M` / `2.93x`）。

```bash
python ae/cls_test/test_qwen3_minimal_actual_compare.py --csv qwen3_0.6b_prefill_minimal_oracle_vs_actual.csv
```

---

## [2026-12-01] MinimalMatrixConfig 多精度、Q8_0 对齐与 26 个算子节点对比及双执行流异步调度

**改动总述**：新增 `MinimalMatrixConfig`（同核 INT8 + BF16）硬件配置，对齐 `llama.cpp` Qwen3-0.6B `Q8_0` 非 FlashAttention 26 节点计算图与接口量化/反量化耗时，并引入 `matrix`（CUTE）与 `vector`（CPU/VPU）双执行流 `async_dag` 异步调度与共享总线带宽仲裁，支持与 XSAI RTL 在 FPGA 上的 3 层实测基线逐项对比及 CSV 导出。

### 主要功能实现

1. **`MinimalMatrixConfig` 硬件配置与同核多精度支持**
   * 新建 [configs/XSAI_minimal_1core.json](../configs/XSAI_minimal_1core.json)：对齐 `4×4` PE、`ReduceWidthByte=32`、`Tensor_MN=64`（`80 KB` MatrixReg，强制 `N=64`）、L1D `32 KB`、Private L2 `2 MB`（`256B/64B`）、Shared L3 `4 MB`（`32B`）、DDR4-3200 2ch、`2 GHz`。
   * `hardware_model/compute_module.py` & `design_space_exploration/dse.py`：`SystolicArray` 新增 `supported_data_types`（`{"int8": "int32", "bf16": "fp32"}`）与 `resolve_precision()` 动态推导算子精度与吞吐（INT8 `512 MAC/cyc`、BF16 `256 MAC/cyc`）；`VectorUnit` 新增 `int8_mac_per_cycle`。
   * `software_model/utils.py`：`DataType` 支持块量化字节统计，新增 `int32` 与 `q8_0`（`34 B / 32 elem`）。

2. **多精度 `Matmul`、接口量化/反量化双分母与 RVV Fallback**
   * `software_model/matmul.py`：`Matmul` / `BatchedMatmul` 支持分离的计算精度与输入存储精度（如 `q8_0`/`fp32` 走 `CUTE_INT8`，`fp16`/`fp32` 走 `CUTE_BF16`）；`BatchedMatmul` 支持 GQA `src0_unique_batches` 去重 KV 流量；支持 `M < 64 || N < 64` 自动路由至 RVV fallback（`allow_rvv_fallback=True`）。
   * 新增 `_calc_xsai_io_convert_cycles`，为 GGML 完整节点补齐接口必需的 VPU 量化/反量化/转换与 L1D/L2 传输周期（Q8 的 `F32→INT8` 与 `INT32→F32`；`kq`/`kqv` 按 8 个唯一 KV head 计的 `F16→BF16` 与 16 个 Q head 的 `F32→BF16`），在 `breakdown` 中同时输出纯矩阵上限 `matrix_ideal_cycles` 及完整节点上限 `node_ideal_cycles_serial` / `node_ideal_cycles_pipelined`。

3. **非 FA 26 节点算子补齐与计算图对齐**
   * `software_model/elementwise.py`：新增 `ElementwiseMul`（`MUL`）、`ContiguousCopy`（`CONT`）、`SetRows`（`SET_ROWS`，含 `i64` 索引读与 `f32→f16` 转换）；`EmbeddingLookup` 支持 `q8_0 → fp32`。
   * `software_model/rmsnorm.py` & `software_model/softmax.py`：`RMSNorm` 新增 `with_scale=False` 纯归一化模式；`Softmax` 新增可选 `mask` 访存与计算流量。
   * `workloads/model_spec.py` & `workloads/qwen3.py`：`RunSpec` 新增 `act_dtype`、`attn_compute_dtype`、`kv_len`（对齐 `256`）、`split_norm_scale`、`num_layers_override`、`block_only`、`schedule_mode`；`split_norm_scale=True` 时严格按报告顺序生成 26 节点非 FA Transformer Block（`v_proj` 位于 `k_proj` 之前）。

4. **双执行流 `async_dag` 异步调度与共享带宽仲裁**
   * `workloads/qwen3.py`：`OpNode` 新增 `exec_stream`（`"matrix"` / `"vector"`）与显式前驱依赖 `deps`，将扁平算子表升级为轻量 DAG。
   * `workloads/runner.py`：新增 `_schedule_async_dag_segment`，在 `"async_dag"` 模式下维护 CUTE 与 VPU 双异步队列，算子内启用 `node_ideal_cycles_pipelined` 流水，跨算子对重叠区间按共享 L3/DRAM 物理带宽做区间扫描仲裁（防止违背总线带宽上限）；CLI 新增 `--schedule-mode` 与 `--dram-bpc`（支持 FPGA 实测 `B/cyc` 校准）。

5. **验证与基线对比**
   * 新建 [ae/cls_test/test_qwen3_minimal_fpga_compare.py](../ae/cls_test/test_qwen3_minimal_fpga_compare.py)：输出 ColdDRAM 下 `serial` 与 `async_dag` 两种调度的逐算子及端到端对比表，并支持 `--csv` 与 `--dram-bpc`（初始对齐原 3 层诊断基线 `309.153 M`，现已于 `2026-12-07` 更新为 `XSAI-261203` `llama.cpp` 基线 `811.579 M`）。

```bash
python ae/cls_test/test_qwen3_minimal_fpga_compare.py --csv qwen3_0.6b_prefill_minimal_oracle_vs_actual.csv
```

---

## [2026-11-30] 解耦负载框架与 Qwen3 / llama.cpp 核心算子对齐

**改动总述**：建立“配置解析 → 计算图构建 → 核心算子 → 执行器”三层解耦的 LLM 负载框架，支持从 HuggingFace `config.json` 或 GGUF 文件头灵活加载 Qwen3-0.6B / Qwen3-8B 等 Dense 模型，并补齐 Qwen3 推理核心算子。

### 主要功能实现

1. **三层解耦架构**
   * **配置解析**（`workloads/model_spec.py`）：定义 `ModelSpec` 与 `RunSpec`，提供统一入口 `load_model_spec()`，同时支持 **HF `config.json`** 与**零依赖 GGUF v2/v3 header 解析**（仅读 metadata，不加载权重）；显式读取 `head_dim`，校验 `Hq % Hkv == 0`，计算权重（支持词表共享去重）与按 `Hkv` 计的 KV Cache 占用。
   * **计算图构建**（`workloads/qwen3.py`）：定义 `OpNode`、`build_qwen3_graph()` 与架构注册表 `GRAPH_BUILDERS`；对齐 `llama.cpp` 微批切分（`n_ubatch`）、Decode `past_len` 推进以及仅末批执行 `R` 行 `Final RMSNorm + LM Head`。
   * **执行器与 CLI**（`workloads/runner.py`）：提供 `run_workload()`（同形算子仿真结果缓存复用）、`print_workload_report()` 及命令行工具（支持切换模型/硬件/Prefill/Decode/驻留策略/JSON 导出）。
2. **新增模型配置与核心算子**
   * 新增 `configs/models/qwen3_0.6b.json` 与 `configs/models/qwen3_8b.json`。
   * 新增 `software_model/rmsnorm.py`（`RMSNorm`）、`software_model/rope.py`（`RoPE`）、`software_model/elementwise.py`（`SwiGLU`、`ResidualAdd`、`EmbeddingLookup`、`KVCacheUpdate`），全部复用统一 `calc_xsai_offchip_io_cycles` 与 `breakdown` 接口。
3. **验证与使用**
   * 新增 `ae/cls_test/test_qwen3_workloads.py`，覆盖 HF/GGUF 解析、`129 = 128 + 1` 微批与 `R=1` LM Head 断言，以及 Qwen3-0.6B / 8B Prefill & Decode 端到端测试。

```bash
python ae/cls_test/test_qwen3_workloads.py
python workloads/runner.py --model configs/models/qwen3_0.6b.json --hardware configs/XSAI_single_core_bf16.json --mode prefill --prompt-len 129 --ubatch 128
```

---

## [2026-11-30] 单核 XSAI (`DefaultMatrixConfig`, BF16) 硬件参数映射与架构建模补齐

**改动总述**：完成单核 XSAI BF16 硬件配置对齐，将 LLMCompass 从原版 3 级统一存储重构为双引擎共享 L2 的 4 级异构存储模型，新增 `heuristic-XSAI` 解析式矩阵引擎建模与混合精度转换闭环。

### 主要功能实现

1. **硬件参数映射（[configs/XSAI_single_core_bf16.json](../configs/XSAI_single_core_bf16.json)）**
   * **核心与主频**：`core_count=1`、`frequency_Hz=2e9`、`overhead_preset="XSAI"`（无 GPU Kernel Launch 开销）。
   * **矩阵计算与片上存储**：`arch_type="cute_outer_product"`、`8×8` PE、`reduce_width_byte=32`、`pe_pipe_depth=6`（BF16→FP32，`1024 MAC/cyc`）；新增 `MatrixRegSpec`（`tensor_mn=128`, `tensor_k_byte=64`, `ab_reg_count=4`, `c_reg_count=4`, `require_full_n_tile=true`，共 `288 KB` 硬分区）。
   * **向量单元与 L1D**：`VLEN=128`（`16 FP32 FLOPs/cyc`、`flops_per_exp=4` 对应 `vfexp2`、`cvt_elems_per_cycle=4` 对应 `vfcvt`）；独立 L1D `64 KB` / `32 B/cyc`。
   * **L2 / L3 / DRAM**：Private L2 `2 MB`（支持 `"legacy"` 单流 `64 B/cyc` 与 `"multi"` `512 B/cyc`）；新增 Shared L3 `16 MB` / CHI `32 B/cyc`；DDR4-3200 2ch 有效带宽受 `min(DDR4, AXI4)` 约束。
2. **核心机制与源码改动**
   * `hardware_model/compute_module.py` & `design_space_exploration/dse.py`：新增 `MatrixRegSpec`、`overhead_dict["XSAI"]`，扩展 `SystolicArray`、`VectorUnit`、`Core`、`ComputeModule` 并在 `template_to_system()` 中透传解析。
   * `software_model/utils.py`：新增 `bf16` 与统一外存流量函数 `calc_xsai_offchip_io_cycles`（支持 `residency = cold_dram | l3_warm | l2_warm` 与 `writeback_to_dram`）。
   * `software_model/matmul.py`：新增 `compile_mode="heuristic-XSAI"`（解析发射组公式、`M→8`/`N=tensor_mn`/`K→32B` 硬件粒度约束、槽位双缓冲、显式 L3→L2 嵌套分块、输入精度校验与 `output_data_type`）；修复 `roofline_model` 缺 `word_size` 与 `BatchedMatmul` 未透传 `data_type` 的 Bug。
   * `software_model/quant_dequant.py` & 向量算子（`softmax.py` / `layernorm.py` / `gelu.py` / `transformer.py`）：新增 `DtypeCast`（`FP32↔BF16`），补齐 `heuristic-XSAI` 4 级存储路径与 `cast_cycles` 统计。
3. **验证与使用**
   * 新增 `ae/cls_test/test_xsai_single_core.py`（4 项约束回归断言、单算子套件及 `d=1024`/`12288` Transformer Legacy/Multi 对比）。

```bash
python ae/cls_test/test_xsai_single_core.py
```
