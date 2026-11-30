# LLMCompass XSAI Single-Core Alignment Log

本文档简明记录 `LLMCompass` 为支持单核 XSAI（BF16）架构级性能建模所做的**参数映射**、**架构级补齐建模**与**代码修改清单**。

> **定位与边界**：仅修改性能模型（不改 `cost_model/`，不建模乱序核/TLB/一致性协议/Bank 冲突等微架构细节）；以 LLMCompass 仿真周期作为架构级上限，与 XSAI RTL 实测做对比以定位最大差异。

---

## 1. 硬件参数映射与架构建模补齐

新增配置文件：[configs/XSAI_single_core_bf16.json](../configs/XSAI_single_core_bf16.json)

### 1.1 硬件参数与 LLMCompass 配置字段映射

| 架构部件 | LLMCompass 对应配置字段 / 属性 | 单核 BF16 取值 | 对齐说明 |
| :--- | :--- | :--- | :--- |
| **核心与主频** | `core_count` / `frequency_Hz` / `overhead_preset` (`ComputeModule.overhead`) | `1` / `2e9` / `"XSAI"` (全 `0`) | 无 GPU Kernel Launch 开销；`2e9` 为假设主频，直接改为 `3e9` 可自动换算片外每周期带宽以对齐 DRAMsim3 默认 `3 GHz` |
| **矩阵计算单元** | `systolic_array`: `arch_type`, `array_height × array_width`, `reduce_width_byte`, `pe_pipe_depth`, `data_type`, `output_data_type` | `"cute_outer_product"`, `8 × 8`, `32`, `6`, `"bf16"` (2B), `"fp32"` (4B) | BF16 输入、FP32 累加，每 PE 每拍 16 MAC，总计 `1024 MAC/cyc`（4 TFLOPS @ 2 GHz） |
| **矩阵片上存储** | `core.matrix_reg` (`MatrixRegSpec`，新增)；原 `core.SRAM_KB` (`local_buffer`) 仅作兼容保留 | `tensor_mn=128`, `tensor_k_byte=64`, `ab_reg_count=4`, `c_reg_count=4`, `require_full_n_tile=true`（总 `288 KB`） | 硬分区为 `4×8KB AB` + `4×64KB C`，`heuristic-XSAI` 中替代原统一 `SRAM_size` 约束矩阵 Tiling |
| **向量计算单元** | `vector_unit`: `vector_width`, `flop_per_cycle`, `data_type`, `flops_per_exp`, `cvt_elems_per_cycle` | `4`, `4`, `"fp32"`, `4`, `4` | FP32 峰值 `16 FLOPs/cyc`（2×128b VFMA）；`flops_per_exp=4`（硬件 `vfexp2`）；`cvt_elems_per_cycle=4`（`vfcvt` BF16↔FP32） |
| **向量一级缓存 (L1D)** | `vector_unit.l1d_KB`, `l1d_bandwidth_per_cycle_byte`（新增） | `64 KB`, `32 B/cyc` | 独立于矩阵存储，专供向量算子使用（对应 64KB L1D + 2×128b VLSU） |
| **私有二级缓存 (L2)** | 复用 `io.global_buffer_MB` (`l2_size`), `global_buffer_bandwidth_per_cycle_byte`；新增 `l2_loader_channel_mode`, `l2_per_loader_bandwidth_per_cycle_byte`, `l1d_to_l2_bandwidth_per_cycle_byte` | `2 MB`, 物理 `512 B/cyc`, `"legacy"` (`64 B/cyc`), L1D→L2 `64 B/cyc` | 矩阵与向量共同连接 L2；默认 `"legacy"` 对齐单响应通道上限 `64 B/cyc`，切 `"multi"` 可测 `512 B/cyc` 情景 |
| **共享三级缓存 (L3)** | `io.l3_cache_MB` (`l3_size`), `l3_bandwidth_per_cycle_byte`（新增） | `16 MB`, `32 B/cyc` | 在 `global_buffer` (L2) 与片外内存之间新增 L3 层级（对应 OpenLLC 16 MB + CHI 256-bit 总线） |
| **片外内存 (DRAM)** | `memory_protocol`, `memory_channel_active_count`, `pin_count_per_channel`, `bandwidth_per_pin_bit`, `axi4_bus_width_byte` (`IOModule`) | `"DDR4"`, `2 ch × 64b × 3.2 Gbps`, AXI4 `32 B/cyc` | 有效片外带宽取 `min(DDR4 51.2 GB/s, AXI4 32B × freq)`（2 GHz 下 `25.6 B/cyc`，3 GHz 下 `17.07 B/cyc`） |

### 1.2 架构级补齐建模（非参数层面的核心机制改动）

1. **4 级异构存储层次重构**：将原版 3 级统一模型（`local_buffer → global_buffer → DRAM`）重构为双引擎共享 L2 的 4 级模型：
   * 矩阵路径：`MatrixReg (288 KB 分区) ↔ Private L2 (2 MB) ↔ Shared L3 (16 MB, 32 B/cyc) ↔ DRAM`；
   * 向量路径：`L1D (64 KB, 32 B/cyc) ↔ Private L2 (2 MB) ↔ Shared L3 (16 MB, 32 B/cyc) ↔ DRAM`；
   * 补齐统一的缓存驻留接口 `residency`（`cold_dram` / `l3_warm` / `l2_warm`）与 `writeback_to_dram`，并在 `Matmul` 超 L3 容量时执行显式 **L3→L2 嵌套分块**计算真实 DRAM 流量。
2. **矩阵阵列形态与合法执行粒度建模**：用解析公式替换 SCALE-Sim 2D 脉动阵列查表，强制按 `M→8`、`N=128`、`K→32B 归约组` 统计物理发射组数（`physical_issue_groups`），并依据 `ab_reg_count >= 4` / `c_reg_count >= 2` 决定是否允许双缓冲重叠。
3. **L2 通道带宽模式建模**：在 L2 总带宽之外引入每类 Loader 的单流带宽上限，默认对齐当前 RTL 的 `legacy` 模式（单流 `64 B/cyc`），同时保留 `multi` 模式（最高 `512 B/cyc`）开关用于情景分析。
4. **混合精度与量化/反量化闭环**：区分输入（BF16）、片上累加（FP32）与落存（FP32 或融合 BF16）精度；新增 `DtypeCast`（`FP32 ↔ BF16`）算子，并在向量算子（Softmax / LayerNorm / GeLU）输入 BF16、内部 FP32 计算时显式计入 `BF16↔FP32` 转换周期（`cast_cycles`）。

---

## 2. 源码修改清单

| 文件 | 核心改动 |
| :--- | :--- |
| `hardware_model/compute_module.py` | 新增 `MatrixRegSpec`、`overhead_dict["XSAI"]`；扩展 `SystolicArray`、`VectorUnit`、`Core`、`ComputeModule`（向后兼容旧 GPU/TPU 配置）。 |
| `design_space_exploration/dse.py` | `template_to_system()` 解析新增字段，解除 `flops_per_exp=35`、`overhead=A100`、`input_word_size==output_word_size` 硬编码，修复 `VectorUnit.data_type` 未透传问题。 |
| `software_model/utils.py` | 新增 `bf16` (2B) 与统一外存流量计算函数 `calc_xsai_offchip_io_cycles`。 |
| `software_model/matmul.py` | 新增 `compile_mode="heuristic-XSAI"`（解析周期、硬件粒度约束、槽位双缓冲、显式 L3→L2 分块、输入精度校验与 `output_data_type` 支持）；修复 `roofline_model` 缺 `word_size` 及 `BatchedMatmul` 未透传 `data_type` 的 Bug。 |
| `software_model/quant_dequant.py` | 新增 `DtypeCast` 算子，建模 `FP32 ↔ BF16` 计算与 4 级存储访存。 |
| `software_model/softmax.py`<br>`software_model/layernorm.py`<br>`software_model/gelu.py` | 新增 `heuristic-XSAI` 路径（对接 `L1D 64KB / 32B/cyc`、`L2`、`L3`、`DRAM` 与统一 `residency`，计入 `BF16↔FP32` 转换周期）。 |
| `software_model/transformer.py` | 支持 `enable_bf16_cast` 与 `residency` 参数（切换非融合 FP32+Cast 与融合 BF16 落存）；新增 `get_breakdown_report()` 输出逐算子周期与搬运字节明细。 |
| `ae/cls_test/test_xsai_single_core.py` | 单核验证脚本（4 项约束/口径回归断言、单算子套件、`d=1024` 与 `d=12288` Transformer Legacy/Multi 对比）。 |

---

## 3. 运行方式与后续待校准项

```bash
cd LLMCompass
python ae/cls_test/test_xsai_single_core.py
```

* **待结合 RTL 实测校准**：目标主频（`2 GHz` vs `3 GHz`）、DDR4 有效带宽系数、`pe_pipe_depth=6`、`VectorUnit` 有效吞吐与 `flops_per_exp`/`cvt_elems_per_cycle`、以及实际软件栈的 GEMV 路由、`FP32→BF16` 融合方式与 Cache 驻留口径。
* **后续算子扩展**：按实际模型补充 GQA、RMSNorm、SwiGLU/SiLU、RoPE 及 INT8/FP8 精度。
