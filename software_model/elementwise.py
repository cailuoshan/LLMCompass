from math import ceil
from hardware_model.device import Device
from software_model.operators import Operator
from software_model.utils import Tensor, DataType, calc_xsai_offchip_io_cycles
from utils import size


class SwiGLU(Operator):
    """Fused SwiGLU activation: out = SiLU(gate) * up = (gate / (1 + exp(-gate))) * up."""

    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.shape = None
        self.num_elems = 0
        self.breakdown = None

    def __call__(self, gate: Tensor, up: Tensor) -> Tensor:
        assert self.data_type == gate.data_type == up.data_type
        assert gate.shape == up.shape
        self.shape = gate.shape
        self.num_elems = size(gate.shape)
        return Tensor(gate.shape, self.data_type)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        in_ws = self.data_type.word_size

        # neg + exp + add(1) + div + mul(gate) + mul(up) -> flops_per_exp + 4 FLOPs/elem
        total_flops = self.num_elems * (vu.flops_per_exp + 4)
        base_compute_cycles = ceil(total_flops / cm.total_vector_flops_per_cycle)

        # 2 inputs widen (BF16->FP32) + 1 output narrow (FP32->BF16)
        if self.data_type.name != vu.data_type.name:
            cast_cycles = 3 * ceil(
                self.num_elems / (vu.cvt_elems_per_cycle * cm.core_count)
            )
        else:
            cast_cycles = 0
        compute_cycles = base_compute_cycles + cast_cycles

        read_bytes = self.num_elems * in_ws * 2
        write_bytes = self.num_elems * in_ws
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(
            compute_cycles, l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles
        )
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "SwiGLU",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": compute_cycles,
            "cast_cycles": cast_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class ResidualAdd(Operator):
    """Elementwise residual addition: out = x + y."""

    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.shape = None
        self.num_elems = 0
        self.breakdown = None

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        assert self.data_type == x.data_type == y.data_type
        assert x.shape == y.shape
        self.shape = x.shape
        self.num_elems = size(x.shape)
        return Tensor(x.shape, self.data_type)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        in_ws = self.data_type.word_size

        base_compute_cycles = ceil(self.num_elems / cm.total_vector_flops_per_cycle)
        if self.data_type.name != vu.data_type.name:
            cast_cycles = 3 * ceil(
                self.num_elems / (vu.cvt_elems_per_cycle * cm.core_count)
            )
        else:
            cast_cycles = 0
        compute_cycles = base_compute_cycles + cast_cycles

        read_bytes = self.num_elems * in_ws * 2
        write_bytes = self.num_elems * in_ws
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(
            compute_cycles, l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles
        )
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "ResidualAdd",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": compute_cycles,
            "cast_cycles": cast_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class EmbeddingLookup(Operator):
    """Token embedding gather (GET_ROWS): reads T selected rows of [vocab, hidden_size]."""

    def __init__(
        self,
        data_type: DataType,
        vocab_size: int,
        hidden_size: int,
        output_data_type: DataType = None,
    ):
        super().__init__(0, 0, 0, 0, data_type)
        self.output_data_type = (
            output_data_type if output_data_type is not None else data_type
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_tokens = 0
        self.shape = None
        self.breakdown = None

    def __call__(self, num_tokens: int) -> Tensor:
        assert num_tokens > 0
        self.num_tokens = num_tokens
        self.shape = [num_tokens, self.hidden_size]
        return Tensor(self.shape, self.output_data_type)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        num_elems = self.num_tokens * self.hidden_size

        # Selected rows + i32 token indices
        read_bytes = self.data_type.num_bytes(num_elems) + self.num_tokens * 4
        write_bytes = self.output_data_type.num_bytes(num_elems)
        if self.data_type.name != self.output_data_type.name:
            cast_cycles = ceil(num_elems / (vu.cvt_elems_per_cycle * cm.core_count))
        else:
            cast_cycles = 0

        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(
            cast_cycles, l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles
        )
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "EmbeddingLookup",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": cast_cycles,
            "cast_cycles": cast_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class KVCacheUpdate(Operator):
    """Append current microbatch K and V tensors ([T, Hkv, head_dim]) to KV cache."""

    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.shape = None
        self.num_elems_per_tensor = 0
        self.breakdown = None

    def __call__(self, k_tensor: Tensor, v_tensor: Tensor) -> None:
        assert self.data_type == k_tensor.data_type == v_tensor.data_type
        assert k_tensor.shape == v_tensor.shape
        self.shape = k_tensor.shape
        self.num_elems_per_tensor = size(k_tensor.shape)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        ws = self.data_type.word_size

        # Copy K and V into persistent KV cache buffer
        read_bytes = 2 * self.num_elems_per_tensor * ws
        write_bytes = 2 * self.num_elems_per_tensor * ws
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles)
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "KVCacheUpdate",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": 0,
            "cast_cycles": 0,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class ElementwiseMul(Operator):
    """Elementwise (broadcast) multiplication (GGML MUL), e.g. RMSNorm scale."""

    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.shape = None
        self.num_elems = 0
        self.scale_elems = 0
        self.breakdown = None

    def __call__(self, x: Tensor, scale: Tensor) -> Tensor:
        assert self.data_type == x.data_type == scale.data_type
        self.shape = x.shape
        self.num_elems = size(x.shape)
        self.scale_elems = size(scale.shape)
        return Tensor(x.shape, self.data_type)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        in_ws = self.data_type.word_size

        base_compute_cycles = ceil(self.num_elems / cm.total_vector_flops_per_cycle)
        if self.data_type.name != vu.data_type.name:
            cast_cycles = 2 * ceil(
                self.num_elems / (vu.cvt_elems_per_cycle * cm.core_count)
            )
        else:
            cast_cycles = 0
        compute_cycles = base_compute_cycles + cast_cycles

        read_bytes = (self.num_elems + self.scale_elems) * in_ws
        write_bytes = self.num_elems * in_ws
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(
            compute_cycles, l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles
        )
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "ElementwiseMul",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": compute_cycles,
            "cast_cycles": cast_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class ContiguousCopy(Operator):
    """Contiguous memory copy / layout reorder (GGML CONT), e.g. attention_reorder."""

    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.shape = None
        self.num_elems = 0
        self.breakdown = None

    def __call__(self, x: Tensor, output_shape=None) -> Tensor:
        assert self.data_type == x.data_type
        self.shape = x.shape if output_shape is None else list(output_shape)
        self.num_elems = size(x.shape)
        return Tensor(self.shape, self.data_type)

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit

        read_bytes = self.data_type.num_bytes(self.num_elems)
        write_bytes = read_bytes
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles)
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "ContiguousCopy",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": 0,
            "cast_cycles": 0,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency


class SetRows(Operator):
    """Indexed row scatter with optional dtype cast (GGML SET_ROWS), e.g. K/V cache write."""

    def __init__(self, src_data_type: DataType, dst_data_type: DataType = None):
        super().__init__(0, 0, 0, 0, src_data_type)
        self.dst_data_type = (
            dst_data_type if dst_data_type is not None else src_data_type
        )
        self.shape = None
        self.num_elems = 0
        self.num_indices = 0
        self.index_word_size = 8  # i64 row indices in GGML SET_ROWS
        self.breakdown = None

    def __call__(self, src: Tensor, num_indices: int) -> None:
        assert self.data_type == src.data_type
        assert num_indices > 0
        self.shape = src.shape
        self.num_elems = size(src.shape)
        self.num_indices = num_indices

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit

        if self.data_type.name != self.dst_data_type.name:
            cast_cycles = ceil(
                self.num_elems / (vu.cvt_elems_per_cycle * cm.core_count)
            )
        else:
            cast_cycles = 0

        read_bytes = (
            self.data_type.num_bytes(self.num_elems)
            + self.num_indices * self.index_word_size
        )
        write_bytes = self.dst_data_type.num_bytes(self.num_elems)
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            (read_bytes + write_bytes)
            / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        dram_bw_per_cycle = pcb_module.io_module.bandwidth / cm.clock_freq
        l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes = (
            calc_xsai_offchip_io_cycles(
                read_bytes,
                write_bytes,
                cm,
                dram_bw_per_cycle,
                residency=residency,
                writeback_to_dram=writeback_to_dram,
            )
        )

        total_cycles = max(
            cast_cycles, l1d_io_cycles, l3_to_l2_cycles, dram_to_l3_cycles
        )
        self.best_cycle_count = total_cycles
        self.best_latency = total_cycles / cm.clock_freq
        self.latency = self.best_latency
        self.breakdown = {
            "op_type": "SetRows",
            "shape": tuple(self.shape),
            "num_indices": self.num_indices,
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": cast_cycles,
            "cast_cycles": cast_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency
