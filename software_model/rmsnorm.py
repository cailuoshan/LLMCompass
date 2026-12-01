from math import ceil
from hardware_model.device import Device
from software_model.operators import Operator
from software_model.utils import Tensor, DataType, calc_xsai_offchip_io_cycles
from utils import size


class RMSNorm(Operator):
    """RMSNorm operator: y = x / sqrt(mean(x^2) + eps) [* weight if with_scale]."""

    def __init__(self, data_type: DataType, with_scale: bool = True):
        super().__init__(0, 0, 0, 0, data_type)
        self.with_scale = with_scale
        self.shape = None
        self.M = 0
        self.N = 0
        self.breakdown = None

    def __call__(self, input_tensor: Tensor) -> Tensor:
        assert self.data_type == input_tensor.data_type
        self.shape = input_tensor.shape
        self.M = size(input_tensor.shape[:-1])
        self.N = input_tensor.shape[-1]
        return Tensor(input_tensor.shape, self.data_type)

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
        vec_ws = vu.data_type.word_size
        num_elems = self.M * self.N

        # Square + sum reduction + rsqrt + scale (+ affine weight if with_scale)
        flops_per_elem = 5 if self.with_scale else 4
        total_flops = num_elems * flops_per_elem
        base_compute_cycles = ceil(total_flops / cm.total_vector_flops_per_cycle)

        if self.data_type.name != vu.data_type.name:
            cast_cycles = 2 * ceil(num_elems / (vu.cvt_elems_per_cycle * cm.core_count))
        else:
            cast_cycles = 0
        compute_cycles = base_compute_cycles + cast_cycles

        # VPU <-> L1D: row fits in L1D -> 2 passes (read+write), else 3 passes
        l1d_size = vu.l1d_size if vu.l1d_size is not None else cm.core.SRAM_size
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        passes_l1d = 2 if (self.N * vec_ws) <= l1d_size else 3
        weight_bytes = (self.N * in_ws) if self.with_scale else 0
        l1d_bytes = num_elems * in_ws * passes_l1d + weight_bytes
        l1d_io_cycles = ceil(
            l1d_bytes / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
        )

        # Read input [M, N] (+ weight [N] if with_scale), write output [M, N]
        read_bytes = num_elems * in_ws + weight_bytes
        write_bytes = num_elems * in_ws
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
            "op_type": "RMSNorm",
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
