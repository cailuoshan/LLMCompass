from math import ceil
from hardware_model.device import Device
from software_model.operators import Operator
from software_model.utils import Tensor, DataType, calc_xsai_offchip_io_cycles
from utils import size


class RoPE(Operator):
    """Rotary Position Embedding applied to Q/K tensors of shape [..., head_dim]."""

    def __init__(self, data_type: DataType, rotary_dim: int = None):
        super().__init__(0, 0, 0, 0, data_type)
        self.rotary_dim = rotary_dim
        self.shape = None
        self.num_vectors = 0
        self.head_dim = 0
        self.breakdown = None

    def __call__(self, input_tensor: Tensor) -> Tensor:
        assert self.data_type == input_tensor.data_type
        self.shape = input_tensor.shape
        self.num_vectors = size(input_tensor.shape[:-1])
        self.head_dim = input_tensor.shape[-1]
        if self.rotary_dim is None:
            self.rotary_dim = self.head_dim
        assert self.rotary_dim <= self.head_dim and self.rotary_dim % 2 == 0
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
        rot_elems = self.num_vectors * self.rotary_dim

        # Pairwise rotation: (x0*cos - x1*sin, x0*sin + x1*cos) -> ~4 FLOPs per rotary element
        total_flops = rot_elems * 4
        base_compute_cycles = ceil(total_flops / cm.total_vector_flops_per_cycle)

        if self.data_type.name != vu.data_type.name:
            cast_cycles = 2 * ceil(rot_elems / (vu.cvt_elems_per_cycle * cm.core_count))
        else:
            cast_cycles = 0
        compute_cycles = base_compute_cycles + cast_cycles

        # Read rotary elements + sin/cos table, write rotated elements
        read_bytes = rot_elems * in_ws
        write_bytes = rot_elems * in_ws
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
            "op_type": "RoPE",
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
