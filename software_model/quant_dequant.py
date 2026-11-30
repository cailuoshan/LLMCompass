from math import ceil
from hardware_model.device import Device
from software_model.operators import Operator
from software_model.utils import (
    Tensor,
    DataType,
    data_type_dict,
    calc_xsai_offchip_io_cycles,
)
from utils import size


class DtypeCast(Operator):
    """Precision conversion / quant-dequant operator (e.g., FP32 <-> BF16) on VPU Vfcvt."""

    def __init__(
        self,
        src_data_type: DataType = data_type_dict["fp32"],
        dst_data_type: DataType = data_type_dict["bf16"],
    ):
        super().__init__(0, 0, 0, 0, src_data_type)
        self.src_data_type = src_data_type
        self.dst_data_type = dst_data_type
        self.shape = None
        self.M = 0
        self.breakdown = None

    def __call__(self, input_tensor: Tensor) -> Tensor:
        assert (
            input_tensor.data_type == self.src_data_type
        ), f"DtypeCast expects {self.src_data_type.name}, got {input_tensor.data_type.name}"
        self.shape = input_tensor.shape
        self.M = size(input_tensor.shape)
        return Tensor(input_tensor.shape, self.dst_data_type)

    def roofline_model(self, pcb_module: Device):
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        total_bytes = self.M * (
            self.src_data_type.word_size + self.dst_data_type.word_size
        )
        eff_bw = min(
            pcb_module.io_module.bandwidth,
            cm.l2_bandwidth_per_cycle * cm.clock_freq,
        )
        io_latency = total_bytes / eff_bw
        compute_cycles = ceil(
            self.M / (vu.cvt_elems_per_cycle * cm.core_count)
        )
        compute_latency = compute_cycles / cm.clock_freq
        self.roofline_latency = max(compute_latency, io_latency)
        return self.roofline_latency

    def compile_and_simulate(
        self,
        pcb_module: Device,
        compile_mode: str = "heuristic-XSAI",
        residency: str = "cold_dram",
        writeback_to_dram: bool = None,
    ):
        """Simulate BF16 <-> FP32 conversion on VPU Vfcvt + unified L1D/L2/L3/DRAM hierarchy."""
        cm = pcb_module.compute_module
        vu = cm.core.vector_unit
        read_bytes = self.M * self.src_data_type.word_size
        write_bytes = self.M * self.dst_data_type.word_size
        total_bytes = read_bytes + write_bytes

        # VPU Vfcvt compute cycles (e.g. VFEX1 128-bit = 4 FP32<->BF16 elems/cycle)
        compute_cycles = ceil(
            self.M / (vu.cvt_elems_per_cycle * cm.core_count)
        )

        # VPU <-> L1D <-> L2 bandwidth
        vlsu_bw = (
            vu.l1d_bandwidth_per_cycle
            if vu.l1d_bandwidth_per_cycle is not None
            else cm.l2_bandwidth_per_cycle
        )
        l1d_io_cycles = ceil(
            total_bytes / min(vlsu_bw, cm.l1d_to_l2_bandwidth_per_cycle)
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
            "op_type": f"DtypeCast({self.src_data_type.name}->{self.dst_data_type.name})",
            "shape": tuple(self.shape),
            "total_cycles": total_cycles,
            "latency_s": self.latency,
            "vector_compute_cycles": compute_cycles,
            "cast_cycles": compute_cycles,
            "l1d_io_cycles": l1d_io_cycles,
            "l3_to_l2_cycles": l3_to_l2_cycles,
            "dram_to_l3_cycles": dram_to_l3_cycles,
            "l3_moved_bytes": l3_bytes,
            "dram_moved_bytes": dram_bytes,
            "residency": residency,
        }
        return self.latency
