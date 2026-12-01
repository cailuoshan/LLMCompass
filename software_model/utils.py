from math import ceil
from typing import List
from utils import size


class DataType:
    def __init__(
        self,
        name: str,
        word_size: float,
        block_elements: int = 1,
        block_bytes: int = None,
    ) -> None:
        self.name = name
        self.word_size = word_size
        self.block_elements = block_elements
        self.block_bytes = block_bytes if block_bytes is not None else int(word_size)

    def num_bytes(self, num_elements: int) -> int:
        if self.block_elements > 1:
            return ceil(num_elements / self.block_elements) * self.block_bytes
        return int(ceil(num_elements * self.word_size))

data_type_dict = {
    "int8": DataType("int8", 1),
    "int32": DataType("int32", 4),
    "q8_0": DataType("q8_0", 34 / 32, block_elements=32, block_bytes=34),
    "fp16": DataType("fp16", 2),
    "bf16": DataType("bf16", 2),
    "fp32": DataType("fp32", 4),
}

class Tensor:
    def __init__(
        self, shape: List, data_type=data_type_dict["fp16"]
    ) -> None:
        self.shape = shape
        self.size = size(shape)
        self.data_type = data_type

    @property
    def num_bytes(self) -> int:
        return self.data_type.num_bytes(self.size)


def calc_xsai_offchip_io_cycles(
    read_bytes: int,
    write_bytes: int,
    compute_module,
    dram_bw_per_cycle: float,
    residency: str = "cold_dram",
    writeback_to_dram: bool = None,
):
    """Unified L3 <-> L2 (CHI) and L3 <-> DRAM IO cycle calculator for XSAI operators.

    residency:
      - "cold_dram": inputs fetched from DRAM -> L3 -> L2; outputs written to L3 (and DRAM if writeback_to_dram).
      - "l3_warm": inputs hit in L3 (L3 -> L2 only, no DRAM read); outputs stay in L3 unless writeback_to_dram=True.
      - "l2_warm": inputs hit in L2 (0 L3/DRAM read); outputs stay in L2 unless writeback_to_dram=True.
    """
    if residency not in ("cold_dram", "l3_warm", "l2_warm"):
        raise ValueError(
            f"Unsupported residency '{residency}', expected 'cold_dram', 'l3_warm', or 'l2_warm'"
        )
    if writeback_to_dram is None:
        writeback_to_dram = residency == "cold_dram"

    l3_bw = (
        compute_module.l3_bandwidth_per_cycle
        if compute_module.l3_bandwidth_per_cycle is not None
        else dram_bw_per_cycle
    )
    has_l3 = compute_module.l3_size > 0
    total_bytes = read_bytes + write_bytes

    if residency == "l2_warm" and total_bytes <= compute_module.l2_size:
        l3_bytes = write_bytes if (writeback_to_dram and has_l3) else 0
        dram_bytes = write_bytes if writeback_to_dram else 0
    elif residency == "l3_warm" and (not has_l3 or total_bytes <= compute_module.l3_size):
        l3_bytes = total_bytes if has_l3 else 0
        dram_bytes = write_bytes if writeback_to_dram else 0
    else:
        # cold_dram, or working set overflows the assumed warm cache level
        l3_bytes = total_bytes if has_l3 else 0
        dram_bytes = read_bytes + (write_bytes if writeback_to_dram else 0)

    l3_to_l2_cycles = ceil(l3_bytes / l3_bw) if (has_l3 and l3_bytes > 0) else 0
    dram_to_l3_cycles = ceil(dram_bytes / dram_bw_per_cycle) if dram_bytes > 0 else 0
    return l3_to_l2_cycles, dram_to_l3_cycles, l3_bytes, dram_bytes
        
