from math import ceil
from software_model.utils import DataType, data_type_dict


class MatrixRegSpec:
    def __init__(
        self,
        tensor_mn: int = 128,
        tensor_k_byte: int = 64,
        ab_reg_count: int = 4,
        c_reg_count: int = 4,
        require_full_n_tile: bool = True,
    ):
        self.tensor_mn = tensor_mn
        self.tensor_k_byte = tensor_k_byte
        self.ab_reg_count = ab_reg_count
        self.c_reg_count = c_reg_count
        self.require_full_n_tile = require_full_n_tile
        self.ab_reg_bytes = tensor_mn * tensor_k_byte

    def c_reg_bytes(self, acc_word_size: int) -> int:
        return self.tensor_mn * self.tensor_mn * acc_word_size

    def total_bytes(self, acc_word_size: int) -> int:
        return (
            self.ab_reg_count * self.ab_reg_bytes
            + self.c_reg_count * self.c_reg_bytes(acc_word_size)
        )


class VectorUnit:
    def __init__(
        self,
        total_vector_flops_per_cycle,
        word_size,
        flops_per_exp,
        vector_width,
        vector_count,
        data_type=data_type_dict["fp16"],
        cvt_elems_per_cycle=None,
        l1d_size=None,
        l1d_bandwidth_per_cycle=None,
        int8_mac_per_cycle=None,
    ):
        self.total_vector_flops_per_cycle = total_vector_flops_per_cycle
        self.word_size = word_size  # Byte
        self.flops_per_exp = flops_per_exp  # flops per exp instruction
        self.vector_width = vector_width
        self.vector_count = vector_count
        self.flops_per_cycle = ceil(
            total_vector_flops_per_cycle / vector_width / vector_count
        )
        self.data_type = data_type
        self.cvt_elems_per_cycle = (
            cvt_elems_per_cycle
            if cvt_elems_per_cycle is not None
            else vector_width * vector_count
        )
        self.int8_mac_per_cycle = (
            int8_mac_per_cycle
            if int8_mac_per_cycle is not None
            else total_vector_flops_per_cycle * 2
        )
        self.l1d_size = int(l1d_size) if l1d_size is not None else None  # Byte
        self.l1d_bandwidth_per_cycle = l1d_bandwidth_per_cycle  # Byte/clock


vector_unit_dict = {
    "A100_fp16": VectorUnit(512, 2, 35, 32, 4),
    "TPUv3_fp32": VectorUnit(128 * 8, 4, 15, 128, 8, data_type_dict["fp32"]),
    "MI210_fp32": VectorUnit(128, 4, 18, 16, 4, data_type_dict["fp32"]),
    "TPUv3_new": VectorUnit(128 * 4, 4, 15, 128, 4, data_type_dict["fp32"]),
}


class SystolicArray:
    def __init__(
        self,
        array_height,
        array_width,
        mac_per_cycle,
        input_word_size,
        output_word_size,
        arch_type="systolic_array",
        reduce_width_byte=None,
        pe_pipe_depth=0,
        input_data_type=None,
        output_data_type=None,
        supported_data_types=None,
    ):
        self.array_height = array_height
        self.array_width = array_width
        self.mac_per_cycle = mac_per_cycle
        self.input_word_size = input_word_size
        self.output_word_size = output_word_size
        self.arch_type = arch_type
        self.reduce_width_byte = reduce_width_byte
        self.pe_pipe_depth = pe_pipe_depth
        self.input_data_type = input_data_type
        self.output_data_type = output_data_type
        if supported_data_types is not None:
            self.supported_data_types = dict(supported_data_types)
        elif input_data_type is not None:
            self.supported_data_types = {
                input_data_type: output_data_type or input_data_type
            }
        else:
            self.supported_data_types = {}

    def resolve_precision(self, input_dtype_name: str):
        """Resolve (compute_in_dtype, acc_dtype, in_ws, acc_ws, mac_per_cycle) for an operator precision."""
        key = "int8" if input_dtype_name == "q8_0" else input_dtype_name
        if self.supported_data_types:
            if key not in self.supported_data_types:
                raise ValueError(
                    f"Operator input dtype '{input_dtype_name}' (resolved '{key}') is not in "
                    f"SystolicArray.supported_data_types={list(self.supported_data_types.keys())}"
                )
            acc_name = self.supported_data_types[key]
            in_ws = int(data_type_dict[key].word_size)
            acc_ws = int(data_type_dict[acc_name].word_size)
            mac_per_cyc = (
                self.reduce_width_byte // in_ws
                if self.reduce_width_byte is not None
                else self.mac_per_cycle
            )
            return key, acc_name, in_ws, acc_ws, mac_per_cyc
        return (
            self.input_data_type or key,
            self.output_data_type or key,
            self.input_word_size,
            self.output_word_size,
            self.mac_per_cycle,
        )


systolic_array_dict = {
    "A100_fp16": SystolicArray(16, 16, 1, 2, 2),
    "A100_int8": SystolicArray(16, 16, 2, 1, 4),
    "TPUv3_bf16": SystolicArray(128, 128, 1, 2, 4),
    "MI210_fp16": SystolicArray(16, 16, 0.5, 2, 2),
    "TPUv3_new": SystolicArray(128, 128, 1, 2, 4),
}


class Core:
    def __init__(
        self,
        vector_unit: VectorUnit,
        systolic_array: SystolicArray,
        systolic_array_count,
        SRAM_size,
        matrix_reg: MatrixRegSpec = None,
    ):
        self.vector_unit = vector_unit
        self.systolic_array = systolic_array
        self.systolic_array_count = systolic_array_count
        self.SRAM_size = SRAM_size  # Byte
        self.matrix_reg = matrix_reg
        # assert(vector_unit.word_size==systolic_array.word_size)
        self.vector_word_size = vector_unit.word_size


core_dict = {
    "SM_A100_fp16": Core(
        vector_unit_dict["A100_fp16"], systolic_array_dict["A100_fp16"], 4, 192 * 1024
    ),
    "SM_A100_int8": Core(
        vector_unit_dict["A100_fp16"], systolic_array_dict["A100_int8"], 4, 192 * 1024
    ),
    "Core_TPUv3_bf16": Core(
        vector_unit_dict["TPUv3_fp32"],
        systolic_array_dict["TPUv3_bf16"],
        2,
        16 * 1024 * 1024,
    ),
    "CU_MI210_fp16": Core(
        vector_unit_dict["MI210_fp32"], systolic_array_dict["MI210_fp16"], 4, 128 * 1024
    ),
    "Core_TPUv3_new": Core(
        vector_unit_dict["TPUv3_new"],
        systolic_array_dict["TPUv3_new"],
        1,
        8 * 1024 * 1024,
    ),
}
# compute_tile_dict={'SM_A100_int8':ComputeTile(512, 4096, 192*1024*8,3.41, 'TSMC N7', 128*8),'SM_A100_fp16':ComputeTile(512, 2048, 192*1024*8,3.41, 'TSMC N7', 128),}
# flops: https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html#gpu-arch__fig2
# area: https://pbs.twimg.com/media/FOT_-NJWUAARrtB?format=jpg&name=large


class Overhead:
    def __init__(self, matmul, softmax, layernorm, gelu):
        self.matmul = matmul
        self.softmax = softmax
        self.layernorm = layernorm
        self.gelu = gelu


overhead_dict = {
    "A100": Overhead(2.1e-5, 1.2e-5, 4.5e-5, 4.5e-5),
    "TPUv3": Overhead(11e-5, 30e-5, 14e-5, 10e-5),
    "MI210": Overhead(3.4e-5, 2.2e-5, 2.8e-5, 2.1e-5),
    "XSAI": Overhead(0.0, 0.0, 0.0, 0.0),
}


class ComputeModule:
    def __init__(
        self,
        core: Core,
        core_count,
        clock_freq,
        l2_size,
        l2_bandwidth_per_cycle,
        overhead: Overhead = overhead_dict["A100"],
        l2_loader_channel_mode: str = "unified",
        l2_per_loader_bandwidth_per_cycle=None,
        l1d_to_l2_bandwidth_per_cycle=None,
        l3_size: int = 0,
        l3_bandwidth_per_cycle=None,
    ):
        self.core = core
        self.core_count = core_count
        self.clock_freq = clock_freq
        self.l2_size = int(l2_size)  # Byte
        self.l2_bandwidth_per_cycle = l2_bandwidth_per_cycle  # Byte/clock
        self.l2_loader_channel_mode = l2_loader_channel_mode
        self.l2_per_loader_bandwidth_per_cycle = (
            l2_per_loader_bandwidth_per_cycle
            if l2_per_loader_bandwidth_per_cycle is not None
            else l2_bandwidth_per_cycle
        )
        self.l1d_to_l2_bandwidth_per_cycle = (
            l1d_to_l2_bandwidth_per_cycle
            if l1d_to_l2_bandwidth_per_cycle is not None
            else l2_bandwidth_per_cycle
        )
        self.l3_size = int(l3_size)  # Byte (0 means L3 is not modeled)
        self.l3_bandwidth_per_cycle = l3_bandwidth_per_cycle  # Byte/clock
        self.total_vector_flops_per_cycle = (
            core.vector_unit.total_vector_flops_per_cycle * core_count
        )
        self.total_vector_flops = self.total_vector_flops_per_cycle * clock_freq
        self.total_systolic_array_flops = (
            core_count
            * core.systolic_array_count
            * core.systolic_array.mac_per_cycle
            * 2
            * core.systolic_array.array_height
            * core.systolic_array.array_width
            * clock_freq
        )
        self.overhead = overhead


compute_module_dict = {
    "A100_fp16": ComputeModule(
        core_dict["SM_A100_fp16"],
        108,
        1.41e9,
        40 * 1024**2,
        5120,
        overhead_dict["A100"],
    ),
    "A100_int8": ComputeModule(
        core_dict["SM_A100_int8"],
        108,
        1.41e9,
        40 * 1024**2,
        5120,
        overhead_dict["A100"],
    ),
    "TPUv3_bf16": ComputeModule(
        core_dict["Core_TPUv3_bf16"],
        1,
        940e6,
        16 * 1024**3,
        490,
        overhead_dict["TPUv3"],
    ),
    "MI210_fp16": ComputeModule(
        core_dict["CU_MI210_fp16"],
        104,
        1.4e9,
        8 * 1024**2,
        4096,
        overhead_dict["MI210"],
    ),
    "TPUv3_new": ComputeModule(
        core_dict["Core_TPUv3_new"],
        2,
        940e6,
        16 * 1024**3,
        490,
        overhead_dict["TPUv3"],
    ),
}
