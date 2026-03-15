# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ops-transformer is a CANN (Compute Architecture for Neural Networks) operator library providing transformer-class operators for large language models on Ascend NPUs. Written in C++17 using the AscendC device programming model. Documentation is primarily in Chinese.

## Build Commands

```bash
# Build a specific operator package (most common)
bash build.sh --pkg --soc=ascend910b --ops=<op_name> -j16

# Build all operators
bash build.sh --pkg --soc=ascend910b -j16

# Run an operator example
bash build.sh --run_example <op_name> eager cust --vendor_name=custom

# Build with experimental operators
bash build.sh --pkg --soc=ascend910b --experimental

# Install dependencies
bash install_deps.sh
```

Supported SoCs: `ascend910b`, `ascend910_93`, `ascend950`, `ascend310p`, `kirinx90`, `mc62cm12a`

SoC-to-architecture mapping: ascend310p=arch20, ascend910b/ascend910_93=arch32, ascend950=arch35, mc62cm12a=arch38

## Testing

```bash
# Build and run host-side unit tests
bash build.sh --ut --soc=ascend910b --ops=<op_name> --op_host_ut

# Build and run API unit tests
bash build.sh --ut --soc=ascend910b --ops=<op_name> --op_api_ut

# Build and run kernel unit tests
bash build.sh --ut --soc=ascend910b --ops=<op_name> --op_kernel_ut

# Run all UT types
bash build.sh --ut --soc=ascend910b --ops=<op_name> --op_host_ut --op_api_ut
```

Test framework: Google Test (gtest). Tests are located under each operator's `tests/ut/` directory and in `tests/ut/`.

## Code Style

- Enforced via `.clang-format`: 4-space indent, 120 column limit, pointer aligned right (`int *p`), function braces on new line, control statement braces inline
- C++ coding standards per CANN community guidelines

## Architecture

### Operator Structure (3-tier pattern)

Every operator follows a consistent directory layout:

```
${op_class}/${op_name}/
├── op_host/                    # Host-side logic
│   ├── ${op_name}_def.cpp      # Operator definition (params, outputs, data types)
│   ├── ${op_name}_tiling.cpp   # Tiling strategy (how to partition work across cores)
│   └── ${op_name}_infershape.cpp  # Output shape inference
├── op_kernel/                  # Device kernel (AscendC)
│   ├── ${op_name}.cpp          # Kernel entry point and dispatch
│   ├── ${op_name}.h            # Kernel implementation (Init/Process/Compute pattern)
│   ├── ${op_name}_tiling_data.h   # Tiling parameter structure
│   └── ${op_name}_tiling_key.h    # Tiling strategy key enum
├── CMakeLists.txt
├── examples/                   # Usage examples (test_aclnn_*.cpp)
├── tests/ut/                   # Unit tests
└── docs/                       # Operator documentation
```

Architecture-specific implementations go in `arch32/`, `arch35/`, `arch38/` subdirectories under `op_host/` and `op_kernel/`.

### Operator Categories

- **attention/**: Attention operators (flash attention, sparse attention, GQA, MLA, etc.)
- **moe/**: Mixture of Experts operators (token routing, expert computation)
- **mc2/**: Collective communication + matmul fusion operators
- **posembedding/**: Positional embedding operators (RoPE variants)
- **ffn/**: Feed-forward network operators
- **gmm/**: Grouped matrix multiplication operators
- **common/**: Shared headers, utilities, ONNX plugins
- **experimental/**: User-contributed operators (simplified deliverables)
- **examples/**: End-to-end example operators (add_example is the reference implementation)

### Key Abstractions

- **Tiling**: Partitions tensor work across AI cores. Defined by `TilingKey` (strategy variant) and `TilingData` (parameters passed to kernel). Host computes tiling params, kernel consumes them.
- **AscendC Kernel Model**: Queue-based data flow (`inputQueue.DeQue()` -> compute -> `outputQueue.EnQue()`), `__aicore__` function decorator, `LocalTensor`/`GlobalTensor` abstractions.
- **ACLNN API**: The generated C API layer (aclnn prefix) that users call to invoke operators.

### Build System

CMake-based with `build.sh` as the main entry point. Key CMake options: `BUILD_OPEN_PROJECT`, `ENABLE_TEST`, `ENABLE_EXPERIMENTAL`, `ASCEND_COMPUTE_UNIT`, `ASCEND_OP_NAME`. Build scripts under `cmake/scripts/` handle AscendC compilation and operator description parsing.

### Contributing New Operators

New operator contributions go to `experimental/` directory. Minimum deliverables: kernel `.cpp`, test file, `CMakeLists.txt`, and `README.md`. Standard operators additionally require `op_host/` (def, tiling, infershape) and `op_kernel/` (full structure). See CONTRIBUTING.md for the full process.

## Key Files

- `classify_rule.yaml`: Operator classification metadata and rules (59KB)
- `version.info`: Version and CANN dependency info
- `cmake/config.cmake`: Build configuration and dependency resolution
