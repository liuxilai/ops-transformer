# CLAUDE.md — AI Assistant Guide for ops-transformer

## Project Overview

**ops-transformer** is a production-grade C++ operator library for Huawei's **CANN** (Compute Architecture for Neural Networks) platform, targeting Ascend AI processors. It provides 80+ optimized operators for transformer-based large language models.

- **Current Version**: 9.0.0
- **Required CANN Version**: ≥ 8.5.0
- **License**: CANN Open Software License v2.0
- **Primary Language**: C++ (with Python bindings/tools)
- **Documentation Language**: Chinese (primary)

---

## Repository Structure

```
ops-transformer/
├── attention/          # ~40 attention mechanism operators
├── moe/                # ~30 Mixture-of-Experts operators
├── posembedding/       # ~10 positional embedding operators
├── mc2/                # Multi-card (multi-chip) communication operators
├── ffn/                # Feed-Forward Network operators
├── gmm/                # Grouped MatMul operators
├── common/             # Shared headers and utilities
├── cmake/              # CMake modules and find-scripts (20+ files)
├── examples/           # Example operators and standalone samples
├── experimental/       # User-contributed / experimental operators
├── tests/              # Unit tests and test configuration
├── torch_extension/    # PyTorch extension bindings
├── scripts/            # Build and utility scripts
├── docs/               # Documentation (primarily Chinese)
├── .gitcode/           # CI/CD templates (GitCode platform)
├── CMakeLists.txt      # Root CMake configuration
├── build.sh            # Primary build script (1624 lines)
├── install_deps.sh     # Dependency installation (auto-detects OS)
├── requirements.txt    # Python dependencies
├── version.info        # Version and dependency spec
└── .clang-format       # C++ code style configuration
```

### Operator Count by Category
| Directory | Operators | Purpose |
|-----------|-----------|---------|
| `attention/` | ~40 | Flash attention, MLA, sparse variants |
| `moe/` | ~26 | Token routing, expert computation |
| `posembedding/` | ~10 | RoPE, RoPE+KV cache, interleave variants |
| `mc2/` | ~4 | Cross-chip matmul and allreduce |
| `ffn/` | — | Feed-forward networks |
| `gmm/` | ~2 | Grouped matmul (e.g., swiglu quant) |

---

## Operator Directory Layout

Every operator follows this **canonical structure**:

```
<operator_name>/
├── op_host/                          # Host-side: registration, tiling, shape inference
│   ├── <op_name>_def.cpp             # Operator registration (OP_ADD macro)
│   ├── <op_name>_tiling.cpp          # Tiling strategy implementation
│   ├── <op_name>_infershape.cpp      # Output shape inference
│   ├── config/                       # Per-SoC configuration files
│   │   ├── ascend910b/
│   │   ├── ascend910_93/
│   │   ├── ascend950/
│   │   └── kirinx90/
│   └── CMakeLists.txt
├── op_kernel/                        # AICore kernel (runs on Ascend hardware)
│   ├── <op_name>.cpp                 # Kernel entry point and scheduling
│   ├── <op_name>.h                   # Kernel implementation (templated)
│   ├── <op_name>_tiling_data.h       # Tiling data structures (shared host↔kernel)
│   └── <op_name>_tiling_key.h        # Keys for tiling strategy selection
├── op_graph/                         # Graph fusion plugin (optional)
│   ├── <op_name>_graph_plugin.cpp
│   ├── <op_name>_proto.h
│   └── fusion_pass/
├── op_kernel_aicpu/                  # AICPU fallback (optional CPU path)
│   ├── <op_name>_aicpu.cpp
│   └── <op_name>_aicpu.h
├── examples/
│   └── test_aclnn_<op_name>.cpp      # Standalone verification test
├── tests/
│   └── ut/                           # Unit tests
├── README.md                         # Operator-specific documentation
└── CMakeLists.txt
```

**Key rule**: Always maintain this directory layout when adding new operators.

---

## Supported Hardware (SoCs)

| SoC | Product Family | Notes |
|-----|---------------|-------|
| `ascend910b` | Atlas A2 | Primary production target |
| `ascend910_93` | Atlas 900 | High-density cluster |
| `ascend950` | Ascend 950PR/DT | Latest generation |
| `ascend310p` | Atlas 300 inference | Inference-optimized |
| `kirinx90` | KirinX90 | Mobile/embedded |
| `mc62cm12a` | — | Specialized variant |

---

## Build System

### Prerequisites

```bash
# Install dependencies (auto-detects Debian, RHEL, openEuler, macOS)
bash install_deps.sh
```

Required: CMake ≥ 3.16, CANN ≥ 8.5.0

### Common Build Commands

```bash
# Build a specific operator package for a SoC
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score -j8

# JIT compilation mode
bash build.sh --jit --soc=ascend910b

# Run a built operator example (verify correctness)
bash build.sh --run_example flash_attention_score eager cust --vendor_name=custom

# CI-triggered full compilation check
bash build.sh --compile

# Static library build
bash build.sh --static

# Build built-in package
bash build.sh --built-in

# Include experimental operators
bash build.sh --pkg --experimental
```

### Build Flags

| Flag | Description |
|------|-------------|
| `-j[n]` | Parallel compilation threads |
| `-O[0-3]` | Optimization levels |
| `--soc=<chip>` | Target SoC (see table above) |
| `--ops=<name>` | Specific operator(s) to build |
| `--experimental` | Include experimental operators |
| `--oom` | Out-of-memory kernel mode |
| `--cann_3rd_lib_path` | Custom third-party library path |

### CMake Targets

- `ophost` — Host-side operator definitions/tiling
- `opapi` — Public API layer
- `opgraph` — Graph fusion plugins
- `onnxplugin` — ONNX framework integration

---

## Code Style Conventions

### C++ Formatting (enforced by `.clang-format`)

- **Indentation**: 4 spaces (no tabs)
- **Column limit**: 120 characters
- **Brace style**: AfterFunction wrapping (custom Huawei standard)
- **No** short blocks or single-line loops
- **Template declarations** always break to new line
- Run `clang-format` before committing C++ changes

### Naming Conventions

| Item | Convention | Example |
|------|-----------|---------|
| Operator names | snake_case | `flash_attention_score` |
| Kernel classes | PascalCase | `FlashAttentionScore` |
| Tiling structs | PascalCase + `TilingData` | `FlashAttentionScoreTilingData` |
| Tiling keys | UPPER_SNAKE_CASE | `FLASH_ATTENTION_TILING_KEY` |
| Config dirs | lowercase SoC name | `ascend910b/` |

### Kernel Implementation Pattern

Kernels use `__aicore__` attribute and a **queue-based pipeline** (TPipe):

```cpp
__aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingData* tiling) {
    pipe.InitBuffer(inQueueX, BUFFER_NUM, tilingData.blockLen * sizeof(half));
    xGm.SetGlobalBuffer((__gm__ half*)x + tilingData.blockOffset, tilingData.blockLen);
}

__aicore__ inline void Process() {
    LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    // ... computation ...
    outQueueY.EnQue(yLocal);
}
```

Key patterns:
- **BlockIdx-based distribution**: `GetBlockIdx()` for parallel block assignment
- **Template parameterization**: Data types as template parameters
- **Dual-path design**: AICore (hardware) + AICPU (CPU fallback) paths
- **Tiling separation**: Tiling strategy in `op_host/`, data layout in `_tiling_data.h`

---

## Testing

### Test Configuration

`tests/test_config.yaml` — Comprehensive 37KB test configuration covering all operators.

### Running Tests

```bash
# Run example for an operator (most common verification)
bash build.sh --run_example <operator_name> eager cust --vendor_name=custom

# Unit tests
cd tests/ut && <run per-operator UT>
```

### CI Gates (must all pass before merge)

1. Code compilation check
2. Static code analysis
3. Unit tests (UT)
4. Smoke tests

### Test File Location

Each operator's standalone test is at:
```
<operator_name>/examples/test_aclnn_<operator_name>.cpp
```

---

## Adding a New Operator

Follow the contribution workflow from `CONTRIBUTING.md`:

1. **Copy the template** from `examples/add_example/` as your starting point
2. **Create operator directory** under the appropriate category (`attention/`, `moe/`, etc.)
3. **Implement the four layers**:
   - `op_host/`: registration (`_def.cpp`), tiling (`_tiling.cpp`), shape inference (`_infershape.cpp`)
   - `op_kernel/`: AICore kernel (`.cpp` + `.h`)
   - `op_graph/`: fusion plugin if needed
   - `op_kernel_aicpu/`: CPU fallback if needed
4. **Add SoC configs** under `op_host/config/<soc_name>/`
5. **Write an example** in `examples/test_aclnn_<op_name>.cpp`
6. **Write unit tests** in `tests/ut/`
7. **Wire up CMakeLists.txt** — add the new operator to the build system
8. **Verify**: `bash build.sh --run_example <op_name> eager cust`

---

## Python Dependencies

```
pyyaml
numpy
decorator
sympy
scipy
attrs
protobuf
psutil
```

Install via: `pip install -r requirements.txt`

---

## Key Files for AI Assistants

When working in this repository, these files are most important to understand:

| File/Dir | Why Important |
|----------|--------------|
| `examples/add_example/` | Canonical reference implementation of an operator |
| `common/` | Shared utilities and headers used across operators |
| `cmake/` | Build system — understand before modifying CMakeLists.txt |
| `build.sh` | Entry point for all build operations |
| `tests/test_config.yaml` | Complete test coverage specification |
| `docs/op_list.md` | Master list of all operators |
| `CONTRIBUTING.md` | Contribution workflow and CI requirements |
| `QUICKSTART.md` | End-to-end developer guide (Docker, deploy, debug, profile) |

---

## Debugging and Profiling

Refer to `QUICKSTART.md` for full guides on:

- **Printf debugging**: Kernel-level printf via CANN debug APIs
- **DumpTensor**: Tensor value inspection at specific points
- **msprof**: Performance profiling tool for Ascend hardware

---

## CI/CD Platform

This project uses **GitCode** (not GitHub Actions). CI templates are in `.gitcode/ISSUE_TEMPLATE/`. Pull request template is in `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`.

Issue types: `feature-request`, `bug-report`, `question`, `documentation`.

---

## Recent Notable Changes (as of early 2026)

- New operators: `grouped_matmul_swiglu_quant_v2`, `fused_floyd_attention`, `matmul_allto_all`
- New chip support: Ascend 950PR/DT, KirinX90
- ONNX plugin support for transformer operators
- QuickStart Docker deployment guide
- 15+ new operators in the Dec 2025 / Jan 2026 releases
- MLA sparse mode, quantization improvements, mc2 window support
