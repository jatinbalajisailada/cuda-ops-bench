# CUDA Ops Bench: Fused Image Preprocessing & Tiled Matrix Multiplication

Custom PyTorch CUDA C++ extensions built from scratch, verified against PyTorch reference implementations, and benchmarked on a Tesla T4 GPU.

## Table of Contents

* [Part 1: Fused Image Pixel Preprocessing](#part-1-fused-image-pixel-preprocessing)
  * [Why Write a Custom CUDA Kernel?](#why-write-a-custom-cuda-kernel)
  * [1. Headers: `<torch/extension.h>` & `<ATen/cuda/CUDAContext.h>`](#1-headers-torchextensionh--atencudacudacontexth)
  * [2. Block and Grid Dimensions](#2-block-and-grid-dimensions)
  * [3. GPU 1D Memory (Row-Major Layout)](#3-gpu-1d-memory-row-major-layout)
  * [4. Input-to-Output Array Dimension Conversion & Normalization](#4-input-to-output-array-dimension-conversion--normalization)
  * [5. `size_t` Datatype vs. `int` Datatype](#5-size_t-datatype-vs-int-datatype)
  * [6. Input Validation: `TORCH_CHECK`](#6-input-validation-torch_check)
  * [7. `auto` Keyword & `.contiguous()` Method](#7-auto-keyword--contiguous-method)
  * [8. Allocating Output VRAM (`torch::empty`)](#8-allocating-output-vram-torchempty)
  * [9. Kernel Launch & `at::cuda::getCurrentCUDAStream()`](#9-kernel-launch--atcudagetcurrentcudastream)
  * [10. Python Binding: `PYBIND11_MODULE`](#10-python-binding-pybind11_module)
  * [11. Test & JIT Build Script: `tests/preprocess.py`](#11-test--jit-build-script-testspreprocesspy)
  * [Complete Reference Code (`kernels/preprocess.cu`)](#complete-reference-code)
  * [12. Verification (Colab GPU Execution)](#12-verification-colab-gpu-execution)
  * [Benchmarks: Preprocessing](#benchmarks-preprocessing)
* [Part 2: Tiled Matrix Multiplication](#part-2-tiled-matrix-multiplication)
  * [Verification (Matrix Multiplication)](#verification-matrix-multiplication)
  * [Benchmarks: Matrix Multiplication](#benchmarks-matrix-multiplication)

---

# Part 1: Fused Image Pixel Preprocessing

A fused PyTorch CUDA extension that converts a raw GPU image from interleaved **`H × W × 3` `uint8`** (`0–255`) into a neural-network-ready planar **`3 × H × W` `float32`** (`0.0–1.0`) tensor in a **single GPU pass**.

In standard PyTorch, the equivalent operation is:

```python
out = img.permute(2, 0, 1).float() / 255.0
```

### Why Write a Custom CUDA Kernel?

In eager PyTorch, `.permute(2, 0, 1)` is a **zero-copy view operation**—it only modifies the tensor's stride metadata and launches no GPU kernel. However, the remaining work still executes as **two separate GPU passes**:

1. **Type conversion with reordering (`.float()`):** Reads the strided `uint8` view from VRAM, converts each element to `float32`, and writes out a new contiguous `3 × H × W` `float32` tensor.
2. **Division (`/ 255.0`):** Launches a second kernel that reads that entire `float32` tensor back from VRAM, divides every element by `255.0`, and writes the final `float32` tensor back to VRAM.

Because image preprocessing is **memory-bandwidth bound**, that extra intermediate `float32` round-trip to VRAM dominates runtime. This custom kernel performs **kernel fusion**: every GPU thread reads a `uint8` pixel once, converts and normalizes it in fast GPU registers, and writes it once directly into the final `CHW` `float32` memory layout.

---

## 1. Headers: `<torch/extension.h>` & `<ATen/cuda/CUDAContext.h>`

```cpp
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
```

* **`<torch/extension.h>`**: PyTorch's umbrella header for building C++/CUDA extensions callable from Python. Internally, it includes `<torch/all.h>` (the full C++ Tensor/ATen/Autograd API: `torch::Tensor`, `TORCH_CHECK`, `torch::empty`) and `<torch/python.h>` (`Python.h`, `pybind11`, `PYBIND11_MODULE`, `TORCH_EXTENSION_NAME`, and automatic zero-copy casters between Python `torch.Tensor` and C++ `torch::Tensor`).
  * *Note:* For standalone C++ apps (LibTorch without Python), use `<torch/torch.h>` instead so you don't pull in `Python.h`.
* **`<ATen/cuda/CUDAContext.h>`**: Provides CUDA runtime utilities from ATen (PyTorch's core tensor engine)—specifically `at::cuda::getCurrentCUDAStream()`, which synchronizes custom kernel launches with PyTorch's active GPU command queue.

---

## 2. Block and Grid Dimensions

CUDA organizes parallel execution into a 2D **Grid** of **Blocks**, where each block contains a 2D tile of **Threads**. In this kernel, **one thread processes one pixel** (all 3 RGB channels).

### Launch Geometry (Host / CPU)

```cpp
dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);
```

* **`block(16, 16)`**: Launches `16 × 16 = 256` threads per block. `256` is a standard sweet spot because it is a multiple of NVIDIA's **warp size (32)** and gives the GPU scheduler high occupancy.
* **`grid((W + 15) / 16, (H + 15) / 16)`**: Computes how many `16 × 16` tiles are required to cover the entire image using **integer ceiling division**:

$$
\text{blocks} = \left\lceil \frac{N}{B} \right\rceil = \frac{N + B - 1}{B}
$$

* **Why ceiling division?** For `W = 100`, plain integer division `100 / 16 = 6` blocks (`96` threads), skipping the last 4 columns. Ceiling division `(100 + 15) / 16 = 7` blocks (`112` threads), covering every pixel with `12` extra overhang threads.

### 2D Thread-to-Pixel Mapping & Bounds Check (Device / GPU)

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;

if (x >= W || y >= H) {
  return;
}
```

* `blockIdx`: Which tile (block) this thread belongs to.
* `blockDim`: Dimensions of each tile (`16, 16`).
* `threadIdx`: Local coordinate inside the tile (`0..15`).
* **`x` maps to columns (`W`) and `y` maps to rows (`H`)** — matching `grid.x` (`W`) and `grid.y` (`H`).
* **Bounds check (`>=`, NOT `>`):** Because arrays are 0-indexed (`0..W-1` and `0..H-1`), `x == W` or `y == H` is already out of bounds. Using `>` instead of `>=` is an off-by-one bug that corrupts GPU memory. Any overhang thread from ceiling division exits immediately via `return`.

### Why `x` Must Map to Columns (`W`): Memory Coalescing

GPU threads execute in groups of 32 called **warps**, ordered along `threadIdx.x` first. When consecutive threads (`threadIdx.x = 0, 1, 2, ...`) compute consecutive `x`, they get consecutive linear pixel indices `p`:

* **Writes (`out[p + c * H * W]`):** Perfectly **coalesced** (stride 1) — all 32 threads in a warp write adjacent floats in a single memory transaction.
* Swapping `x` and `y` would make adjacent threads jump by `W` elements on every write, severely hurting memory bandwidth.

---

## 3. GPU 1D Memory (Row-Major Layout)

GPU VRAM is a single flat **1D array of bytes**, not a 2D or 3D grid. To locate pixel `(y, x)` in memory, we flatten the 2D coordinates into a 1D pixel index using **row-major order**:

```cpp
size_t p = (size_t)y * W + x;
```

* Every full row contains `W` pixels.
* To reach row `y`, skip `y * W` pixels, then step `+ x` columns across that row.
* For an image of height `H` and width `W`, `p` ranges from `0` to `H * W - 1`.

---

## 4. Input-to-Output Array Dimension Conversion & Normalization

![In to Out Conversion](references/in_out_conversion.jpg)

```cpp
for (int c = 0; c < 3; ++c) {
  out[(size_t)c * H * W + p] = in[p * 3 + c] / 255.0f;
}
```

This loop performs **two jobs simultaneously** for pixel `p` across Red (`c = 0`), Green (`c = 1`), and Blue (`c = 2`):

1. **Memory Layout Transpose (`HWC` → `CHW`):**
   * **Input `in` (`H × W × 3`, Interleaved HWC):** Each pixel occupies 3 adjacent slots `[R, G, B]`. To reach pixel `p`, jump `p * 3` slots, then add `+ c` for the channel: **`in[p * 3 + c]`**.
   * **Output `out` (`3 × H × W`, Planar CHW):** Each color channel gets its own contiguous block of size `H * W`:
     * Red plane (`c = 0`): starts at `0`
     * Green plane (`c = 1`): starts at `1 * H * W`
     * Blue plane (`c = 2`): starts at `2 * H * W`
     * Adding `+ p` places the value at pixel `p`'s slot inside that color plane: **`out[(size_t)c * H * W + p]`**.

### Concrete `2 × 2` Image Walkthrough (`H = 2, W = 2`, `H * W = 4` pixels)

Suppose **Pixel 2** (`y = 1, x = 0`, so `p = 2`) has `R = 255, G = 128, B = 0`:

| Layout | Flat 1D Memory Order | Pixel 2 Indices |
| --- | --- | --- |
| **Input `in` (HWC)** | `P0(R,G,B) \| P1(R,G,B) \| P2(R,G,B) \| P3(R,G,B)` | `6, 7, 8` (contiguous) |
| **Output `out` (CHW)** | `R(P0,P1,P2,P3) \| G(P0,P1,P2,P3) \| B(P0,P1,P2,P3)` | `2, 6, 10` (spaced by `H * W = 4`) |

* `c = 0` (Red): `out[0 * 4 + 2]` (`out[2]`) `= in[2 * 3 + 0]` (`in[6] = 255`) `/ 255.0f = 1.0f`
* `c = 1` (Green): `out[1 * 4 + 2]` (`out[6]`) `= in[2 * 3 + 1]` (`in[7] = 128`) `/ 255.0f ≈ 0.502f`
* `c = 2` (Blue): `out[2 * 4 + 2]` (`out[10]`) `= in[2 * 3 + 2]` (`in[8] = 0`) `/ 255.0f = 0.0f`

2. **Normalization (`/ 255.0f` — Why the `.0f` Matters):**

| Literal | C++ Type | What Happens in `in[...] / literal` | Output Values | GPU Performance |
| --- | --- | --- | --- | --- |
| `255` | `int` (32-bit) | Integer division truncates decimals | **Broken** (`0.0f` for `0–254`, `1.0f` for `255`) | Fast (wrong result) |
| `255.0` | `double` (64-bit) | Promotes `uint8` → FP64 div → truncates to `float` | Correct (`0.0f–1.0f`) | **Slow** (consumer RTX GPUs cap FP64 at 1/64th FP32 speed; doubles register use) |
| `255.0f` | `float` (32-bit) | Native FP32 division | Correct (`0.0f–1.0f`) | **Fastest** |

---

## 5. `size_t` Datatype vs. `int` Datatype

| Feature | `int` | `size_t` |
| --- | --- | --- |
| **Size & Sign** | 32-bit signed | 64-bit unsigned |
| **Max Value** | `2,147,483,647` (\~2.14 billion) | `~1.84 × 10^19` (18.4 quintillion) |
| **Breaking Point (`p * 3`)** | Overflows above \~715.8M pixels (`~26,755 × 26,755` or large batches) → wraps negative → GPU crash | Practically never overflows |
| **GPU Register Cost** | 1 × 32-bit register (native GPU integer width) | 2 × 32-bit registers |

### Crucial C++ Rule: Usual Arithmetic Conversions & Precedence

* **Why we cast `(size_t)y * W + x` (and NOT `x` or `W`):** When a 64-bit `size_t` meets a 32-bit `int` in an operation, C++ automatically promotes the `int` to `size_t`.
  1. `(size_t)y` becomes 64-bit.
  2. `* W` promotes `W` to `size_t` → 64-bit multiplication.
  3. `+ x` promotes `x` to `size_t` → 64-bit addition.
* **The Trap:** Writing `size_t p = y * W + x;` (no cast on `y`) or `(size_t)x + y * W` evaluates `y * W` in **32-bit `int` first** (because `*` has higher precedence than `+`), overflowing *before* promoting to `size_t`. Always cast the **first operand of the multiplication**: `(size_t)y * W` and `(size_t)c * H * W`.
* **Performance Trade-off:** Because `preprocess` is **memory-bound** (waiting on VRAM rather than arithmetic), using `size_t` has virtually zero slowdown while preventing silent overflow bugs. (If you ever optimize a compute-bound kernel with `int`, guard it on the host with `TORCH_CHECK(img.numel() <= INT_MAX, ...)`.)

---

## 6. Input Validation: `TORCH_CHECK`

```cpp
TORCH_CHECK(img.is_cuda() && img.dtype() == torch::kUInt8 &&
            img.dim() == 3 && img.size(2) == 3, "need HxWx3 uint8 CUDA");
```

Because CUDA kernels operate on raw pointers without type or shape awareness, invalid inputs cause undefined memory reads or hard process crashes (segfaults). `TORCH_CHECK` acts as a defensive bouncer: if the condition is `false`, it immediately aborts and raises a clean Python `RuntimeError` with your custom message.

It enforces all 4 assumptions required by `pre_k`:

1. **`img.is_cuda()`**: Memory lives in GPU VRAM (passing a CPU pointer to a CUDA kernel crashes the GPU).
2. **`img.dtype() == torch::kUInt8`**: Elements are 1-byte unsigned integers matching `uint8_t*`.
3. **`img.dim() == 3`**: Tensor is 3D (`H, W, C`), not a 2D grayscale image or 4D batch.
4. **`img.size(2) == 3`**: Axis 2 has exactly 3 color channels (RGB).

---

## 7. `auto` Keyword & `.contiguous()` Method

```cpp
auto in = img.contiguous();
```

### The `auto` Keyword

* Instructs the C++ compiler to **deduce the variable's exact type at compile time** from the right-hand side (`torch::Tensor` here).
* **Not dynamic typing (unlike Python):** The type is strictly locked at compile time—assigning a different type later is a compile error.
* **Zero runtime overhead:** Compiles to the exact same machine code as writing `torch::Tensor in = img.contiguous();`.
* **Must be initialized:** `auto x;` without `= ...` fails to compile.

### The `.contiguous()` Method

* PyTorch ops like slicing (`img[:, ::2, :]`), flipping, or `.permute()` do not rearrange bytes in VRAM; they only modify tensor metadata called **strides**.
* Because our CUDA kernel indexes raw memory assuming densely packed row-major layout (`p * 3 + c`), a strided/non-contiguous tensor would silently scramble the image.
* **Behavior:**
  * If `img` is **already contiguous** → **zero-cost** (returns `img` directly without copying).
  * If `img` is **non-contiguous** → allocates a new packed GPU buffer and copies the elements into standard row-major order.

---

## 8. Allocating Output VRAM (`torch::empty`)

```cpp
int H = in.size(0), W = in.size(1);
auto out = torch::empty({3, H, W}, in.options().dtype(torch::kFloat32));
```

* **`{3, H, W}`**: Allocates the output tensor in planar `CHW` shape.
* **`torch::empty` vs. `torch::zeros`**: `torch::empty` reserves raw VRAM immediately without zero-initializing it. Since our kernel overwrites every single element of `out`, zeroing it first would waste an entire VRAM write pass.
* **`in.options().dtype(torch::kFloat32)`**: Copies all tensor options from `in`—most importantly its **exact GPU device** (e.g., `cuda:0` or `cuda:1`)—and overrides *only* the data type from `uint8` to `float32`.

---

## 9. Kernel Launch & `at::cuda::getCurrentCUDAStream()`

```cpp
pre_k<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
    in.data_ptr<uint8_t>(), out.data_ptr<float>(), H, W);
return out;
```

### The 4 Launch Configuration Parameters (`<<< ... >>>`)

1. **`grid`**: Number of thread blocks `(grid.x, grid.y)`.
2. **`block`**: Threads per block `(16, 16)`.
3. **`0` (Dynamic Shared Memory in Bytes)**:
   * Only used for **dynamic** shared memory (`extern __shared__ float smem[];`).
   * Keep this `0` when a kernel uses **no shared memory** (like `pre_k`) OR uses **static** shared memory (like `__shared__ float sh_A[32][32];`, whose size `nvcc` already allocates automatically—passing bytes for static shared memory wastes double the shared memory per block).
4. **`at::cuda::getCurrentCUDAStream()`**:
   * A **CUDA Stream** is an ordered queue (conveyor belt) of GPU operations. PyTorch executes GPU kernels asynchronously on its active stream.
   * Passing `at::cuda::getCurrentCUDAStream()` places `pre_k` onto **PyTorch's exact same stream**, guaranteeing:
     1. Any previous PyTorch op producing `img` completes *before* `pre_k` reads it.
     2. Any subsequent PyTorch op reading `out` waits until `pre_k` finishes.
   * Omitting this defaults to CUDA stream `0`, which can introduce subtle race conditions or break multi-stream pipelines.

### Kernel Arguments & Asynchronous Return

* **`.data_ptr<uint8_t>()` / `.data_ptr<float>()`**: Extracts the raw starting VRAM address from the high-level `torch::Tensor` wrapper so the low-level GPU kernel can index it.
* **Asynchronous `return out;`:** The CPU queues the kernel on the GPU and returns `out` to Python immediately without waiting. No `cudaDeviceSynchronize()` is needed because stream ordering keeps everything synchronized.

### Production Best Practices (Good to Remember)

* **Multi-GPU safety:** Add `const at::cuda::OptionalCUDAGuard device_guard(img.device());` (from `<c10/cuda/CUDAGuard.h>`) so launching on `cuda:1` doesn't accidentally use `cuda:0`'s stream.
* **Launch error checking:** Short-circuit empty tensors (`if (H == 0 || W == 0) return out;`) and call `C10_CUDA_KERNEL_LAUNCH_CHECK();` after launching to catch invalid launch configurations immediately.

---

## 10. Python Binding: `PYBIND11_MODULE`

```cpp
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("preprocess", &preprocess);
}
```

### Why Is There No `main()` Function?

* `int main()` is only for standalone executables (`.exe` / `./a.out`).
* This file compiles into a **shared library** (`.so` on Linux/macOS, `.pyd` on Windows) imported by Python. **Python itself has `main()`**; `PYBIND11_MODULE` is the entry point Python calls during `import`.

### Line-by-Line

* **`PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`**:
  * **`TORCH_EXTENSION_NAME`**: A macro automatically injected by `torch.utils.cpp_extension` to match the `name="..."` argument in Python. Hardcoding a mismatched name causes an `ImportError`.
  * **`m`**: The Python module object being constructed.
* **`m.def("preprocess", &preprocess);`**:
  * **`"preprocess"`**: The function name exposed in Python (`k.preprocess(img)`).
  * **`&preprocess`**: Function pointer to the C++ host function.
* **What happens on `k.preprocess(img)` in Python:**
  1. `pybind11` validates argument count and type (raising `TypeError` on mismatch).
  2. Unwraps Python's `torch.Tensor` into C++ `torch::Tensor` with **zero memory copying** (both point to the same VRAM).
  3. Executes C++ `preprocess()`, which launches `pre_k` on the GPU.
  4. Wraps the returned C++ `torch::Tensor` (`out`) back into a Python `torch.Tensor`.

---

## 11. Test & JIT Build Script: `tests/preprocess.py`

```python
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "preprocess.cu"
k = load(name="kern", sources=[str(KERNEL_PATH)], verbose=True)

img = torch.randint(0, 256, (640, 640, 3), dtype=torch.uint8, device="cuda")

ref = img.permute(2, 0, 1).float() / 255

assert torch.allclose(k.preprocess(img), ref)
print("preprocess OK")
```

### Line-by-Line Breakdown

1. **Imports (`Path`, `torch`, `load`)**:
   * `Path`: Cross-platform filesystem paths (handles `\` on Windows vs `/` on Linux/macOS).
   * `torch.utils.cpp_extension.load`: PyTorch's **Just-In-Time (JIT)** compiler that invokes `nvcc` + your C++ compiler (`cl.exe` / `g++`) and Ninja automatically without needing a `setup.py`.
2. **Robust File Path (`KERNEL_PATH`)**:
   * `__file__` → current script (`tests/preprocess.py`).
   * `.resolve()` → absolute path.
   * `.parent.parent` → steps up from `tests/` to the project root (`cuda-ops-bench/`).
   * `/ "kernels" / "preprocess.cu"` → points to the `.cu` file regardless of which working directory you run the command from. *(A plain relative path like `"kernels/preprocess.cu"` only works if run from the project root.)*
3. **JIT Compilation (`k = load(...)`)**:
   * `name="kern"`: Sets `TORCH_EXTENSION_NAME=kern` and names the compiled binary module.
   * `sources=[str(KERNEL_PATH)]`: List of source files to compile (`str()` converts `Path` to string).
   * `verbose=True`: Prints compiler commands and errors to the terminal.
   * Compiles on the first run and reuses the cached binary on subsequent runs unless `preprocess.cu` changes.
4. **Synthetic GPU Input (`torch.randint`)**:
   * Generates random integers in **`[0, 255]`** (upper bound `256` is exclusive) of shape `(640, 640, 3)`, type `uint8`, directly on `"cuda"`.
   * *Testing tip:* Also test non-multiples of 16 (e.g., `(637, 643, 3)`) to actively verify the `if (x >= W || y >= H) return;` bounds check.
5. **Ground-Truth Reference (`ref`)**:
   * `.permute(2, 0, 1)` creates a zero-copy view reordering axes `(H, W, C)` → `(C, H, W)`.
   * `.float()` casts `uint8` → `float32` and materializes the reordered `CHW` tensor in VRAM.
   * `/ 255` scales to `[0.0, 1.0]` (floating-point division because the tensor is already `float32`).
6. **Verification (`assert torch.allclose(...)`)**:
   * Compares your CUDA output against `ref` element-by-element within floating-point tolerance (`atol=1e-8`, `rtol=1e-5`) instead of strict `==`, accounting for minor GPU floating-point rounding differences.
   * Raises `AssertionError` if any pixel mismatches; otherwise prints `"preprocess OK"`.

---

## Complete Reference Code

### `kernels/preprocess.cu`

```cpp
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void pre_k(const uint8_t* in, float* out, int H, int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  size_t p = (size_t)y * W + x;
  for (int c = 0; c < 3; ++c)
    out[(size_t)c * H * W + p] = in[p * 3 + c] / 255.0f;
}

torch::Tensor preprocess(torch::Tensor img) {
  TORCH_CHECK(img.is_cuda() && img.dtype() == torch::kUInt8 &&
              img.dim() == 3 && img.size(2) == 3, "need HxWx3 uint8 CUDA");
  auto in = img.contiguous();
  int H = in.size(0), W = in.size(1);
  auto out = torch::empty({3, H, W}, in.options().dtype(torch::kFloat32));
  dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);
  pre_k<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      in.data_ptr<uint8_t>(), out.data_ptr<float>(), H, W);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("preprocess", &preprocess);
}
```

---

## 12. Verification (Colab GPU Execution)

![Preprocessing Kernel Verification](references/preprocess_test.png)

* **Correctness check:** Passed `assert torch.allclose(k.preprocess(img), ref)` on CUDA, printing `preprocess OK`.

---

## Benchmarks: Preprocessing

Compared against `img.permute(2, 0, 1).float() / 255.0`. Speedup is PyTorch time divided by custom kernel time, so above 1 means the custom kernel is faster.

```bash
python benchmarks/bench_preprocess.py
```

<!-- bench:preprocess:start --> GPU: Tesla T4 | PyTorch 2.14.1+cu130 | CUDA 13.0 | median of 100 runs

| Image (H×W) | Custom kernel (ms) | PyTorch (ms) | Speedup |
| --- | --- | --- | --- |
| 320×320 | 0.033 | 0.051 | 1.54× |
| 640×640 | 0.046 | 0.105 | 2.29× |
| 1080×1920 | 0.158 | 0.426 | 2.70× |
| 2160×3840 | 0.583 | 1.555 | 2.67× |
| <!-- bench:preprocess:end --> |  |  |  |

---

# Part 2: Tiled Matrix Multiplication

`kernels/matmul.cu` computes `C = A × B` for `float32` matrices:

$$
C_{ij} = \sum_{k=0}^{N_2 - 1} A_{ik} B_{kj}
$$

* **One thread per output element.** Each `32 × 32` block computes one `32 × 32` tile of `C`.
* **Shared memory tiling.** For each phase, the block loads one tile of `A` and one tile of `B` into shared memory. The 32 threads in a row then reuse the same values of `A`, which reduces global memory reads.
* **Synchronization.** The first `__syncthreads()` makes sure both tiles are loaded before use. The second stops the next phase from overwriting them too early.
* **Boundaries.** Out-of-range tile entries are filled with zero, so any matrix size works.

## Verification (Matrix Multiplication)

![Matrix Multiplication Kernel Verification](references/matmul_test.png)

* **Correctness check:** Verified against `torch.mm` via `python tests/matmul.py` on CUDA.

## Benchmarks: Matrix Multiplication

Compared against `torch.mm`, which uses NVIDIA's cuBLAS library.

```bash
python tests/matmul.py
python benchmarks/bench_matmul.py
```

<!-- bench:matmul:start --> GPU: Tesla T4 | PyTorch 2.14.1+cu130 | CUDA 13.0 | median of 100 runs

| Matrix size | Tiled kernel (ms) | torch.mm (ms) | Speedup |
| --- | --- | --- | --- |
| 256×256 | 0.095 | 0.055 | 0.59× |
| 512×512 | 0.518 | 0.111 | 0.21× |
| 1024×1024 | 2.389 | 0.453 | 0.19× |
| 2048×2048 | 19.705 | 4.741 | 0.24× |
| <!-- bench:matmul:end --> |  |  |  |

> The tiled kernel matches `torch.mm` within tolerance but is 1.7× to 5.3× slower on a Tesla T4. `torch.mm` uses cuBLAS, which is heavily optimized for this hardware. This kernel uses a single level of shared-memory tiling.