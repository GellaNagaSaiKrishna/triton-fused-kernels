# Fused GPU Kernels in Triton

Two small Triton kernels that show **operator fusion**: turning several memory-bound
PyTorch ops into one GPU kernel, benchmarked against eager PyTorch and `torch.compile`.

| Kernel | Unfused PyTorch | Fused Triton |
|---|---|---|
| **Bias + GELU** (`y = gelu(x + b)`) | 2 kernels, 4 passes over memory (intermediate tensor written then re-read) | 1 kernel, 2 passes (read `x`, write `y`) |
| **Row softmax** | 5 kernels (max, subtract, exp, sum, divide) | 1 kernel: each row stays in on-chip memory |

## Why fusion helps

Both ops do very little arithmetic per byte, so they are **memory-bound**: run time is set by
how many bytes move between GPU memory (HBM/GDDR) and the cores, not by FLOPs. Every extra
kernel writes an intermediate tensor and reads it back. Fusing removes those round trips, so
the right metric is **effective bandwidth** (GB/s) compared with the GPU's peak bandwidth.

- **Bias + GELU:** each Triton program handles a `BLOCK_SIZE` slice, adds the bias
  (broadcast over columns) and applies tanh-GELU in fp32 registers, written as
  `t * sigmoid(2*sqrt(2/pi)*(t + 0.044715 t^3))`.
- **Softmax:** one program per row; the row is loaded once (padded to a power of two,
  masked lanes set to `-inf`), max-subtracted for numerical stability, exponentiated,
  normalised and stored. Strided (non-contiguous) rows are supported.

## Layout

```
kernels/bias_gelu.py   fused bias + GELU kernel and PyTorch reference
kernels/softmax.py     fused row softmax kernel and naive 5-op reference
tests/test_kernels.py  correctness tests (fp32, plus fp16 on GPU; stability, strides)
bench.py               benchmark vs eager PyTorch and torch.compile -> results/
colab_benchmark.ipynb  run tests + benchmark on a free Colab T4 GPU
```

## Run

**On a CUDA GPU** (e.g. Google Colab, Runtime → T4 GPU):
```bash
pip install -r requirements.txt
pytest -q tests
python bench.py          # writes results/results.csv and results/RESULTS.md
```

**Without a GPU** the kernels still run, through Triton's CPU interpreter (correctness only, not speed):
```bash
TRITON_INTERPRET=1 pytest -q tests
```

## Results

Tesla T4 (Google Colab), fp16, torch 2.14.1, triton 3.8.0; all 22 correctness tests pass.
Largest shape of each op (all shapes in [results/RESULTS.md](results/RESULTS.md)):

| Op (shape) | Baseline | torch.softmax | torch.compile | **Triton fused** |
|---|---|---|---|---|
| Bias + GELU (65536x4096) | 9.84 ms, 109 GB/s (unfused eager) | n/a | 4.53 ms, 237 GB/s | **4.49 ms, 239 GB/s** |
| Softmax (8192x8192) | 5.11 ms, 53 GB/s (naive 5 ops) | 1.51 ms, 178 GB/s | 2.21 ms, 122 GB/s | **1.16 ms, 231 GB/s** |

- **Bias + GELU:** 2.2x faster than unfused eager PyTorch, in line with halving the memory passes (4 to 2).
  On par with `torch.compile`, which performs the same fusion automatically (within a few percent, varying run to run).
- **Softmax:** 4.4x faster than the naive 5-op version and 1.3x faster than `torch.softmax` at 8192 columns.
  The fused kernel holds ~230 GB/s at every width tested (512 to 8192), while `torch.softmax` and
  `torch.compile` drop at wide rows.
- The T4's peak memory bandwidth is roughly 320 GB/s, so the fused kernels reach about 72-75% of peak.

Reproduce: open `colab_benchmark.ipynb` in Colab with a T4 runtime and run all cells.

## What I learned / next steps

- Fusion only pays off for memory-bound chains; compute-bound ops (matmul) need tiling instead.
- `torch.compile` (TorchInductor) generates Triton kernels like these automatically. Comparing
  against it shows how close a hand-written kernel gets to the compiler.
- Next: LayerNorm forward/backward, online softmax (rows longer than one block), autotuning
  `BLOCK_SIZE` / `num_warps` with `triton.autotune`.
