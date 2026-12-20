# Results on Tesla T4 (fp16)

Effective bandwidth = (bytes read once + bytes written once) / time.

Environment: Google Colab, Tesla T4 (compute capability 7.5), torch 2.14.1+cu130, triton 3.8.0.
Tests: 22 passed (`python -m pytest -q tests`). Timing: `triton.testing.do_bench(warmup=25, rep=100)`.

## bias_gelu

| shape | pytorch_unfused ms (GB/s) | torch_compile ms (GB/s) | triton_fused ms (GB/s) |
|---|---|---|---|
| 1024x4096 | 0.188 (89) | 0.075 (224) | 0.074 (228) |
| 4096x4096 | 0.695 (97) | 0.278 (241) | 0.290 (231) |
| 16384x4096 | 2.420 (111) | 1.088 (247) | 1.138 (236) |
| 65536x4096 | 9.841 (109) | 4.527 (237) | 4.485 (239) |

## softmax

| shape | pytorch_naive_5ops ms (GB/s) | torch_softmax ms (GB/s) | torch_compile ms (GB/s) | triton_fused ms (GB/s) |
|---|---|---|---|---|
| 8192x512 | 0.333 (50) | 0.081 (206) | 0.077 (217) | 0.073 (230) |
| 8192x1024 | 0.633 (53) | 0.160 (210) | 0.147 (228) | 0.147 (228) |
| 8192x2048 | 1.226 (55) | 0.328 (205) | 0.295 (227) | 0.292 (230) |
| 8192x4096 | 2.445 (55) | 0.821 (163) | 0.657 (204) | 0.583 (230) |
| 8192x8192 | 5.110 (53) | 1.508 (178) | 2.208 (122) | 1.163 (231) |
