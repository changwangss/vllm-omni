# Experimental Triton Sage3 UE5M3

This launcher runs the existing offline text-to-video example with Triton
E2M1 / UE5M3 self-attention and cuDNN cross-attention. It quantizes Q, K, P
and V in groups of 16. The matmuls use BF16 Tensor Cores with FP32 accumulation.
The launcher overrides the Sage3 entry point in each worker and leaves the
default CLI path intact.

Use the SM120 SageAttention3 and cuDNN runtime in the Omni uv environment.
Run from the vLLM-Omni checkout:

```bash
uv run --no-sync python benchmarks/diffusion/triton_sage3_e5m3/run_sage3_e5m3.py \
  examples/offline_inference/text_to_video/text_to_video.py --help
```

Replace `--help` with the generation arguments. The runner sets the attention
roles, so omit `--diffusion-attention-config`.

[Wan2.2 experiment report and generation arguments](https://github.com/changwangss/wan22-sage3-attention)
