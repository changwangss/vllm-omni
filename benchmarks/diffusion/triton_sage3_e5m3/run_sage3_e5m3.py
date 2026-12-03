"""Run the vLLM-Omni text-to-video example with Triton UE5M3 self-attention."""

import importlib.util
from pathlib import Path
import sys

from vllm_omni.entrypoints.omni import Omni

import sageattn3
from sage3_e5m3 import sageattn3_e5m3

# Omni uses multiprocessing spawn. Workers also need this override at import time.
sageattn3.sageattn3_blackwell = sageattn3_e5m3
print("SAGE_ATTN_3 override: Triton E2M1/UE5M3 with BF16 matmuls", flush=True)


def make_omni(**kwargs):
    config = {
        "default": {"backend": "CUDNN_ATTN"},
        "per_role": {"self": {"backend": "SAGE_ATTN_3"}},
    }
    return Omni(**kwargs, diffusion_attention_config=config)


def main():
    example_path = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("wan_t2v_example", example_path)
    example = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = example
    spec.loader.exec_module(example)
    example.Omni = make_omni
    sys.argv = [str(example_path), *sys.argv[2:]]
    example.main()


if __name__ == "__main__":
    main()
