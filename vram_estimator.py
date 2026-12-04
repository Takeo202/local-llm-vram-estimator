"""
Lightweight GPU VRAM / system RAM estimator for local Ollama and GGUF models.
Full interactive browser version: https://www.aiandia.com/en/applications/calculateur-vram-ia-locale/
"""

from typing import Dict

# Approximate bytes per parameter including quantization metadata
BYTES_PER_PARAM: Dict[str, float] = {
    "Q2_K": 0.35,
    "Q3_K_M": 0.45,
    "Q4_0": 0.55,
    "Q4_K_M": 0.60,
    "Q5_K_M": 0.70,
    "Q6_K": 0.80,
    "Q8_0": 1.05,
    "FP16": 2.00,
}


def estimate_vram_gb(
    params_b: float,
    quant: str = "Q4_K_M",
    context_tokens: int = 4096,
    runtime_overhead_gb: float = 0.8,
) -> float:
    """Estimate total memory footprint (in GB) for weights, KV cache, and runtime."""
    if params_b <= 0:
        raise ValueError("params_b must be greater than 0")

    q_key = quant.upper().strip()
    bpp = BYTES_PER_PARAM.get(q_key, 0.60)

    weights_gb = params_b * bpp
    # Approximate KV cache scaling with parameter size and context window
    kv_cache_gb = (params_b / 7.0) * (context_tokens / 4096.0) * 0.50

    total = weights_gb + kv_cache_gb + max(0.0, runtime_overhead_gb)
    return round(total, 2)


def check_gpu_fit(
    params_b: float,
    available_vram_gb: float,
    quant: str = "Q4_K_M",
    context_tokens: int = 4096,
) -> Dict[str, float | bool | str]:
    """Evaluate whether the model fits entirely in GPU VRAM or needs RAM offload."""
    required = estimate_vram_gb(params_b=params_b, quant=quant, context_tokens=context_tokens)
    margin = round(available_vram_gb - required, 2)

    if margin >= 0:
        mode = "full_gpu"
    elif available_vram_gb >= required * 0.5:
        mode = "partial_gpu_ram_offload"
    else:
        mode = "cpu_ram_primary"

    return {
        "fits_vram": margin >= 0,
        "required_gb": required,
        "available_vram_gb": available_vram_gb,
        "margin_gb": margin,
        "execution_mode": mode,
    }


if __name__ == "__main__":
    print("7B Q4_K_M (8k ctx):", check_gpu_fit(7.0, available_vram_gb=8.0, quant="Q4_K_M", context_tokens=8192))
    print("14B Q4_K_M (8k ctx):", check_gpu_fit(14.0, available_vram_gb=12.0, quant="Q4_K_M", context_tokens=8192))
