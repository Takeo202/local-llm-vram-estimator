# local-llm-vram-estimator

Lightweight, zero-dependency Python utility to estimate GPU VRAM and system RAM requirements for running local quantized LLMs (Ollama, llama.cpp, GGUF) across parameter sizes, quantization levels, and context lengths.

> **Prefer an interactive browser calculator with GPU presets & instant sizing?**  
> Try the full visual tool with hardware profiles, KV-cache sizing, and model recommendations on **[AIANDIA Local AI Hardware & VRAM Calculator](https://www.aiandia.com/en/applications/calculateur-vram-ia-locale/)**.

## Features

- Estimates model weight footprint from parameter count (in billions) and quantization bit-width (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `FP16`).
- Adds overhead for KV cache (context window size) and runtime buffers.
- Checks whether a model fits inside available GPU VRAM or requires CPU/RAM offloading.
- Zero external dependencies (standard Python library only).

## Quick Start

    from vram_estimator import estimate_vram_gb, check_gpu_fit

    # Example: 7B model quantized in Q4_K_M with an 8,192-token context window
    needed_gb = estimate_vram_gb(params_b=7.0, quant="Q4_K_M", context_tokens=8192)
    status = check_gpu_fit(params_b=7.0, available_vram_gb=8.0, quant="Q4_K_M", context_tokens=8192)

    print("Estimated memory required (GB):", needed_gb)
    print("Hardware check:", status)

## Full Web Utility & More AI Tools

- **Interactive Local AI Hardware & VRAM Calculator:** https://www.aiandia.com/en/applications/calculateur-vram-ia-locale/
- **AIANDIA Web Utilities & Research:** https://www.aiandia.com/en/

## License

MIT License — This standalone CLI/library snippet is open-source. The full web application and user interface remain proprietary to AIANDIA.
