# oneGPU

Run large AI models on the GPUs you already own.

---

## The problem

The best AI models — the ones that actually feel intelligent — are too big to run locally. A 70 billion parameter model needs around 40 GB of GPU memory. A typical gaming PC has 8–12 GB. So most people are stuck using cloud APIs, paying per token, and sending their data to someone else's server.

**oneGPU changes that.**

---

## What oneGPU does

oneGPU is a GPU inference engine that lets you run large AI models directly on your own hardware — with no cloud, no subscription, no data leaving your machine.

The free Community edition gives you a full, production-ready inference engine for any single GPU. If you have more than one GPU, the Pro and Enterprise editions let you combine them into a single pool of memory — so a model that doesn't fit on one card can run across two or four.

---

## The big idea: your GPUs as one

Imagine you have two graphics cards — say an RTX 3060 (12 GB) and an RTX 3090 (24 GB). Together that's 36 GB of GPU memory. With normal software, you can only use one at a time. With oneGPU Pro, they appear as a single 36 GB device.

That means:

- A **70B model** that normally requires an expensive A100 server can run on two consumer GPUs sitting in your PC
- Both GPUs work on **every single token** — not taking turns, but genuinely cooperating in parallel
- The model doesn't know or care how many GPUs are underneath — it just sees one big, fast device

This is the same technique used inside the world's largest AI data centers (it's called tensor parallelism), now available for home hardware.

---

## Editions

### Community — Free, MIT Licensed

Everything you need to run quantized LLMs on a single GPU.

- Load any GGUF model from llama.cpp (Llama 3, Mistral, Phi, Qwen, and more)
- All major quantization formats: Q4_K_M, Q6_K, Q8_0, and more
- CUDA graph acceleration for fast token generation
- Pre-allocated KV cache — no stuttering mid-conversation
- Benchmark tool included

```bash
pip install onegpu
```

```python
from onegpu.engine import LlamaEngine
import torch

engine = LlamaEngine.from_pretrained(
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    device_id=0,
    quantized=True,
)
tokens = engine.generate(prompt, max_new_tokens=200)
```

---

### Pro — Two GPUs, One Model

For enthusiasts and researchers who want to run bigger models than any single GPU can hold.

- **Combine 2 GPUs into one logical device** — unified VRAM pool
- **Tensor-parallel inference** — both GPUs actively compute every token, not just store weights
- Near-linear speedup: 2 GPUs reading half the weights each = faster generation
- One-line migration from Community — nothing else changes in your code

```python
# Before (Community)
engine = LlamaEngine.from_pretrained("model.gguf", device_id=0, quantized=True)

# After (Pro) — same model, twice the memory, both GPUs working
from onegpu import VirtualDevice
vd = VirtualDevice(device_ids=[0, 1])
engine = LlamaEngine.from_pretrained_parallel("model.gguf", virtual_device=vd)
```

**Contact us for pricing →** open an issue tagged `pro` or email the maintainer.

---

### Enterprise — Unlimited GPUs, Production Ready

For teams and businesses running serious AI workloads on-premise.

- **Unlimited GPU count** — span 4, 8, or more GPUs as one device
- **NCCL collective operations** — the same communication layer used in professional AI clusters
- **Custom op registration** — plug in your own CUDA kernels without modifying the engine
- **Topology-aware placement** — NVLink paths used automatically when available
- **Failure and degradation handling** — GPU goes down mid-inference, the engine recovers
- **Offline license** — cryptographically signed, no phone-home, air-gap capable
- **Slack support with 4-hour SLA**

**Contact us for pricing →** open an issue tagged `enterprise` or email the maintainer.

---

## Why not just use Ollama or llama.cpp?

Those are great tools for single-GPU use. oneGPU's community edition is comparable. The difference shows up when you have more than one GPU:

| | llama.cpp / Ollama | oneGPU Pro/Enterprise |
|---|---|---|
| Multi-GPU support | Limited, pipeline only | Full tensor parallelism |
| Both GPUs compute per token | No | Yes |
| Unified VRAM pool | No | Yes |
| Consumer PCIe GPUs | Works | Works, optimized |

Pipeline parallelism (what llama.cpp does) means GPU 0 runs layers 1–16, then GPU 1 runs layers 17–32. At any moment, only one GPU is working. Tensor parallelism (what oneGPU does) means every GPU works on every layer simultaneously. For generation speed, that's the difference between paying for two GPUs and actually getting two GPUs worth of performance.

---

## Supported hardware

- Any NVIDIA GPU with CUDA support (GTX 10 series and newer)
- Consumer cards: RTX 3060, 3080, 3090, 4070, 4080, 4090, and all equivalents
- No NVLink required — standard PCIe connections work (NVLink is faster when available)
- Windows and Linux

---

## Supported models

Any model in GGUF format from llama.cpp. This includes:

- Meta Llama 3, 3.1, 3.2, 3.3
- Mistral, Mixtral
- Microsoft Phi-3, Phi-4
- Qwen 2, 2.5
- Google Gemma 2
- DeepSeek
- And any other model the llama.cpp community has converted

---

## Install

```bash
pip install -e .
```

Requires Python >= 3.8 and PyTorch >= 2.0 with CUDA.

## Tests

```bash
pytest onegpu/tests/ -v
```

## License

**Community edition (this repository): MIT** — free forever, use it however you want.

**Pro and Enterprise editions**: Commercial license. The multi-GPU VirtualDevice SDK is closed-source. Contact us to purchase or request an evaluation license.

---

*Built for people who believe their hardware should work for them.*
