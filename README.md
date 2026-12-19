# Ukrainian grammatical error correction

Qwen3.5-4B and Mamay LoRA fine-tuning using local Ollama GGUF models. Base weights remain frozen; adapters are saved separately. 

## Environment

Tested on Windows, Python 3.14.0, an NVIDIA GPU with 8 GiB VRAM, and Ollama 0.40.24. `native_gec.py` expects Ollama's `llama-server.exe` under `%LOCALAPPDATA%\Programs\Ollama\lib\ollama`, including its `cuda_v13` backend and a compatible NVIDIA driver.

Installed Python versions:

```text
torch==2.11.0+cu126
transformers==5.18.0
unsloth==2026.12.9
unsloth_zoo==2026.12.7
peft==0.22.0
bitsandbytes==0.50.2
gguf==0.19.0
tokenizers==0.23.3
accelerate==1.16.0
safetensors==0.8.0
jinja2==3.1.6
ipykernel==7.0.1
```

Use the CUDA 12.6 PyTorch build and a Windows-compatible Unsloth installation.

## Required files

- Notebooks, `native_gec.py`, and `data/test.csv`; training also requires `data/train.csv`.
- For training and adapter export, the llama.cpp converter and its supporting modules. Include the checkout without `.git`, retaining its license, or recreate it:

```powershell
git clone https://github.com/ggml-org/llama.cpp.git tools/llama.cpp
git -C tools/llama.cpp checkout 08c00f2becc85024ef5cb4d705e402bf9a65b0a0
```

## Models

With Ollama running:

```powershell
ollama pull qwen3.5:4b
ollama pull hf.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0-GGUF:Q4_K_M
```

Both models use Q4_K_M. Exact GGUF SHA256 values:

```text
Qwen:  a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50
Mamay: 82ca9f82e62d1449987016838f2470d467e02fe23b36e84b5e245a08f345d4a3
```

An offline archive also needs these model files and the runtime dependencies. `qwen_lora.ipynb` is the separate Hugging Face/NF4 reference and downloads its pinned checkpoint.

## Inference only

Run `qwen35_inference.ipynb` with `native_gec.py` in the same directory. It downloads the winning adapter from [Hugging Face](https://huggingface.co/ArtemDziuba/qwen35-ukrainian-gec-adapter) into `qwen35_adapter/`. Install the Qwen base model with `ollama pull qwen3.5:4b`, then run all cells.

Input: `data/test.csv` (`id`, `source`). Output: `submissions/qwen35_hf_submission.csv` (`id`, `correction`), overwritten on rerun. Requires the Windows/Ollama CUDA runtime above, `transformers`, and `huggingface_hub`; Unsloth and the converter are unnecessary for inference.

## Reproduce the best result

Open `qwen35_11_no_limit_5epochs.ipynb` from the project directory using the configured Python kernel. Run training and validation cells in order. Training uses all 1,276 training pairs and keeps the same 142 validation documents.

The winning model is epoch 2 (`checkpoint-320`) from the five-epoch cosine schedule, with rank 16, alpha 32, LR `1e-4`, and WD `0.01`. Test F1: **0.58834**. 
