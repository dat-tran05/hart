# HART for Apple Silicon

This fork of [MIT HAN Lab&#39;s HART](https://github.com/mit-han-lab/hart)
explores inference support and optimizations for Apple Silicon Macs
as part of MIT 6.5940.

Our goals are to:

- Enable image generation on Apple Silicon using PyTorch MPS.
- Optimize inference latency and memory usage.
- Evaluate image quality and runtime performance against a baseline.

For Mac inference, follow the [Apple Silicon setup](evaluation/README.md#mac-setup). Run compression, runtime ablations and paired dataset evaluations with [python -m evaluation.evaluate](evaluation/README.md#run-an-experiment). The original installation instructions below target NVIDIA CUDA.

The original HART paper, implementation, and pretrained models are
credited to the authors listed below.

# HART: Efficient Visual Generation with Hybrid Autoregressive Transformer

\[[Paper](https://arxiv.org/abs/2410.10812)\] \[[Demo](https://hart.mit.edu)\] \[[Project](https://hanlab.mit.edu/projects/hart)\]

![teaser_Page1](assets/teaser.jpg)

## News

- \[2024/10\] 🔥 We open source the inference code and [Gradio demo](https://hart.mit.edu) for HART!

## Abstract

We introduce Hybrid Autoregressive Transformer (HART), an autoregressive (AR) visual generation model capable of directly generating 1024x1024 images, rivaling diffusion models in image generation quality. Existing AR models face limitations due to the poor image reconstruction quality of their discrete tokenizers and the prohibitive training costs associated with generating 1024px images. To address these challenges, we present the hybrid tokenizer, which decomposes the continuous latents from the autoencoder into two components: discrete tokens representing the big picture and continuous tokens representing the residual components that cannot be represented by the discrete tokens. The discrete component is modeled by a scalable-resolution discrete AR model, while the continuous component is learned with a lightweight residual diffusion module with only 37M parameters. Compared with the discrete-only VAR tokenizer, our hybrid approach improves reconstruction FID from **2.11** to **0.30** on MJHQ-30K, leading to a **31%** generation FID improvement from **7.85** to **5.38**. HART also outperforms state-of-the-art diffusion models in both FID and CLIP score, with **4.5-7.7x** higher throughput and **6.9-13.4x** lower MACs.

## Setup

Download the repo:

```bash
git clone https://github.com/mit-han-lab/hart
cd hart
conda create -n hart python=3.10
conda activate hart
conda install -c nvidia cuda-toolkit -y
pip install -e .
cd hart/kernels && python setup.py install
```

Download Qwen2-VL-1.5B-Instruct

```bash
git clone https://huggingface.co/mit-han-lab/Qwen2-VL-1.5B-Instruct
```

Download HART tokenizer and models

```bash
git clone https://huggingface.co/mit-han-lab/hart-0.7b-1024px
```

Download the safety check model:

```bash
git clone https://huggingface.co/google/shieldgemma-2b
```

Note: We use ShieldGemma-2B from Google DeepMind to filter out unsafe prompts in our demo. We strongly recommend using it if you are distributing our demo publicly.

## Usage

### Generate an image

Run from the repository root. Both launchers detect the device automatically. Use
`--device cuda` or `--device mps` to select it explicitly. Point the HART model
path at the checkpoint's `llm` subdirectory.

```bash
python sample.py --prompt "a little baby panda wearing overall" --seed 758770 --output panda.png
```

Repeat `--prompt` to generate a batch. With `--output`, each image gets a
numbered filename. Use `--sample_folder_dir samples` to save a grid and
`prompt.txt`, or add `--store_separately` for individual images. CUDA sampling
uses EMA, smoothing, FP16 autocast, and ShieldGemma by default. Set
`--shield-model-path` to your downloaded ShieldGemma checkpoint. The Mac sampler
defaults to FP16 weights and autocast with non-EMA weights and smoothing off.

### Interactive demo

The local demo loads the models once, generates a warmup image, and accepts
successive prompts at `http://127.0.0.1:7860`. From a configured checkout:

```bash
python app.py                                        # Dense baseline
python app.py --optimized                            # Dense weights, optimized Metal runtime
python app.py --optimized --w4a16 --reduced-sampling  # Presentation demo
```

The same three switches work independently in `sample.py` and dataset evaluation.

| Switch | Effect on Apple Silicon |
| --- | --- |
| `--optimized` | Enables the Metal runtime optimizations, including fused rotary and RMSNorm. |
| `--w4a16` | Applies simulated W4 quantization to HART and Qwen for FP16 inference. The VAE uses dense weights. |
| `--reduced-sampling` | Uses four diffusion steps, drops the unconditional branch on the last three grids and diffusion head, and skips blocks 19, 20, 21, and 23 starting at the 36×36 grid. |

```bash
python sample.py --optimized --w4a16 --reduced-sampling \
  --prompt "a little baby panda wearing overall" --seed 758770 --output panda.png
python -m evaluation.evaluate --optimized --w4a16 --reduced-sampling \
  --output-dir evaluation-results/presentation-dev20
```

**One-time model setup.** A checkpoint is a model's saved weights and configuration.
Place the downloaded HART and Qwen folders under `checkpoints/`, or set
`HART_MODELS_DIR` to a shared folder. An explicit `--models-dir` takes priority.
The expected layout is:

```text
checkpoints/
  hart-0.7b-1024px/{llm,tokenizer}/
  Qwen2-VL-1.5B-Instruct/
  calibration/calib20.pt
```

W4A16 uses HART activation statistics from `calibration/calib20.pt`. Copy or link
your existing calibration file there once. Qwen uses the included calibration prompts
during startup. Dense runs require only the models. Individual paths can still be
set with `--model-path`, `--text-model-path`, and `--calibration`.
See [Mac setup and calibration](evaluation/README.md) for first-time setup.

The recipe sampler processes multiple prompts one at a time using the supplied seed.
The local demo defaults to seed 758770 and CFG 4.5. The original Mac launchers,
`--checkpoints`, and `--preset fast-small --optimized` remain available.

For the Gradio interface with ShieldGemma screening, seed and guidance controls,
and a share link, use the hosted mode. Hugging Face Spaces selects it automatically.

```bash
python app.py --hosted --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --shield-model-path /path/to/shieldgemma-2b
```

### Latency Benchmarking

Please use the following prompt to perform latency benchmarking:

```bash
python latency_profile.py --model_path /path/to/model \
   --text_model_path /path/to/Qwen2
```

## Acknowledgements

Our codebase is inspired by amazing open source research projects such as [VAR](https://github.com/FoundationVision/VAR) and [MAR](https://github.com/LTH14/mar). The authors would like to thank Tianhong Li from MIT, Lijun Yu from Google DeepMind, Kaiwen Zha from MIT and Yunhao Fang from UCSD for helpful discussions; and Paul Palei, Mike Hobbs, Chris Hill, Michel Erb from MIT for setting up the online demo and maintaining the server.

## Citation

```bibtex
@article{tang2024hart,
  title={HART: Efficient Visual Generation with Hybrid Autoregressive Transformer},
  author={Tang, Haotian and Wu, Yecheng and Yang, Shang and Xie, Enze and Chen, Junsong and Chen, Junyu and Zhang, Zhuoyang and Cai, Han and Lu, Yao and Han, Song},
  journal={arXiv preprint},
  year={2024}
}
```
