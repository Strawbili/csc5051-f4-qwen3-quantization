# Qwen3-4B quantization experiments

CSC5051 Natural Language Processing, Fall 2026, Track F4. This repository contains the 128K RULER KV-cache runner, the HQQ and fused Triton INT8 paths, and the aggregate data and plotting code used in the report. On the recorded A800 run, Triton INT8 used 29.53 GiB of peak allocated memory versus 45.37 GiB for BF16 caching. Mean generation time fell from 120.42 to 78.80 seconds per batch versus the original INT8 path, with identical token sequences on all 120 prompts.

`data/results.json` contains the aggregate results of the earlier ZW810E and A100 weight-quantization experiments. This snapshot covers rerunning the 128K KV-cache experiment and regenerating report plots from the recorded results.

## Rebuild the report figures

```sh
python -m pip install 'matplotlib>=3.10,<3.11' numpy
python data/plots.py
```

This reads the recorded JSON and CSV and writes Figures 2, 3 and 5 to `figures/`. The original aggregate measurements remain in `data/`.

## Run the 128K RULER experiment

Use a Linux environment with one visible NVIDIA A800-SXM4 80GB GPU. The recorded run used PyTorch `2.11.0+cu126`, FlashAttention `2.8.3.post1`, Transformers `5.12.1`, Triton `3.6.0` and HQQ `0.2.8.post2`. Install PyTorch and FlashAttention builds compatible with the host's CUDA stack before installing the project dependencies. The remaining entries in `requirements.txt` are support dependencies.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab
```

Set `WEIGHTS` to the local directory for the [Qwen3-4B BF16 checkpoint](https://huggingface.co/Qwen/Qwen3-4B). The directory needs the model weights, config and tokenizer. Prepare the four tasks from the [pinned NVIDIA RULER generator](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a).

```sh
WEIGHTS=/absolute/path/to/Qwen3-4B
git clone https://github.com/NVIDIA/RULER.git vendor/RULER
git -C vendor/RULER checkout --detach db43f92ff634bbce1c33d1fb15858aec4bba509a
python kv_cache/prepare_corpus.py vendor/RULER/scripts/data/synthetic/json
python kv_cache/build_samples.py --source vendor/RULER --weights "$WEIGHTS" --out inputs/128k
DATASET=inputs/128k/ruler128k.jsonl
python kv_cache/formal.py --dataset "$DATASET" --verify-only
```

The generator uses seed 44 and produces 30 samples for each of the four tasks. To match the reported run, confirm that the verified input hash is `4222c97f3dcafce17db44adf29552d8d53c9bc461f37879fdbea545d90cc39f5`. Essay sources are fetched at preparation time. A different hash identifies a different input set. The generated manifest records the corpus and tokenizer hashes.

All four conditions use the same BF16 weights, batch size two, 8,192-token prefill chunks, 4× YaRN and up to 128 greedy output tokens. Run from the repository root with a fresh output directory for each condition.

```sh
export CUDA_VISIBLE_DEVICES=0
python kv_cache/formal.py --dataset "$DATASET" --weights "$WEIGHTS" --bits 16 --out runs/bf16
python kv_cache/formal.py --dataset "$DATASET" --weights "$WEIGHTS" --bits 8 --out runs/int8
python kv_cache/formal.py --dataset "$DATASET" --weights "$WEIGHTS" --bits 4 --out runs/int4
python kv_cache/triton_int8.py --dataset "$DATASET" --weights "$WEIGHTS" --out runs/int8-triton --reference runs/int8
```

Each run writes `summary.json`, per-batch timing and memory in `batches.jsonl`, and token IDs and scores in `predictions.jsonl`. The Triton run also writes `comparison.json` with paired timings and exact token-sequence agreement against the original INT8 run. Use `python kv_cache/triton_int8.py --kernel-only` to run the CUDA kernel check in isolation.
