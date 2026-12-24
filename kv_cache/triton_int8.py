"""Fused reconstruction of unsigned HQQ INT8 blocks for FlashAttention-2."""
import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache

import block_cache
import formal


@triton.jit(do_not_specialize=["output_tokens"])
def restore_blocks(blocks, output, output_tokens, HEAD_ROWS: tl.constexpr,
                   HEAD_DIM: tl.constexpr, TILE: tl.constexpr, META_FP16: tl.constexpr):
    metadata_dtype: tl.constexpr = tl.float16 if META_FP16 else tl.bfloat16
    field = blocks + 5 * tl.program_id(1)
    data = tl.load(field).to(tl.pointer_type(tl.uint8))
    zero = tl.load(field + 1).to(tl.pointer_type(metadata_dtype))
    scale = tl.load(field + 2).to(tl.pointer_type(metadata_dtype))
    block_width = tl.load(field + 3).to(tl.int32) * HEAD_DIM
    start = tl.load(field + 4).to(tl.int32) * HEAD_DIM

    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = index < HEAD_ROWS * block_width
    q = tl.load(data + index, mask=valid, other=0).to(tl.float32)
    offset = tl.load(zero + index // 64, mask=valid, other=0).to(tl.float32)
    factor = tl.load(scale + index // 64, mask=valid, other=0).to(tl.float32)
    centered = q - offset
    # Mixed BF16/FP16 promotes to FP32 in PyTorch. With BF16 metadata the subtraction rounds to BF16.
    if not META_FP16:
        centered = tl.cast(centered, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    decoded = tl.cast(centered * factor, tl.bfloat16, fp_downcast_rounding="rtne")
    output_index = (index // block_width * (output_tokens * HEAD_DIM)
                    + start + index % block_width)
    tl.store(output + output_index, decoded, mask=valid)


class TritonInt8Layer(block_cache.BlockwiseHQQ):
    def __init__(self, residual_length):
        super().__init__(8, residual_length)
        self._descriptors = {}

    def _describe(self, encoded, current):
        entries = []
        prefix_tokens = 0
        max_elements = 0
        metadata_dtype = encoded[0][1]["scale"].dtype
        for packed, meta in encoded:
            scale, zero = meta["scale"], meta["zero"]
            shape = tuple(meta["shape"])
            elements = packed.numel()
            if (meta["packing"] != "8bit_u8" or meta["axis"] != 1 or meta["group_size"] != 64
                    or meta.get("view_as_float", False)
                    or packed.dtype != torch.uint8
                    or metadata_dtype not in (torch.float16, torch.bfloat16)
                    or scale.dtype != metadata_dtype or zero.dtype != metadata_dtype
                    or scale.numel() * 64 != elements or zero.numel() != scale.numel()
                    or scale.shape != (elements // 64, 1) or zero.shape != scale.shape
                    or tuple(packed.shape) != (elements // 64, 64)
                    or shape[:-2] != current.shape[:-2] or shape[-1] != current.shape[-1]
                    or any(x.device != current.device or not x.is_contiguous()
                           for x in (packed, zero, scale))):
                raise RuntimeError("Unexpected HQQ INT8 block layout")
            entries.append((packed.data_ptr(), zero.data_ptr(), scale.data_ptr(), shape[-2], prefix_tokens))
            prefix_tokens += shape[-2]
            max_elements = max(max_elements, elements)
        host_table = torch.tensor(entries, dtype=torch.int64, pin_memory=True)
        table = host_table.to(current.device, non_blocking=True)
        return len(encoded), prefix_tokens, max_elements, table, metadata_dtype == torch.float16

    def _assemble(self, encoded, current):
        if not encoded:
            return current
        if current.ndim != 4 or not current.is_cuda or current.dtype != torch.bfloat16:
            raise RuntimeError("Triton INT8 reconstruction requires a four-dimensional CUDA BF16 K/V tensor")
        cached = self._descriptors.get(id(encoded))
        if cached is None or cached[0] != len(encoded):
            cached = self._describe(encoded, current)
            self._descriptors[id(encoded)] = cached
        count, prefix, max_elements, table, meta_fp16 = cached
        batch, heads, live_tokens, head_dim = current.shape
        tokens = prefix + live_tokens
        output = torch.empty((batch, heads, tokens, head_dim), device=current.device, dtype=current.dtype)
        tile = 1024
        restore_blocks[(triton.cdiv(max_elements, tile), count)](
            table, output, tokens, batch * heads, head_dim, tile, meta_fp16, enable_fp_fusion=False,
        )
        output[..., prefix:, :].copy_(current)
        return output


def fused_cache(config, bits, residual_length):
    if bits != 8:
        raise ValueError("The Triton cache implementation is only available for INT8")
    return Cache(layers=[TritonInt8Layer(residual_length)
                         for _ in range(config.get_text_config().num_hidden_layers)])


@torch.inference_mode()
def verify_kernel():
    reference = block_cache.BlockwiseHQQ(8, 128)
    optimized = TritonInt8Layer(128)
    rng = torch.Generator(device="cuda").manual_seed(44)

    def states(tokens):
        return torch.randn((2, 8, tokens, 128), dtype=torch.bfloat16, device="cuda", generator=rng)

    for lengths in ([127, 255, 511], [8064] + [8192] * 14 + [8081]):
        encoded = [reference._pack(states(length), 1) for length in lengths]
        optimized._descriptors.clear()
        live = states(129)
        expected = reference._assemble(encoded, live)
        actual = optimized._assemble(encoded, live)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print(json.dumps({"stage": "kernel_equal", "tokens": actual.shape[-2]}), flush=True)
        del actual, expected

    def elapsed_ms(layer):
        for _ in range(3):
            layer._assemble(encoded, live)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(12):
            layer._assemble(encoded, live)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 12

    baseline_ms = elapsed_ms(reference)
    triton_ms = elapsed_ms(optimized)
    print(json.dumps({"stage": "kernel_timing", "tokens": sum(lengths) + 129, "baseline_ms": baseline_ms,
                      "triton_ms": triton_ms, "speedup": baseline_ms / triton_ms}), flush=True)


def compare_run(reference, optimized):
    def records(folder, filename):
        with (folder / filename).open() as handle:
            return [json.loads(line) for line in handle if line.strip()]

    baseline_config = json.loads((reference / "config.json").read_text())
    optimized_config = json.loads((optimized / "config.json").read_text())
    fields = ("data_sha256", "weights", "weight_dtype", "kv_bits", "max_new_tokens", "batch_size",
              "prefill_chunk", "rope", "greedy", "device", "torch", "transformers", "hqq", "flash_attn")
    for field in fields:
        if baseline_config[field] != optimized_config[field]:
            raise ValueError(f"Reference configuration differs in {field}")

    baseline = {(r["task"], r["sample_id"]): r for r in records(reference, "predictions.jsonl")}
    current = records(optimized, "predictions.jsonl")
    agreements = 0
    score_differences = []
    for row in current:
        original = baseline[(row["task"], row["sample_id"])]
        if row["prompt_ids_sha256"] != original["prompt_ids_sha256"] or row["references"] != original["references"]:
            raise ValueError(f"Reference sample differs: {row['task']}/{row['sample_id']}")
        agreements += row["output_token_ids"] == original["output_token_ids"]
        score_differences.append(row["score"] - original["score"])

    reference_batches = {tuple(map(tuple, row["samples"])): row
                         for row in records(reference, "batches.jsonl")}
    current_batches = records(optimized, "batches.jsonl")
    paired_batches = [reference_batches[tuple(map(tuple, row["samples"]))] for row in current_batches]
    if any(row["padded_input_tokens"] != old["padded_input_tokens"]
           for row, old in zip(current_batches, paired_batches, strict=True)):
        raise ValueError("Reference batch input length differs")
    timings = {}
    for field in ("prefill_s", "decode_s", "total_s"):
        old = mean(row[field] for row in paired_batches)
        new = mean(row[field] for row in current_batches)
        timings[field] = {"reference": old, "optimized": new, "speedup": old / new}
    comparison = {
        "reference": str(reference), "samples": len(current), "batches": len(current_batches),
        "identical_output_token_ids": agreements, "ruler_delta_pp": 100 * mean(score_differences),
        "mean_batch_timing": timings,
        "peak_allocated_gib": {
            "reference": max(row["peak_allocated_bytes"] for row in paired_batches) / 2**30,
            "optimized": max(row["peak_allocated_bytes"] for row in current_batches) / 2**30,
        },
    }
    formal.publish_json(optimized / "comparison.json", comparison)
    print(json.dumps({"stage": "comparison", **comparison}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-index", type=int, default=0)
    parser.add_argument("--kernel-only", action="store_true")
    parser.add_argument("--batches", type=int)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.batches is not None and not 1 <= args.batches <= 60:
        parser.error("--batches must be between 1 and 60")
    if args.kernel_only:
        verify_kernel()
        return
    if any(value is None for value in (args.dataset, args.weights, args.out, args.reference)):
        parser.error("Run requires --dataset, --weights, --out and --reference")
    if not (args.reference / "summary.json").is_file():
        parser.error("--reference must point to a completed original INT8 run")
    args.bits = 8
    rows, digest = formal.load_inputs(args.dataset)
    manifest = json.loads(args.dataset.with_name("manifest.json").read_text())
    if digest != manifest["sha256"]:
        raise ValueError("RULER dataset checksum mismatch")
    if args.batches is not None:
        rows = rows[:args.batches * formal.BATCH]
    verify_kernel()
    args.out.mkdir(parents=True)
    formal.publish_json(args.out / "experiment.json", {
        "kernel": "triton", "examples": len(rows), "triton": triton.__version__,
        "physical_gpu": args.physical_index,
    })
    print(f"run_dir={args.out}", flush=True)
    with patch.object(block_cache, "blockwise_cache", fused_cache):
        formal.gpu_main(args, rows, digest)
    compare_run(args.reference, args.out)


if __name__ == "__main__":
    main()
