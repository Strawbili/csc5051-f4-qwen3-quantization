"""Paired 128K RULER inference from verified preprocessed token IDs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

TASKS = ("niah_multikey_3", "niah_multiquery", "vt", "fwe")
MAX_NEW = 128
BATCH = 2
CHUNK = 8192


def get_field(row, names):
    for name in names:
        if name in row:
            return row[name]
    raise ValueError(f"Missing {names} in data record")


def load_inputs(path):
    raw = path.read_bytes()
    if raw.lstrip().startswith(b"["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    prepared = []
    seen = set()
    for row in rows:
        task = str(get_field(row, ("task", "task_name", "ruler_task")))
        sample = str(get_field(row, ("sample_id", "id", "index", "idx")))
        token_ids = get_field(row, ("input_ids", "token_ids", "prompt_ids"))
        references = get_field(row, ("outputs", "answers", "reference_answers", "target", "references"))
        if isinstance(references, str):
            references = [references]
        if task not in TASKS or (task, sample) in seen:
            raise ValueError(f"Unexpected or duplicate example {task}/{sample}")
        seen.add((task, sample))
        if not isinstance(token_ids, list) or not 100000 <= len(token_ids) <= 131072 - MAX_NEW:
            raise ValueError(f"Expected unpadded 128K token IDs with room for generation for {task}/{sample}")
        if any(type(token) is not int or token < 0 for token in token_ids):
            raise ValueError(f"Invalid token IDs for {task}/{sample}")
        if not isinstance(references, list) or not references or any(
            not isinstance(reference, str) or not reference.strip() for reference in references
        ):
            raise ValueError(f"Missing reference answers for {task}/{sample}")
        ids_sha = sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()
        prepared.append((task, sample, token_ids, references, ids_sha))
    counts = Counter(row[0] for row in prepared)
    if counts != {name: 30 for name in TASKS}:
        raise ValueError(f"Expected the four selected tasks with 30 examples each, found {counts}")
    return prepared, sha256(raw).hexdigest()


def publish_json(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def gpu_main(args, rows, digest):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    from block_cache import blockwise_cache
    from cache_metrics import cache_payload_bytes, version

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible GPU is required per condition")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    config = AutoConfig.from_pretrained(args.weights, local_files_only=True)
    config.max_position_embeddings = 131072
    config.rope_parameters = {
        "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
        "rope_theta": 1000000.0,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, config=config, local_files_only=True, dtype=dtype,
        device_map={"": "cuda:0"}, attn_implementation="flash_attention_2",
    ).eval()
    if model.model.rotary_emb.rope_type != "yarn":
        raise RuntimeError("Expected YaRN configuration")
    assert next(model.parameters()).dtype == dtype
    pad = tokenizer.pad_token_id
    if pad is None:
        raise RuntimeError("Expected tokenizer pad ID")
    eos = model.generation_config.eos_token_id
    eos = frozenset([eos] if isinstance(eos, int) else eos)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": str(args.dataset.resolve()), "data_sha256": digest, "examples": len(rows),
        "device": torch.cuda.get_device_name(0), "device_mapping": args.physical_index,
        "torch": torch.__version__, "transformers": version("transformers"),
        "hqq": version("hqq"), "flash_attn": version("flash-attn"),
        "weights": str(args.weights), "weight_dtype": str(dtype), "kv_bits": args.bits,
        "cache": "BF16 DynamicCache" if args.bits == 16 else "append-only HQQ min-max",
        "batch_size": BATCH, "prefill_chunk": CHUNK, "max_new_tokens": MAX_NEW,
        "greedy": True, "rope": config.rope_parameters,
    }
    publish_json(args.out / "config.json", metadata)
    print(json.dumps({"stage": "model_loaded", **metadata}), flush=True)

    @torch.inference_mode()
    def run_batch(batch):
        seqs = [item[2] for item in batch]
        padded_len = max(map(len, seqs))
        current = torch.tensor(
            [[pad] * (padded_len-len(seq)) + seq for seq in seqs], dtype=torch.long, device=device,
        )
        mask = torch.tensor(
            [[0] * (padded_len-len(seq)) + [1] * len(seq) + [1] * MAX_NEW for seq in seqs],
            dtype=torch.long, device=device,
        )
        use_mask = min(map(len, seqs)) != padded_len
        pos = (mask.cumsum(dim=-1) - 1).clamp_min_(0)
        cache = DynamicCache(config=config) if args.bits == 16 else blockwise_cache(config, args.bits, 128)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        for start in range(0, padded_len, CHUNK):
            end = min(start + CHUNK, padded_len)
            result = model(
                input_ids=current[:, start:end], attention_mask=mask[:, :end] if use_mask else None,
                position_ids=pos[:, start:end], past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = result.past_key_values
            token = result.logits[:, -1].argmax(-1)
            del result
        if cache.get_seq_length() != padded_len:
            raise RuntimeError(f"Cache length mismatch for prompt {padded_len}")
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - begin
        kv_bytes = cache_payload_bytes(cache)
        generated = [[] for _ in batch]
        done = [False for _ in batch]
        decode_start = time.perf_counter()
        for step in range(MAX_NEW):
            for i, token_id in enumerate(token.tolist()):
                if not done[i]:
                    generated[i].append(token_id)
                    done[i] = token_id in eos
            if all(done) or step + 1 == MAX_NEW:
                break
            end = padded_len + step + 1
            result = model(
                input_ids=token[:, None], attention_mask=mask[:, :end] if use_mask else None,
                position_ids=pos[:, end-1:end], past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = result.past_key_values
            token = result.logits[:, -1].argmax(-1)
            del result
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - decode_start
        batch_stats = {
            "padded_input_tokens": padded_len, "prefill_s": prefill_s, "decode_s": decode_s,
            "total_s": prefill_s + decode_s, "kv_after_prefill_bytes": kv_bytes,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        outputs = []
        for (task, sample, input_ids, refs, sha), ids, ended in zip(batch, generated, done):
            answer = tokenizer.decode(ids, skip_special_tokens=True)
            hits = [ref for ref in refs if ref.lower() in answer.lower()]
            outputs.append({
                "task": task, "sample_id": sample, "input_tokens": len(input_ids),
                "prompt_ids_sha256": sha, "output": answer, "output_token_ids": ids,
                "output_tokens": len(ids), "eos": ended, "references": refs, "hits": hits,
                "score": len(hits) / len(refs),
            })
        return batch_stats, outputs

    all_samples, all_batches = [], []
    with (args.out / "batches.jsonl").open("x", buffering=1) as batch_log, (
        args.out / "predictions.jsonl"
    ).open("x", buffering=1) as output_log:
        for index in range(0, len(rows), BATCH):
            metrics, records = run_batch(rows[index:index+BATCH])
            metrics.update(
                batch_index=index // BATCH, samples=[(r["task"], r["sample_id"]) for r in records]
            )
            for record in records:
                output_log.write(json.dumps(record, ensure_ascii=False) + "\n")
            batch_log.write(json.dumps(metrics) + "\n")
            all_samples.extend(records)
            all_batches.append(metrics)
            print(json.dumps(metrics), flush=True)
    tasks = defaultdict(list)
    for item in all_samples:
        tasks[item["task"]].append(item["score"])
    publish_json(args.out / "summary.json", {
        **metadata, "completed_batches": len(all_batches), "completed_samples": len(all_samples),
        "task_scores_pct": {task: 100 * statistics.mean(scores) for task, scores in tasks.items()},
        "overall_pct": 100 * statistics.mean(r["score"] for r in all_samples),
        "total_generation_s": sum(b["total_s"] for b in all_batches),
        "peak_allocated_GiB": max(b["peak_allocated_bytes"] for b in all_batches) / 2**30,
        "max_kv_after_prefill_GiB": max(b["kv_after_prefill_bytes"] for b in all_batches) / 2**30,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--bits", type=int, choices=(16, 8, 4))
    parser.add_argument("--physical-index", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows, digest = load_inputs(args.dataset)
    print(json.dumps({
        "stage": "data_verified", "data_sha256": digest, "examples": len(rows),
        "range": [min(len(row[2]) for row in rows), max(len(row[2]) for row in rows)],
        "first_batch": [len(row[2]) for row in rows[:2]],
    }), flush=True)
    if not args.verify_only:
        if any(value is None for value in (args.weights, args.bits, args.out)):
            parser.error("Run requires --weights, --bits and --out")
        gpu_main(args, rows, digest)


if __name__ == "__main__":
    main()
