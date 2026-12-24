"""Generate RULER text from the NVIDIA checkout and normalize Qwen3 token IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from formal import BATCH, MAX_NEW, TASKS, load_inputs

COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
CONTEXT = 131072
COUNT = 30
SEED = 44


def task_file(out_dir, task):
    return out_dir / "raw" / task / "validation.jsonl"


def generate_one(args):
    import yaml
    from transformers import AutoTokenizer

    scripts = args.source / "scripts"
    data = scripts / "data"
    sys.path.insert(0, str(data))
    from synthetic.constants import TASKS as TASK_TEMPLATES

    task = yaml.safe_load((scripts / "synthetic.yaml").read_text())[args.one_task]
    config = TASK_TEMPLATES[task["task"]]
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": config["template"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) + config.get("answer_prefix", "")
    # Use the official task program directly with the parameters from prepare.py.
    # The current NLTK only needs punkt_tab for niah's essay haystack.
    command = [
        sys.executable, str(data / "synthetic" / (task["task"] + ".py")),
        "--save_dir", str(args.out / "raw"), "--save_name", args.one_task,
        "--subset", "validation", "--tokenizer_path", str(args.weights),
        "--tokenizer_type", "hf", "--max_seq_length", str(CONTEXT),
        "--tokens_to_generate", str(MAX_NEW), "--num_samples", str(COUNT),
        "--random_seed", str(SEED), "--template", template,
    ]
    for key, value in task["args"].items():
        command.extend((f"--{key}", str(value)))
    subprocess.run(command, check=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def generate_all(args):
    from transformers import AutoTokenizer

    revision = subprocess.check_output(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != COMMIT:
        raise ValueError(f"Expected NVIDIA RULER revision {COMMIT}, found {revision}")
    args.out.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()

    def launch(task):
        with (args.out / f"{task}.generate.log").open("w") as log:
            subprocess.run([
                sys.executable, str(script), "--source", str(args.source),
                "--weights", str(args.weights), "--out", str(args.out),
                "--one-task", task,
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
        path = task_file(args.out, task)
        with path.open() as stream:
            if sum(bool(line.strip()) for line in stream) != COUNT:
                raise RuntimeError(f"Expected {COUNT} rows from the official generator: {path}")
        print(f"Generated {task}: {path}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(launch, TASKS))

    out = args.out / "ruler128k.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    sources = {}
    with tmp.open("w") as stream:
        for task in TASKS:
            path = task_file(args.out, task)
            raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            sources[task] = {"path": str(path.relative_to(args.out)), "sha256": digest(path)}
            processed = []
            for row in raw:
                # NVIDIA prepare.py has already applied the Qwen3 chat template
                # and placed any official answer prefix after the assistant start.
                ids = tokenizer.encode(row["input"], add_special_tokens=False)
                processed.append({
                    "task": task, "sample_id": str(row["index"]),
                    "input_ids": ids, "outputs": row["outputs"],
                })
            # Keep batches within a task and pair nearby lengths. The saved order
            # is shared by all precision conditions and preserves original indices.
            processed.sort(key=lambda row: (len(row["input_ids"]), int(row["sample_id"])))
            for row in processed:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    rows, dataset_sha = load_inputs(tmp)
    lengths = [len(row[2]) for row in rows]
    max_length_gap = max(
        abs(lengths[start] - lengths[start+1]) for start in range(0, len(lengths), BATCH)
    )
    if max_length_gap >= 8192:
        raise ValueError(f"A batch would contain a fully padded initial 8192-token block: {max_length_gap}")
    tmp.replace(out)
    corpus = args.source / "scripts" / "data" / "synthetic" / "json" / "PaulGrahamEssays.json"
    weights_tokenizer = args.weights / "tokenizer.json"
    manifest = {
        "dataset": out.name, "sha256": dataset_sha, "origin": "regenerated",
        "generator_repository": "https://github.com/NVIDIA/RULER", "generator_commit": COMMIT,
        "seed": SEED, "target_tokens": CONTEXT, "max_output_tokens": MAX_NEW, "batch_size": BATCH,
        "model_template": "Qwen3, enable_thinking=False",
        "tokenizer_sha256": digest(weights_tokenizer),
        "transformers": importlib.metadata.version("transformers"),
        "nltk": importlib.metadata.version("nltk"), "wonderwords": importlib.metadata.version("wonderwords"),
        "counts": {task: COUNT for task in TASKS}, "sources": sources,
        "essay_corpus_sha256": digest(corpus),
        "prompt_token_range": [min(lengths), max(lengths)], "max_batch_length_gap": max_length_gap,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "out"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--one-task", choices=TASKS)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.one_task:
        generate_one(args)
    else:
        generate_all(args)


if __name__ == "__main__":
    main()
