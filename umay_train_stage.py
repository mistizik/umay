#!/usr/bin/env python3
"""Plan or explicitly run one offline Umay trainer stage on MOTHERPC.

Run history is stage metadata, not an optimizer checkpoint. An interrupted
run is never resumed by this helper; inspect it before choosing a new output.
"""

import argparse
import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import train_umay_4b_sft_qlora as trainer


TRAINER = Path(trainer.__file__).resolve()
NATURAL72_GATE = Path(trainer.natural72_gate.__file__).resolve()
D_DRIVE = Path("/mnt/d")
GIB = 2**30
LIMIT_KEYS = ("max_steps", "max_length", "train_limit", "eval_limit",
              "eval_examples", "loss_chunk_tokens", "allocator_cap_gib")

# Official content SHA-256, same-cache shared object path, and bytes for one
# observed Hub dedup layout. New revisions/layouts must be reviewed separately.
PINNED_HF_SHARED_BLOBS = {
    ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b"): {
        "model.safetensors-00001-of-00002.safetensors": (
            "df547074dce70532a0493e5433152bd17a65efb89088cfabc2e7e2371a93d712",
            "blobs/71/712a985dcc18e3ba16651d5bfb56e9fc2a16a489e1fb66341edb030888c6550d",
            5329398712,
        ),
        "model.safetensors-00002-of-00002.safetensors": (
            "590fbaac095dd31db886c322d9d2f7df47777966391acf306ddddc3e4e3a15ef",
            "blobs/19/196f268c895c6432ec612e56eaf9f50572751940eceb6c06f4fff4922037653f",
            3990429344,
        ),
        "tokenizer.json": (
            "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
            "blobs/59/59036b7ec9c1c130de9dd3716f37308a51038389ae6fb9ba62e87c246696707a",
            12807196,
        ),
    }
}


class StageError(ValueError):
    """The run did not satisfy a preparation or execution condition."""


def cli_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-smoke", action="store_true", help="exactly one synthetic optimizer step")
    source.add_argument("--prepared-dir", type=Path, help="trainer-approved corpus; never auto-approved")
    parser.add_argument("--review-record", type=Path, help="separate private review_gate.json or natural72-review.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="new, private directory outside Git")
    parser.add_argument("--hf-cache", type=Path, help="D:-backed Hugging Face hub cache; required to execute")
    parser.add_argument("--allocator-cap-gib", type=float, default=6.50)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--eval-examples", type=int, help="examples used for evaluation, at most --eval-limit")
    parser.add_argument("--loss-chunk-tokens", type=int, default=16)
    parser.add_argument("--execute", action="store_true", help="explicitly launch; default is read-only planning")
    args = parser.parse_args(argv)
    defaults = (1, 1, 1) if args.synthetic_smoke else (4, 32, 16)
    for name, fallback in zip(("max_steps", "train_limit", "eval_limit"), defaults):
        value = getattr(args, name)
        setattr(args, name, fallback if value is None else value)
    if args.eval_examples is None:
        args.eval_examples = min(args.eval_limit, 16)
    if args.synthetic_smoke and args.review_record is not None:
        parser.error("--review-record is only supported with --prepared-dir")
    if not math.isfinite(args.allocator_cap_gib) or not 1 <= args.allocator_cap_gib <= 7.75:
        parser.error("allocator cap must be finite and between 1 and 7.75 GiB")
    if min(args.max_steps, args.train_limit, args.eval_limit, args.max_length,
           args.eval_examples, args.loss_chunk_tokens) < 1:
        parser.error("steps, example counts and token limits must be positive")
    if args.eval_examples > args.eval_limit:
        parser.error("--eval-examples cannot exceed --eval-limit")
    if args.synthetic_smoke and (args.max_steps, args.train_limit, args.eval_limit) != (1, 1, 1):
        parser.error("synthetic smoke requires one step, one training row and one evaluation row")
    if args.execute and args.hf_cache is None:
        parser.error("--execute requires --hf-cache on MOTHERPC's D: drive")
    return parser, args


def inside_git(path):
    return any((parent / ".git").exists() for parent in (path, *path.parents))


def build_plan(args):
    output = args.output_dir.resolve()
    if output.exists() or output.is_symlink() or args.output_dir.is_symlink():
        raise StageError("output already exists; never reuse a prior run directory")
    if inside_git(output):
        raise StageError("keep model outputs outside Git checkouts")
    manifest_sha = review_sha = None
    limits = {key: getattr(args, key) for key in LIMIT_KEYS}
    if args.synthetic_smoke:
        _, _, hashes, identity = trainer.select_synthetic_smoke()
        source = ["--synthetic-smoke"]
    else:
        # Pass the original paths so the trainer can reject v2 symlinks and aliases.
        prepared, _, hashes, identity = trainer.reviewed_training_inputs(
            args.prepared_dir, review_record=args.review_record, limits=limits,
        )
        manifest_sha = identity["manifest_sha256"]
        if trainer.sha256(prepared / "manifest.json") != manifest_sha:
            raise StageError("manifest changed since data preflight")
        source = ["--prepared-dir", str(prepared)]
        if args.review_record is not None:
            review = args.review_record.resolve(strict=True)
            review_sha = identity["review_sha256"]
            if review != args.review_record.absolute() or trainer.sha256(review) != review_sha:
                raise StageError("review record changed since data preflight")
            source.extend(("--review-record", str(review)))
    command = [
        sys.executable, str(TRAINER), *source, "--output-dir", str(output),
        "--allocator-cap-gib", str(args.allocator_cap_gib), "--max-length", str(args.max_length),
        "--max-steps", str(args.max_steps), "--train-limit", str(args.train_limit),
        "--eval-limit", str(args.eval_limit), "--eval-examples", str(args.eval_examples),
        "--loss-chunk-tokens", str(args.loss_chunk_tokens),
    ]
    return {
        "schema": "umay-train-stage-v1", "status": "planned",
        "mode": "synthetic_smoke" if args.synthetic_smoke else "reviewed_corpus",
        "model": trainer.MODEL, "model_revision": trainer.REVISION,
        "trainer_sha256": trainer.sha256(TRAINER),
        **({"natural72_gate_sha256": trainer.sha256(NATURAL72_GATE)}
           if identity["dataset"] == trainer.natural72_gate.SCHEMA else {}),
        "input": identity, "manifest_sha256": manifest_sha, "review_sha256": review_sha,
        "split_sha256": hashes, "limits": limits,
        "target": "MOTHERPC / WSL / RTX 4060", "offline": True, "auto_resume": False,
        "output_dir": str(output), "hf_cache": str(args.hf_cache.resolve()) if args.hf_cache else None,
        "allocator_cap_gib": args.allocator_cap_gib, "sequence_length_limit": args.max_length,
        "max_steps": args.max_steps, "command": command,
    }


def check_motherpc():
    try:
        trainer.check_motherpc()
    except ValueError as exc:
        raise StageError(str(exc)) from exc


def check_cached_model(cache):
    model_root = cache / ("models--" + trainer.MODEL.replace("/", "--"))
    snapshot = model_root / "snapshots" / trainer.REVISION
    shared = PINNED_HF_SHARED_BLOBS.get((trainer.MODEL, trainer.REVISION), {})
    outside = "pinned offline snapshot incomplete or outside its cache"

    def present(name):
        if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name:
            raise StageError(outside)
        path = snapshot / name
        try:
            resolved = path.resolve(strict=True)
            if name in shared and path.is_symlink():
                digest, shared_suffix, size = shared[name]
                raw = os.readlink(path)
                alias = model_root / "blobs" / digest
                # A normal Hub blob is inside model_root and needs no shared
                # exception. A symlink at the pinned alias must match both hops,
                # even when a relink would redirect back into model_root.
                if Path(os.path.abspath(path.parent / raw)) == alias and alias.is_symlink():
                    target = cache / shared_suffix
                    if (
                        raw != "../../blobs/" + digest
                        or os.readlink(alias) != "../../" + shared_suffix
                        or path.parent.resolve(strict=True) != path.parent
                        or alias.parent.resolve(strict=True) != alias.parent
                        or target.resolve(strict=True) != target
                        or resolved != target
                        or not target.is_file()
                        or target.stat().st_size != size
                    ):
                        raise StageError(outside)
                    if trainer.sha256(target) != digest:
                        raise StageError("pinned shared offline snapshot checksum mismatch")
                    return path
            if not resolved.is_relative_to(model_root) or not resolved.is_file() or not resolved.stat().st_size:
                raise StageError(outside)
        except (OSError, RuntimeError) as exc:
            raise StageError(outside) from exc
        return path

    index = json.loads(present("model.safetensors.index.json").read_text(encoding="utf-8"))
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(x, str) for x in mapping.values()):
        raise StageError("invalid pinned weight index")
    weights = set(mapping.values())
    if shared and weights != {name for name in shared if name.endswith(".safetensors")}:
        raise StageError("weight index does not match the pinned model shards")
    for name in (*sorted(weights), "config.json", "tokenizer.json", "tokenizer_config.json"):
        present(name)

def gpu_lock_path():
    return Path(tempfile.gettempdir()) / "umay-qwen-nf4-cuda0.lock"


@contextlib.contextmanager
def exclusive_gpu():
    lock = gpu_lock_path()
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise StageError("4060 lock exists; verify active or stale ownership manually") from exc
    created = lock.lstat()
    try:
        yield
    finally:
        try:
            current = lock.lstat()
        except FileNotFoundError:
            current = None
        if current and (current.st_dev, current.st_ino) == (created.st_dev, created.st_ino):
            lock.rmdir()

def check_device(cap):
    try:
        import torch
    except ImportError as exc:
        raise StageError("the existing CUDA Python environment is not available") from exc
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4060":
        raise StageError("physical RTX 4060 is unavailable at cuda:0; stop without retrying")
    free, total = torch.cuda.mem_get_info(0)
    if not torch.cuda.is_bf16_supported() or not 7.75 <= total / GIB <= 8.25 or free / GIB < cap:
        raise StageError("RTX 4060 does not have the required BF16 support or free VRAM")
    return {"name": torch.cuda.get_device_name(0), "free_gib": round(free / GIB, 3),
            "total_gib": round(total / GIB, 3)}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_checkpoint(output, state):
    temporary = output / ".train-stage.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, sort_keys=True, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(output / "train-stage.json")


def verify_run(output, plan):
    report_path = output / "pilot-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    status = (
        "synthetic_hardware_smoke_completed" if plan["mode"] == "synthetic_smoke"
        else "bounded_sft_pilot_completed"
    )
    adapter = output / "adapter" / "adapter_model.safetensors"
    if not isinstance(report, dict):
        raise StageError("trainer report is not a JSON object")
    steps = report.get("optimizer_steps")
    natural72 = "natural72_gate_sha256" in plan
    if (
        report.get("status") != status or report.get("model") != plan["model"]
        or report.get("model_revision") != plan["model_revision"]
        or report.get("training_data_sha256") != plan["split_sha256"]["train"]
        or report.get("evaluation_data_sha256") != plan["split_sha256"]["eval"]
        or any(plan.get(key) is not None and report.get(key) != plan[key]
               for key in ("manifest_sha256", "review_sha256"))
        or type(steps) is not int or not 1 <= steps <= plan["max_steps"]
        or (natural72 and (steps != plan["max_steps"]
                           or any(report.get(key) != value for key, value in plan["input"].items())))
        or not adapter.is_file() or not adapter.stat().st_size
    ):
        raise StageError("trainer outputs do not match the plan")
    return {"optimizer_steps": steps, "report_sha256": trainer.sha256(report_path),
            "adapter_sha256": trainer.sha256(adapter)}


def execute(plan):
    output = Path(plan["output_dir"])
    cache = Path(plan["hf_cache"])
    if not all(path != D_DRIVE and path.is_relative_to(D_DRIVE) for path in (output, cache)):
        raise StageError("model cache and private output must both be on D:")
    if not output.parent.is_dir():
        raise StageError("private output parent must already exist")
    check_motherpc()
    check_cached_model(cache)
    with exclusive_gpu():
        if trainer.sha256(TRAINER) != plan["trainer_sha256"]:
            raise StageError("trainer changed since planning")
        if ("natural72_gate_sha256" in plan
                and trainer.sha256(NATURAL72_GATE) != plan["natural72_gate_sha256"]):
            raise StageError("natural72 gate changed since planning")
        gpu = check_device(plan["allocator_cap_gib"])
        output.mkdir(mode=0o700)
        state = {**plan, "gpu": gpu, "status": "running", "started_at": utc_now()}
        write_checkpoint(output, state)
        env = {
            **os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_CACHE": str(cache), "HF_HOME": str(cache.parent),
        }
        try:
            result = subprocess.run(plan["command"], env=env)
            if result.returncode:
                raise StageError(f"trainer exited with status {result.returncode}; no automatic retry")
            state = {**state, **verify_run(output, plan), "status": "completed"}
        except KeyboardInterrupt:
            state = {**state, "status": "interrupted", "error": "manual review required"}
            raise
        except Exception as exc:
            state = {**state, "status": "failed", "error": str(exc)}
            raise
        finally:
            write_checkpoint(output, {**state, "finished_at": utc_now()})


def main(argv=None):
    parser, args = cli_args(argv)
    try:
        plan = build_plan(args)
        if args.execute:
            execute(plan)
        else:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
