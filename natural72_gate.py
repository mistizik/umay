"""Fail-closed input gate for one bounded, derived TRAIN72 private pilot.

The manifest and separate, trusted consent pin exact derived bytes. Source
TRAIN72 membership is provenance attested by that pair, not re-derived here.
DEV digests are evaluator references only: this module accepts no DEV paths.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re


SCHEMA = "mistizik/natural72-pilot-v1"
CONSENT_SCHEMA = "mistizik/natural72-private-pilot-consent-v1"
SCOPE = "private_natural72_sft_pilot_only"
STATUS = "pending_scope_approval_not_admitted"
REVIEW_NAME = "natural72-review.json"
MACHINE = "MOTHERPC"
TRANSFORMERS_VERSION = "5.26.0"
# Only a documented, explicit approval can authorize one exact pair. Never
# populate this from a CLI flag, directory, manifest status, or review text.
APPROVED_NATURAL72_PAIRS = frozenset()
NOT_APPROVED = "natural72 pilot requires an explicitly approved manifest and separate human consent"
LIMITS = {"max_steps": 24, "max_length": 384, "train_limit": 24, "eval_limit": 8,
          "eval_examples": 8, "loss_chunk_tokens": 16, "allocator_cap_mib": 6144}
RUNTIME_LIMITS = {**{key: value for key, value in LIMITS.items() if key != "allocator_cap_mib"},
                  "allocator_cap_gib": LIMITS["allocator_cap_mib"] / 1024}
FILES = ("train.jsonl", "monitor.jsonl", "human_review.jsonl")
ROW_KEYS = "episode_id scenario_id group_id source_id language task_family split messages".split()
ID = re.compile(r"[a-z0-9][a-z0-9._:-]{0,127}")
SHA = re.compile(r"[0-9a-f]{64}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def exact_fields(obj, keys):
    return isinstance(obj, dict) and set(obj) == set(keys)


def json_object(raw):
    def pairs(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError
        return value

    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except (ValueError, RecursionError):
        raise ValueError("invalid natural72 JSON") from None
    if not isinstance(result, dict):
        raise ValueError("invalid natural72 JSON object")
    return result


def canonical(path):
    path = Path(path)
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("natural72 input path is unavailable") from None
    if resolved != path.absolute() or any("quarantine" in part.casefold() for part in resolved.parts):
        raise ValueError("natural72 paths must be canonical and outside quarantine")
    return resolved


def read_regular(path, cap):
    if path.is_symlink() or not path.is_file():
        raise ValueError("natural72 requires regular files, not links")
    try:
        with path.open("rb") as stream:
            raw = stream.read(cap + 1)
    except OSError:
        raise ValueError("natural72 input file is unreadable") from None
    if not raw or len(raw) > cap:
        raise ValueError("natural72 file is empty or exceeds its size cap")
    return raw


def exact_limits(value, expected):
    if not exact_fields(value, expected):
        return False
    return all(type(value[key]) in ((int, float) if key == "allocator_cap_gib" else (int,))
               and value[key] == limit for key, limit in expected.items())


def validate_manifest(manifest, model, revision):
    fields = ("schema", "status", "model", "model_revision", "source_manifest_sha256",
              "source_train_sha256", "limits", "outputs", "selection")
    if (not exact_fields(manifest, fields) or manifest["schema"] != SCHEMA or manifest["status"] != STATUS
            or manifest["model"] != model or manifest["model_revision"] != revision
            or not all(valid_sha(manifest[key]) for key in ("source_manifest_sha256", "source_train_sha256"))
            or manifest["source_manifest_sha256"] == manifest["source_train_sha256"]
            or not exact_limits(manifest["limits"], LIMITS) or not exact_fields(manifest["outputs"], FILES)):
        raise ValueError("invalid natural72 pilot manifest")
    for entry in manifest["outputs"].values():
        if (not exact_fields(entry, {"bytes", "sha256"}) or type(entry["bytes"]) is not int
                or not 0 < entry["bytes"] <= 2 * 1024 * 1024 or not valid_sha(entry["sha256"])):
            raise ValueError("invalid natural72 output descriptor")


def validate_consent(consent, manifest_sha):
    keys = ("schema", "scope", "machine", "pilot_manifest_sha256", "limits",
            "dev_receipt_sha256", "dev_input_sha256", "dev_gold_sha256",
            "human_quality_review", "rights_review", "unresolved_issues")
    if (not exact_fields(consent, keys) or consent["schema"] != CONSENT_SCHEMA or consent["scope"] != SCOPE
            or consent["machine"] != MACHINE or consent["pilot_manifest_sha256"] != manifest_sha
            or not exact_limits(consent["limits"], LIMITS) or consent["human_quality_review"] != "passed"
            or consent["rights_review"] != "passed_for_private_pilot"
            or type(consent["unresolved_issues"]) is not int or consent["unresolved_issues"] != 0):
        raise ValueError("natural72 consent does not authorize the exact bounded private pilot")
    refs = {key: consent[key] for key in ("dev_receipt_sha256", "dev_input_sha256", "dev_gold_sha256")}
    if not all(valid_sha(sha) for sha in refs.values()) or len(set(refs.values())) != len(refs):
        raise ValueError("natural72 DEV references must be distinct digests, not paths")
    return refs


def validate_rows(files, selection):
    keys = ("source_role", "train_count", "monitor_count", "train_ids", "monitor_ids", "review_sample_ids")
    if (not exact_fields(selection, keys) or selection["source_role"] != "train_only"
            or type(selection["train_count"]) is not int or selection["train_count"] != LIMITS["train_limit"]
            or type(selection["monitor_count"]) is not int or selection["monitor_count"] != LIMITS["eval_limit"]):
        raise ValueError("invalid natural72 selection")
    for key, size in (("train_ids", 24), ("monitor_ids", 8), ("review_sample_ids", 12)):
        values = selection[key]
        if (not isinstance(values, list) or len(values) != size
                or not all(valid_id(value) for value in values) or len(set(values)) != size):
            raise ValueError("invalid natural72 selection IDs")
    identities = {key: set() for key in ("episode_id", "scenario_id", "group_id")}
    result = []
    for kind, coverage in (("train", {"tr": 16, "en": 8}), ("monitor", {"tr": 4, "en": 4})):
        rows = [json_object(line) for line in files[kind + ".jsonl"].splitlines()]
        for row in rows:
            if (not set(ROW_KEYS) <= row.keys() or row.keys() - {*ROW_KEYS, "authoring_cohort_id"}
                    or row["split"] != "train" or not isinstance(row["language"], str)
                    or row["language"] not in coverage
                    or not all(valid_id(row[key]) for key in row.keys() - {"messages", "language", "split"})):
                raise ValueError("invalid natural72 TRAIN-only row")
            for key, seen in identities.items():
                if row[key] in seen:
                    raise ValueError("natural72 TRAIN and MONITOR cases or groups overlap")
                seen.add(row[key])
            messages = row["messages"]
            if (not isinstance(messages, list) or len(messages) not in (2, 4)
                    or any(not exact_fields(turn, {"role", "content"})
                           or turn["role"] != ("user" if index % 2 == 0 else "assistant")
                           or not isinstance(turn["content"], str) or not turn["content"].strip()
                           or any(marker in turn["content"].casefold()
                                  for marker in ("<|", "|>", "<think", "</think"))
                           for index, turn in enumerate(messages))):
                raise ValueError("invalid natural72 conversation")
        if ([row["episode_id"] for row in rows] != selection[kind + "_ids"]
                or Counter(row["language"] for row in rows) != coverage):
            raise ValueError("natural72 row order or language coverage differs from the plan")
        result.append(rows)

    queue = [json_object(line) for line in files["human_review.jsonl"].splitlines()]
    if (any(not exact_fields(row, {"episode_id"}) for row in queue)
            or [row["episode_id"] for row in queue] != selection["review_sample_ids"]
            or not set(selection["review_sample_ids"]) <= identities["episode_id"]):
        raise ValueError("natural72 review queue is not the declared selected subset")
    return tuple(result)


def reviewed_inputs(directory, review_record, requested, *, model, revision):
    if review_record is None:
        raise ValueError(NOT_APPROVED)
    prepared, review_path = canonical(directory), canonical(review_record)
    if (not prepared.is_dir() or review_path.name != REVIEW_NAME or review_path.is_relative_to(prepared)):
        raise ValueError("natural72 consent must be a separate natural72-review.json")
    manifest_bytes = read_regular(prepared / "manifest.json", 64 * 1024)
    consent_bytes = read_regular(review_path, 64 * 1024)
    manifest_sha, review_sha = digest(manifest_bytes), digest(consent_bytes)
    if (manifest_sha, review_sha) not in APPROVED_NATURAL72_PAIRS:
        raise ValueError(NOT_APPROVED)
    if not exact_limits(requested, RUNTIME_LIMITS):
        raise ValueError("natural72 runtime must use the exact bounded limits")

    manifest, consent = json_object(manifest_bytes), json_object(consent_bytes)
    validate_manifest(manifest, model, revision)
    refs = validate_consent(consent, manifest_sha)
    source_hashes = {key: manifest[key] for key in ("source_manifest_sha256", "source_train_sha256")}
    if set(refs.values()) & (set(source_hashes.values()) | {manifest_sha, review_sha}):
        raise ValueError("natural72 DEV references cannot identify training inputs or consent")
    files = {}
    for name, descriptor in manifest["outputs"].items():
        raw = read_regular(prepared / name, descriptor["bytes"])
        if len(raw) != descriptor["bytes"] or digest(raw) != descriptor["sha256"]:
            raise ValueError("natural72 selected bytes do not match the approved manifest")
        files[name] = raw
    selected = validate_rows(files, manifest["selection"])
    hashes = {split: manifest["outputs"][filename]["sha256"]
              for split, filename in (("train", "train.jsonl"), ("eval", "monitor.jsonl"))}
    identity = {"dataset": SCHEMA, "scope": SCOPE, "manifest_sha256": manifest_sha, "review_sha256": review_sha,
                **source_hashes, **refs}
    return (prepared, review_path, hashes, identity), selected
