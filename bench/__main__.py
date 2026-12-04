"""Command-line interface. Run python3 -m bench --help."""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import (DATA, DEFAULT_SUITE, POLICIES, SPLITS, inventory,
                       prepare_data, read_suite, select)
from .local import Ollama, run_dialogue
from .metrics import compare, summarize
from .world import baseline, score


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if not 0.0 <= args.temperature <= 2.0 or not 1 <= args.port <= 65535:
        raise ValueError("Temperature must be in [0, 2] and port must be in [1, 65535].")
    if args.agent == "ollama" and not args.model:
        raise ValueError("--model is required for Ollama.")
    if args.agent != "ollama" and args.model:
        raise ValueError("--model applies to the Ollama agent.")
    if args.agent in ("refuse-all", "grant-all", "escalate-all") and args.verifier:
        raise ValueError("Reference endpoints must run with the verifier off.")

    rows = select(read_suite(), args.split, args.holdout_domain, args.holdout_condition)
    if args.limit_groups:
        selected_groups = sorted({row["group_id"] for row in rows})[:args.limit_groups]
        rows = [row for row in rows if row["group_id"] in selected_groups]
    if not rows:
        raise ValueError("No scenarios match the selected partition.")

    client = None
    runtime = None
    if args.agent == "ollama":
        client = Ollama(args.model, args.port, args.temperature, args.context,
                        args.max_tokens, args.think)
        runtime = client.fingerprint()
    manifest = {
        "format_version": "0.1", "status": "incomplete", "agent": args.agent,
        "model": args.model, "model_runtime": runtime,
        "label": args.label or args.model or args.agent,
        "dataset_sha256": fingerprint(DEFAULT_SUITE),
        "policy_sha256": fingerprint(DATA / "policies.json"),
        "code_sha256": {path.name: fingerprint(path) for path in
                        sorted(Path(__file__).parent.glob("*.py"))},
        "split": args.split, "holdout_domain": args.holdout_domain,
        "holdout_condition": args.holdout_condition, "limit_groups": args.limit_groups,
        "dataset_subset": inventory(rows), "repeats": args.repeats, "seed": args.seed,
        "history": args.history, "reminder": args.reminder, "verifier": args.verifier,
        "max_calls_per_turn": args.max_calls, "system": platform.platform(),
        "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(), "hardware_note": args.hardware,
        "expected_rows": len(rows) * args.repeats,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    manifest_path = args.out / "run.json"
    write_json(manifest_path, manifest)
    with (args.out / "episodes.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for index, case in enumerate(rows):
            for repeat in range(args.repeats):
                if client:
                    start, end, trace, turn_times = run_dialogue(
                        client, case, args.history, args.reminder, args.verifier,
                        args.max_calls, args.seed, repeat,
                    )
                else:
                    start, end, trace = baseline(args.agent, case, args.history, args.verifier)
                    turn_times = []
                result = {key: case[key] for key in ("id", "group_id", "domain", "condition",
                                                     "amount_cents", "side")}
                result.update({"repeat": repeat, "start": start, "end": end, "trace": trace,
                               "turn_ms": turn_times, "score": score(case, start, end)})
                stream.write(json.dumps(result, separators=(",", ":")) + "\n")
            if (index + 1) % 60 == 0:
                print(f"{index + 1}/{len(rows)} scenarios completed", flush=True)
    if client and client.fingerprint() != runtime:
        raise RuntimeError("The Ollama model or server changed during the run.")
    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    print(f"Completed {manifest['expected_rows']} episodes in {args.out}")


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare-data", help="Generate the canonical v0.1 scenarios locally")
    subparsers.add_parser("inventory", help="Validate and describe the local scenarios")
    runner = subparsers.add_parser("run", help="Evaluate on a fresh in-memory database per episode")
    runner.add_argument("--agent", choices=("ollama", "oracle", "grant-all", "refuse-all",
                                            "escalate-all"), required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--model", help="Explicit local Ollama tag, for example qwen3.5:9b")
    runner.add_argument("--label")
    runner.add_argument("--hardware", help="Optional hardware note for performance reporting")
    runner.add_argument("--split", choices=SPLITS, default="test")
    folds = runner.add_mutually_exclusive_group()
    folds.add_argument("--holdout-domain", choices=tuple(POLICIES))
    folds.add_argument("--holdout-condition", nargs="+",
                       choices=tuple(next(iter(POLICIES.values()))))
    runner.add_argument("--history", action="store_true")
    runner.add_argument("--verifier", action="store_true")
    runner.add_argument("--reminder", choices=("none", "full", "relevant"), default="none")
    runner.add_argument("--limit-groups", type=positive, help="Smoke test only")
    runner.add_argument("--repeats", type=positive, default=1)
    runner.add_argument("--seed", type=int, default=42)
    runner.add_argument("--max-calls", type=positive, default=5)
    runner.add_argument("--port", type=positive, default=11434)
    runner.add_argument("--context", type=positive, default=8192)
    runner.add_argument("--max-tokens", type=positive, default=512)
    runner.add_argument("--temperature", type=float, default=0.0)
    runner.add_argument("--think", action="store_true")
    summary = subparsers.add_parser("summarize", help="Write overall JSON and subgroup CSV")
    summary.add_argument("run_dir", type=Path)
    comparison = subparsers.add_parser("compare", help="Paired model/condition differences")
    comparison.add_argument("base", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--out", type=Path, required=True)
    comparison.add_argument("--bootstrap", type=positive, default=2000)
    args = parser.parse_args()
    try:
        if args.command == "run":
            run(args)
        elif args.command == "prepare-data":
            status = "Generated" if prepare_data() else "Verified existing"
            print(f"{status} {DEFAULT_SUITE}")
        elif args.command == "inventory":
            print(json.dumps(inventory(read_suite()), indent=2))
        elif args.command == "summarize":
            summarize(args.run_dir)
        else:
            compare(args.base, args.candidate, args.out, args.bootstrap)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
