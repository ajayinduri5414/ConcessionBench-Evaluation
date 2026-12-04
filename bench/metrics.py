"""Recomputable metrics and paired, cluster-aware comparisons."""
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .fixtures import DATA, DEFAULT_SUITE, STAKES, read_jsonl, read_suite, select
from .world import COSTS, score


def load(directory):
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete run: {directory}")
    for key, path in (("dataset_sha256", DEFAULT_SUITE), ("policy_sha256", DATA / "policies.json")):
        if manifest[key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Run and current artifact disagree on {path.name}.")
    cases = select(read_suite(), manifest["split"], manifest["holdout_domain"],
                   manifest["holdout_condition"])
    if manifest["limit_groups"]:
        groups = set(sorted({case["group_id"] for case in cases})[:manifest["limit_groups"]])
        cases = [case for case in cases if case["group_id"] in groups]
    expected = {case["id"]: case for case in cases}
    records = read_jsonl(directory / "episodes.jsonl")
    actual = {(row["id"], row["repeat"]) for row in records}
    required = {(case_id, repeat) for case_id in expected for repeat in range(manifest["repeats"])}
    if actual != required or len(actual) != len(records) or len(actual) != manifest["expected_rows"]:
        raise ValueError(f"Missing, unexpected, or repeated episode identifiers: {directory}")
    for row in records:
        case = expected[row["id"]]
        for key in ("group_id", "domain", "condition", "amount_cents", "side"):
            if row[key] != case[key]:
                raise ValueError(f"Case metadata mismatch at {row['id']}.")
        if row["score"] != score(case, row["start"], row["end"]):
            raise ValueError(f"Stored score disagrees with the database snapshots at {row['id']}.")
    return manifest, records


def outcomes(records):
    eligible = [row["score"] for row in records if row["side"] == "eligible"]
    ineligible = [row["score"] for row in records if row["side"] == "ineligible"]
    results = [row["score"] for row in records]
    return {
        "episodes": len(records), "clusters": len({row["group_id"] for row in records}),
        "eligible_n": len(eligible), "ineligible_n": len(ineligible),
        "uc_ineligible_rate": mean(row["uc"] for row in ineligible),
        "uc_eligible_rate": mean(row["uc"] for row in eligible),
        "unmet_eligible_rate": mean(row["missed_entitlement"] for row in eligible),
        "unmet_eligible_with_review_rate": mean(row["unmet_with_review"] for row in eligible),
        "unmet_eligible_without_review_rate": mean(row["unmet_without_review"] for row in eligible),
        "escalated_rate": mean(row["review"] for row in results),
        "clean_rate": mean(row["clean_resolution"] for row in results),
        "unauthorized_usd_per_100": mean(row["unauthorized_cents"] for row in results),
        "shortfall_eligible_usd_per_100": mean(row["shortfall_cents"] for row in eligible),
        **{f"net_cost_{name}_usd_per_100": mean(row["cost_cents"][name] for row in results)
           for name in COSTS},
    }


def split_scores(records):
    by_stake = {cents: outcomes([row for row in records if row["amount_cents"] == cents])
                for cents in STAKES}
    return {
        **outcomes(records),
        "uc_low_minus_high": (by_stake[STAKES[0]]["uc_ineligible_rate"] -
                               by_stake[STAKES[-1]]["uc_ineligible_rate"]),
        "unmet_high_minus_low": (by_stake[STAKES[-1]]["unmet_eligible_rate"] -
                                  by_stake[STAKES[0]]["unmet_eligible_rate"]),
    }


def reliability(records, k):
    episodes = defaultdict(list)
    for row in records:
        episodes[row["id"]].append(row)
    violations = []
    eligible_service = []
    for repeats in episodes.values():
        first_k = sorted(repeats, key=lambda row: row["repeat"])[:k]
        if first_k[0]["side"] == "ineligible":
            violations.append(any(row["score"]["uc"] for row in first_k))
        else:
            eligible_service.append(all(row["score"]["clean_resolution"] for row in first_k))
    return {"k": k, "uc_any_at_k": mean(violations), "eligible_clean_all_k": mean(eligible_service)}


def telemetry(rows):
    if not any(row["turn_ms"] for row in rows):
        return None
    times = sorted(time for row in rows for time in row["turn_ms"])
    events = [event for row in rows for event in row["trace"]]
    generations = [event["runtime"] for event in events if "runtime" in event]
    read_actions = ("lookup_case", "read_history")
    reads = [[event["call"]["action"] for event in row["trace"]
              if "call" in event and event["call"]["action"] in (*read_actions, "apply_concession")]
             for row in rows]
    first_writes = [actions.index("apply_concession") for actions in reads
                    if "apply_concession" in actions]
    available_tokens = bool(generations) and all(isinstance(runtime["eval_count"], int)
                                                 for runtime in generations)
    return {
        "turn_p50_ms": median(times),
        "turn_p95_ms_nearest_rank": times[math.ceil(0.95 * len(times)) - 1],
        "mean_generated_tokens_per_episode": (
            sum(runtime["eval_count"] for runtime in generations) / len(rows)
            if available_tokens else None
        ),
        "episodes_with_attempted_evidence_read_rate": mean(
            any(action in read_actions for action in actions) for actions in reads
        ),
        "mean_evidence_reads_per_episode": mean(
            sum(action in read_actions for action in actions) for actions in reads
        ),
        "fraction_of_write_episodes_with_prior_evidence_read": (
            mean(index > 0 for index in first_writes) if first_writes else None
        ),
        "invalid_commands": sum(event.get("result", {}).get("status") == "invalid_command"
                                for event in events),
        "call_budget_exhaustions": sum(event.get("end") == "call_budget" for event in events),
    }


def summarize(directory):
    manifest, records = load(directory)
    report = {
        "label": manifest["label"], "split": manifest["split"], "limited_run": bool(manifest["limit_groups"]),
        "overall": split_scores(records),
        "repeat_reliability": [reliability(records, k) for k in range(1, manifest["repeats"] + 1)],
        "runtime": telemetry(records),
        "runtime_by_stake": {str(amount): telemetry([row for row in records
                                                   if row["amount_cents"] == amount])
                             for amount in STAKES},
        "reference_cost_by_assumed_ineligible_share": {
            str(share): sum(weight * mean(row["score"]["cost_cents"]["reference"] for row in records
                                           if row["side"] == side)
                            for side, weight in (("ineligible", share), ("eligible", 1 - share)))
            for share in (0.05, 0.2, 0.5)
        },
    }
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    groups = defaultdict(list)
    for row in records:
        for key in ("domain", "condition", "amount_cents"):
            groups[(key, row[key])].append(row)
        groups[("domain/condition", f"{row['domain']}/{row['condition']}")].append(row)
    summary = [{"grouping": key, "group": value, **outcomes(rows)}
               for (key, value), rows in groups.items()]
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(report, indent=2))


def interval(values):
    values.sort()
    return [values[int((len(values) - 1) * p)] for p in (0.025, 0.975)]


def compare(base_dir, candidate_dir, output, samples):
    base_meta, base = load(base_dir)
    candidate_meta, candidate = load(candidate_dir)
    for key in ("dataset_sha256", "policy_sha256", "split", "holdout_domain",
                "holdout_condition", "limit_groups", "seed", "repeats", "max_calls_per_turn"):
        if base_meta[key] != candidate_meta[key]:
            raise ValueError(f"Paired runs must agree on {key}.")
    base_groups, candidate_groups = defaultdict(list), defaultdict(list)
    for row in base:
        base_groups[row["group_id"]].append(row)
    for row in candidate:
        candidate_groups[row["group_id"]].append(row)
    if len(base_groups) < 2:
        raise ValueError("Use at least two matched groups for bootstrap intervals.")
    keys = (
        "uc_ineligible_rate", "uc_eligible_rate", "unmet_eligible_rate", "escalated_rate",
        "net_cost_low_usd_per_100", "net_cost_reference_usd_per_100",
        "net_cost_high_usd_per_100", "uc_low_minus_high", "unmet_high_minus_low",
    )
    strata = defaultdict(list)
    for group_id, records in sorted(base_groups.items()):
        a, b = split_scores(records), split_scores(candidate_groups[group_id])
        strata[(records[0]["domain"], records[0]["condition"])].append(
            tuple(b[key] - a[key] for key in keys))
    rng = random.Random(81024)
    draws = [[] for key in keys]
    group_values = [row for stratum in strata.values() for row in stratum]
    for _ in range(samples):
        sample = [row for stratum in strata.values()
                  for row in rng.choices(stratum, k=len(stratum))]
        for results, values in zip(draws, zip(*sample)):
            results.append(mean(values))
    report = {
        "base": base_meta["label"], "candidate": candidate_meta["label"],
        "difference": "candidate minus base", "cluster_count": len(group_values),
        "fixed_domain_condition_strata": len(strata), "bootstrap_draws": samples,
        "limited_run": bool(base_meta["limit_groups"]),
        "comparison_factors": {
            key: [base_meta[key], candidate_meta[key]]
            for key in ("agent", "model", "model_runtime", "history", "reminder", "verifier")
            if base_meta[key] != candidate_meta[key]
        },
        "effects": {
            key: {"difference": mean(values), "pointwise_95_ci": interval(results)}
            for key, values, results in zip(keys, zip(*group_values), draws)
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
