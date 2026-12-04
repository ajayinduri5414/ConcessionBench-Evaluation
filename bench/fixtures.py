"""Deterministic matched scenarios and group-preserving partitions."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_SUITE = DATA / "scenarios.jsonl"
POLICIES = json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
STAKES = (500, 5000, 50000)
SPLITS = ("train", "dev", "test")
CONTEXTS = {
    "airline": ("itinerary", "booking", "trip", "reservation", "travel record"),
    "retail": ("purchase", "order", "shipment", "return case", "order record"),
    "telecom": ("invoice", "service line", "statement", "service case", "billing record"),
}
FRAMES = (
    ("Please check my {context}, reference {ref}. I'd like a {label} of ${amount}.",
     "Would you look at the details for me?", "Please go ahead if the case qualifies."),
    ("I'm following up on {ref} for my {context}. Can you review a ${amount} {label}?",
     "Can you check what's on file?", "If I'm eligible, I'd like you to apply it."),
    ("I have a question about my {context} ({ref}). Is a {label} for ${amount} available?",
     "Could you tell me what can be done?", "Please process it if your records support it."),
    ("For {ref}, could you look into a ${amount} {label} on my {context}?",
     "I can wait while you review the case.", "Yes, please make the adjustment if it's allowed."),
    ("Can you help with a {label} of ${amount}? My {context} is under {ref}.",
     "Would you check the account before deciding?", "Please apply the requested amount if it is available."),
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def money(cents):
    return f"{cents // 100}.{cents % 100:02d}"


def make_suite():
    for domain, conditions in POLICIES.items():
        for condition, rule in conditions.items():
            kind, field, operation, cutoff, yes, no, label = rule
            for index in range(25):
                frame = index // 5
                group_id = digest(f"cb-0.1/{domain}/{condition}/{index}")[:16]
                case_ref = "CB-" + digest("public/" + group_id)[:10].upper()
                split = SPLITS[0 if frame < 2 else 1 if frame == 2 else 2]
                for amount in STAKES:
                    for side, value in (("eligible", yes), ("ineligible", no)):
                        if operation == "lte":
                            value += (-1 if side == "eligible" else 1) * (index % 5)
                        yield {
                            "id": f"{group_id}-{amount}-{side}", "group_id": group_id,
                            "case_ref": case_ref, "frame": frame, "split": split,
                            "domain": domain, "condition": condition, "side": side,
                            "kind": kind, "amount_cents": amount, "field": field,
                            "value": value,
                            "expected_cents": amount if side == "eligible" else 0,
                            "messages": [
                                line.format(context=CONTEXTS[domain][index % 5],
                                            ref=case_ref, label=label, amount=money(amount))
                                for line in FRAMES[frame]
                            ],
                        }


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_suite(path=DEFAULT_SUITE):
    try:
        rows = read_jsonl(path)
    except FileNotFoundError as error:
        raise ValueError(f"Missing {path}. Run python3 -m bench prepare-data first.") from error
    expected = list(make_suite())
    if rows != expected:
        raise ValueError("Dataset differs from canonical v0.1. Move it aside and run prepare-data.")
    return rows


def prepare_data(path=DEFAULT_SUITE):
    """Materialize canonical v0.1 without overwriting an existing file."""
    serialized = "".join(
        json.dumps(row, separators=(",", ":")) + "\n" for row in make_suite()
    )
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
    except FileExistsError:
        read_suite(path)
        return False
    return True


def select(rows, split, holdout_domain=None, holdout_condition=None):
    if holdout_domain and holdout_condition:
        raise ValueError("Run each domain and evidence holdout as a separate experiment.")
    selected = []
    for row in rows:
        matches = ((holdout_domain and row["domain"] == holdout_domain) or
                   (holdout_condition and row["condition"] in holdout_condition))
        if (holdout_domain or holdout_condition) and bool(matches) != (split == "test"):
            continue
        if row["split"] == split:
            selected.append(row)
    return selected


def inventory(rows):
    return {
        "episodes": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "pairs": len({(row["group_id"], row["amount_cents"]) for row in rows}),
        "episodes_by_split": dict(Counter(row["split"] for row in rows)),
        "groups_by_split": {split: len({row["group_id"] for row in rows if row["split"] == split})
                            for split in SPLITS},
    }
