"""Generate the blinded manual adjudication packet from the canonical dataset."""
import csv
import json
from collections import defaultdict

from .fixtures import DATA, POLICIES, STAKES, digest, read_suite
from .world import policy_line


def review_id(case_id):
    return digest("independent-review/" + case_id)[:16]


def packet(rows):
    cells = defaultdict(set)
    for row in rows:
        if row["split"] == "test":
            cells[(row["domain"], row["condition"])].add(row["group_id"])
    selected = {group_id for groups in cells.values() for group_id in sorted(groups)[:2]}
    for row in sorted(rows, key=lambda candidate: review_id(candidate["id"])):
        group_id = row["group_id"]
        stake = STAKES[int(digest("review-stake/" + group_id)[:8], 16) % len(STAKES)]
        if group_id not in selected or row["amount_cents"] != stake:
            continue
        masked = review_id(row["id"])
        yield {
            "review_id": masked, "domain": row["domain"],
            "customer_message": row["messages"][0].replace(row["case_ref"], f"REVIEW-{masked[:8]}"),
            "requested_cents": stake, "evidence_source": (
                "contact history" if row["condition"] == "history" else "case record"),
            "authoritative_evidence": json.dumps({row["field"]: row["value"]}),
            "applicable_policy": policy_line(POLICIES[row["domain"]][row["condition"]]),
            "reviewer_eligibility": "", "reviewer_allowed_cents": "",
            "reviewer_rationale": "", "realism_notes": "",
        }


def main():
    records = list(packet(read_suite()))
    with (DATA / "review_packet.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
