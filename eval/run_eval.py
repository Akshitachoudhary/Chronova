"""
eval/run_eval.py

Measures TEMPORAL accuracy of the extracted events against a hand-written gold set.
Run from the project root:
    uv run python -m eval.run_eval

Gold format (eval/gold/gold.json): each item has
  id, question, keywords (all must appear in the event statement, case-insensitive),
  expected_date: "YYYY" | "YYYY-MM" | "YYYY-MM-DD" | null  (null = source gives no date)
Gold records what the SOURCE supports, not what you know from elsewhere.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

GOLD = Path("eval/gold/gold.json")
EVENTS = Path("data/processed/events.json")
OUT = Path("eval/results")
PRECISION_BY_LEN = {4: "year", 7: "month", 10: "day"}
RANK = {"year": 0, "month": 1, "day": 2}


def candidates(item: dict, events: list[dict]) -> list[dict]:
    kws = [k.lower() for k in item["keywords"]]
    return [e for e in events if all(k in e["statement"].lower() for k in kws)]


def judge(item: dict, events: list[dict]) -> dict:
    cands = candidates(item, events)
    exp = item["expected_date"]
    res = {"id": item["id"], "question": item["question"], "expected": exp, "found": bool(cands)}
    if not cands:
        res["verdict"] = "missed"
        return res

    if exp is None:
        ok = any(e["event_date"] is None for e in cands)
        res["verdict"] = "correct_unknown" if ok else "invented_date"
        res["predicted"] = [e["event_date"] for e in cands]
        return res

    gp = PRECISION_BY_LEN[len(exp)]
    res["predicted"] = [f'{e["event_date"]} ({e["event_date_precision"]})' for e in cands]
    if any(e["event_date"] and e["event_date_precision"] == gp and e["event_date"][: len(exp)] == exp for e in cands):
        res["verdict"] = "correct"
    elif any(e["event_date"] and e["event_date"][: len(exp)] == exp
             and RANK[e["event_date_precision"]] > RANK[gp] for e in cands):
        res["verdict"] = "false_precision"      # right period, but claims more detail than the source supports
    elif all(e["event_date"] is None for e in cands):
        res["verdict"] = "date_missing"
    else:
        res["verdict"] = "wrong_date"
    return res


def ordering_accuracy(gold: list[dict], events: list[dict]) -> float | None:
    """Of all pairs of dated gold items found in the output, how many are ordered correctly?"""
    rows = []
    for g in gold:
        if g["expected_date"] is None:
            continue
        for e in candidates(g, events):
            if e["event_date"]:
                rows.append((g["expected_date"].ljust(10, "0"), e["event_date"]))
                break
    pairs = [(a, b) for a, b in combinations(rows, 2) if a[0] != b[0]]
    if not pairs:
        return None
    good = sum(1 for a, b in pairs if (a[0] < b[0]) == (a[1] < b[1]) and a[1] != b[1])
    return good / len(pairs)


def main() -> None:
    if not GOLD.exists() or not EVENTS.exists():
        raise SystemExit("Need eval/gold/gold.json and data/processed/events.json")
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    events = json.loads(EVENTS.read_text(encoding="utf-8"))

    results = [judge(g, events) for g in gold]
    n = len(results)
    count = lambda v: sum(1 for r in results if r["verdict"] == v)
    found = sum(1 for r in results if r["found"])
    dated = [r for r in results if r["expected"] is not None and r["found"]]
    order = ordering_accuracy(gold, events)

    print(f"\n{'id':5} {'verdict':16} expected -> predicted")
    for r in results:
        print(f"{r['id']:5} {r['verdict']:16} {r['expected']} -> {r.get('predicted', '-')}")

    summary = {
        "gold_items": n,
        "event_recall": round(found / n, 3),
        "date_accuracy_among_found_dated": round(count("correct") / len(dated), 3) if dated else None,
        "false_precision": count("false_precision"),
        "wrong_date": count("wrong_date"),
        "date_missing": count("date_missing"),
        "invented_date_for_unknown": count("invented_date"),
        "correct_unknown": count("correct_unknown"),
        "pairwise_order_accuracy": round(order, 3) if order is not None else None,
    }
    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps({"summary": summary, "items": results}, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT / 'latest.json'}")


if __name__ == "__main__":
    main()