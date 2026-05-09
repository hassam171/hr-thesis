"""Pick 10 PDF-backed pairs (3 HR, 5 IT, 2 finance) with strong GT agreement for consistency runs."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMBINED = ROOT / "evaluations" / "scoring" / "results" / "final_bundle" / "scoring_eval_107pairs_few_shot_combined.json"
OUT_IDS = ROOT / "evaluations" / "scoring" / "results" / "final_bundle" / "consistency_10_pdf_pair_ids.json"

IT_DOMAINS = frozenset(
    {"python", "mern_stack", "computer_vision", "data_science", "nlp", "java", "devops", "data_engineering"}
)


def domain_top(domain: str) -> str | None:
    d = (domain or "").lower().strip()
    if d == "hr":
        return "hr"
    if d == "finance":
        return "finance"
    if d in IT_DOMAINS:
        return "it"
    return None


def main() -> None:
    data = json.loads(COMBINED.read_text(encoding="utf-8"))
    cands: list[tuple[float, str, str, str]] = []
    for r in data["per_pair"]:
        if r.get("error") or r.get("pred_overall") is None or r.get("gt_overall") is None:
            continue
        pdf = (r.get("mapped_pdf_path") or "").strip().strip('"')
        if not pdf:
            continue
        if not Path(pdf).exists():
            continue
        err = abs(float(r["pred_overall"]) - float(r["gt_overall"]))
        if r.get("pred_fit_level") != r.get("gt_fit"):
            continue
        if err > 0.35:
            continue
        dt = domain_top(str(r.get("domain", "")))
        if dt is None:
            continue
        cands.append((err, r["pair_id"], dt, r.get("candidate_name", "")))

    cands.sort()
    by_dt: dict[str, list[tuple[float, str, str, str]]] = defaultdict(list)
    for t in cands:
        by_dt[t[2]].append(t)

    need = [("hr", 3), ("it", 5), ("finance", 2)]
    selected: list[str] = []
    for dt, n in need:
        pool = by_dt.get(dt, [])
        for item in pool[:n]:
            selected.append(item[1])

    if len(selected) < 10:
        # relax: allow fit within-1 band, err <= 0.6
        cands2: list[tuple[float, str, str, str]] = []
        for r in data["per_pair"]:
            if r.get("error") or r.get("pred_overall") is None or r.get("gt_overall") is None:
                continue
            pdf = (r.get("mapped_pdf_path") or "").strip().strip('"')
            if not pdf or not Path(pdf).exists():
                continue
            err = abs(float(r["pred_overall"]) - float(r["gt_overall"]))
            if err > 0.6:
                continue
            dt = domain_top(str(r.get("domain", "")))
            if dt is None:
                continue
            cands2.append((err, r["pair_id"], dt, r.get("candidate_name", "")))
        cands2.sort()
        by2: dict[str, list] = defaultdict(list)
        for t in cands2:
            by2[t[2]].append(t)
        selected = []
        for dt, n in need:
            for item in by2.get(dt, [])[:n]:
                selected.append(item[1])

    if len(selected) < 10:
        # final fill: best remaining IT PDF pairs (err <= 1.2, exact fit)
        have = set(selected)
        extra: list[tuple[float, str]] = []
        for r in data["per_pair"]:
            if r.get("pair_id") in have:
                continue
            if r.get("error") or r.get("pred_overall") is None or r.get("gt_overall") is None:
                continue
            if domain_top(str(r.get("domain", ""))) != "it":
                continue
            pdf = (r.get("mapped_pdf_path") or "").strip().strip('"')
            if not pdf or not Path(pdf).exists():
                continue
            if r.get("pred_fit_level") != r.get("gt_fit"):
                continue
            err = abs(float(r["pred_overall"]) - float(r["gt_overall"]))
            if err > 1.2:
                continue
            extra.append((err, r["pair_id"]))
        extra.sort()
        for _, pid in extra:
            if len(selected) >= 10:
                break
            selected.append(pid)

    OUT_IDS.write_text(json.dumps({"pair_ids": selected, "n": len(selected)}, indent=2), encoding="utf-8")
    print(json.dumps({"pair_ids": selected, "n": len(selected)}, indent=2))


if __name__ == "__main__":
    main()
