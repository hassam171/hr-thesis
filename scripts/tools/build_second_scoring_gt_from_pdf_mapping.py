from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PDF_MAPPING_CSV = ROOT / "data" / "ground_truth" / "scoring" / "pdf_candidate_mapping_template.csv"
PAIR_TO_JSON_CSV = ROOT / "data" / "extracted_resumes" / "pair_id_to_extracted_json.csv"

SCORING_TEST = ROOT / "data" / "ground_truth" / "scoring" / "test.jsonl"
SCORING_INPUT = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
WEIGHT_GT = ROOT / "data" / "ground_truth" / "weight_assignment" / "test.jsonl"

OUT_RESUME_JSONL = ROOT / "data" / "ground_truth" / "resume_extraction" / "scoring_v2_resume_sections_only_missing_ids.jsonl"
OUT_SCORING_JSONL = ROOT / "data" / "ground_truth" / "scoring" / "input_v2_only_missing_ids.jsonl"
OUT_REPORT_JSON = ROOT / "data" / "ground_truth" / "scoring" / "input_v2_only_missing_ids_report.json"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _load_existing_scoring_ids() -> set[str]:
    existing: set[str] = set()
    for rec in _read_jsonl(SCORING_TEST):
        rid = str(rec.get("id", "")).strip()
        if rid:
            existing.add(rid)
    for rec in _read_jsonl(SCORING_INPUT):
        rid = str(rec.get("id", "")).strip()
        if rid:
            existing.add(rid)
    return existing


def _load_pair_json_map() -> dict[str, Path]:
    out: dict[str, Path] = {}
    with PAIR_TO_JSON_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pair_id = str(row.get("pair_id", "")).strip()
            src = str(row.get("source_json", "")).strip()
            if pair_id and src:
                out[pair_id] = Path(src)
    return out


def _load_jd_weights_by_role() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for rec in _read_jsonl(WEIGHT_GT):
        role = str(rec.get("role_title", "")).strip().lower()
        if not role:
            continue
        out[role] = {
            "jd_text": rec.get("jd_text", ""),
            "weights": rec.get("weights", {}),
            "domain": rec.get("domain", ""),
        }
    return out


def _load_jd_weights_by_id_or_role() -> tuple[dict[str, dict], dict[str, dict]]:
    by_id: dict[str, dict] = {}
    by_role: dict[str, dict] = {}
    for rec in _read_jsonl(SCORING_INPUT):
        rid = str(rec.get("id", "")).strip()
        role = str(rec.get("role_title", "")).strip().lower()
        payload = {
            "jd_text": rec.get("jd_text", ""),
            "weights": rec.get("weights", {}),
            "domain": rec.get("domain", ""),
            "role_title": rec.get("role_title", ""),
        }
        if rid:
            by_id[rid] = payload
        if role and role not in by_role:
            by_role[role] = payload
    return by_id, by_role


def _sections_to_text(sections: dict) -> str:
    parts: list[str] = []

    bi = sections.get("basic_info") or {}
    if bi:
        name = bi.get("name", "")
        email = bi.get("email", "")
        phone = bi.get("phone", "")
        links = " | ".join(filter(None, [bi.get("linkedin", ""), bi.get("github", "")]))
        header = str(name).strip()
        contact = " | ".join(filter(None, [str(email).strip(), str(phone).strip(), links.strip()]))
        if contact:
            header = f"{header}\n{contact}" if header else contact
        if header:
            parts.append(header)

    ed = sections.get("education") or {}
    parts.append("\nEDUCATION")
    for deg in (ed.get("degrees") or []):
        degree = str(deg.get("degree", "")).strip() or str(deg.get("title", "")).strip()
        field = str(deg.get("field", "")).strip()
        inst = str(deg.get("institution", "")).strip()
        year = str(deg.get("year", "")).strip() or str(deg.get("end_year", "")).strip()
        line = " ".join(x for x in [degree, field] if x).strip()
        if inst:
            line = f"{line} — {inst}" if line else inst
        if year:
            line = f"{line} ({year})" if line else year
        if line:
            parts.append(f"  {line}")
    for cert in (ed.get("certifications") or []):
        if isinstance(cert, dict):
            name = cert.get("name", "")
            issuer = cert.get("issuer", "")
            year = cert.get("year", "")
            c = " — ".join(x for x in [str(name).strip(), str(issuer).strip(), str(year).strip()] if x)
            if c:
                parts.append(f"  Certification: {c}")
        else:
            s = str(cert).strip()
            if s:
                parts.append(f"  Certification: {s}")

    ex = sections.get("experience") or {}
    parts.append("\nEXPERIENCE")
    for job in (ex.get("jobs") or []):
        title = str(job.get("title", "")).strip()
        company = str(job.get("company", "")).strip()
        start = str(job.get("start", "")).strip()
        end = str(job.get("end", "")).strip()
        period = " - ".join(x for x in [start, end] if x)
        line = f"{title} — {company}".strip(" —")
        if period:
            line = f"{line} ({period})"
        if line:
            parts.append(f"  {line}")
        for b in (job.get("bullets") or [])[:6]:
            sb = str(b).strip()
            if sb:
                parts.append(f"    - {sb}")

    sk = sections.get("skills") or {}
    parts.append("\nSKILLS")
    for key in ("technical", "tools", "soft", "languages"):
        vals = sk.get(key) or []
        if vals:
            joined = ", ".join(str(v).strip() for v in vals if str(v).strip())
            if joined:
                parts.append(f"  {key}: {joined}")

    se = sections.get("self_evaluation") or {}
    parts.append("\nSELF EVALUATION")
    if isinstance(se, dict):
        text = str(se.get("text", "")).strip()
        if text:
            parts.append(f"  {text}")

    return "\n".join(parts).strip()


def main() -> None:
    existing_ids = _load_existing_scoring_ids()
    pair_json_map = _load_pair_json_map()
    by_input_id, by_input_role = _load_jd_weights_by_id_or_role()
    by_weight_role = _load_jd_weights_by_role()

    resume_rows: list[dict] = []
    scoring_rows: list[dict] = []
    skipped_existing: list[str] = []
    skipped_missing_extract: list[str] = []
    skipped_missing_jd: list[str] = []

    with PDF_MAPPING_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pair_id = str(row.get("pair_id", "")).strip()
            if not pair_id:
                continue

            # Required by user: new scoring JSONL includes only IDs not already present
            if pair_id in existing_ids:
                skipped_existing.append(pair_id)
                continue

            candidate_name = str(row.get("candidate_name", "")).strip()
            role_title = str(row.get("jd_role", "")).strip()
            domain = str(row.get("domain", "")).strip()

            src_json = pair_json_map.get(pair_id)
            if not src_json or not src_json.exists():
                skipped_missing_extract.append(pair_id)
                continue

            data = json.loads(src_json.read_text(encoding="utf-8"))
            sections = data.get("sections", {})
            if not isinstance(sections, dict):
                sections = {}

            # Build resume extraction v2 row first (ID-aligned)
            resume_rows.append(
                {
                    "id": pair_id,
                    "candidate_name": candidate_name,
                    "domain": domain,
                    "role_title": role_title,
                    "source_json": str(src_json),
                    "sections": sections,
                }
            )

            # Resolve JD text + weights (prefer exact id in scoring input, then role in scoring input, then weight GT)
            jd_payload = by_input_id.get(pair_id)
            if jd_payload is None:
                jd_payload = by_input_role.get(role_title.lower())
            if jd_payload is None:
                jd_payload = by_weight_role.get(role_title.lower())

            if jd_payload is None:
                skipped_missing_jd.append(pair_id)
                continue

            scoring_rows.append(
                {
                    "id": pair_id,
                    "domain": domain,
                    "role_title": role_title,
                    "weights": jd_payload.get("weights", {}),
                    "jd_text": jd_payload.get("jd_text", ""),
                    "resume_text": _sections_to_text(sections),
                }
            )

    # Save outputs (new files only, no overwrite of existing GT)
    OUT_RESUME_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCORING_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with OUT_RESUME_JSONL.open("w", encoding="utf-8") as f:
        for rec in resume_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with OUT_SCORING_JSONL.open("w", encoding="utf-8") as f:
        for rec in scoring_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report = {
        "source_mapping_csv": str(PDF_MAPPING_CSV),
        "existing_scoring_id_count": len(existing_ids),
        "created_resume_rows": len(resume_rows),
        "created_scoring_rows": len(scoring_rows),
        "skipped_existing_count": len(skipped_existing),
        "skipped_missing_extract_count": len(skipped_missing_extract),
        "skipped_missing_jd_count": len(skipped_missing_jd),
        "skipped_existing_ids": skipped_existing,
        "skipped_missing_extract_ids": skipped_missing_extract,
        "skipped_missing_jd_ids": skipped_missing_jd,
        "out_resume_jsonl": str(OUT_RESUME_JSONL),
        "out_scoring_jsonl": str(OUT_SCORING_JSONL),
    }
    OUT_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

