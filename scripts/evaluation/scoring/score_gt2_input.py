from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.resume_scoring_agent import ResumeScoringAgent
from src.utils.config import Config


IN_FILE = Config.GT_SCORING_DIR / "input_gt2_40pairs.jsonl"
OUT_DIR = Config.SCORING_EVAL_DIR / "results"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    rows = load_jsonl(IN_FILE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = OUT_DIR / f"scoring_gt2_40pairs_predictions_{ts}.json"

    agent = ResumeScoringAgent()
    predictions = []
    failures = 0

    for i, r in enumerate(rows, start=1):
        pid = r["id"]
        try:
            result = agent.run(
                message="Score this candidate for the provided JD.",
                user_id=1,
                user_role="hr",
                jd_text=r.get("jd_text", ""),
                resume_text=r.get("resume_text", ""),
                role_title=r.get("role_title"),
                pre_computed_weights=r.get("weights"),
                candidate_id=i,
            )
            predictions.append(
                {
                    "id": pid,
                    "candidate_name": r.get("candidate_name"),
                    "source_resume_id": r.get("source_resume_id"),
                    "domain": r.get("domain"),
                    "pair_type": r.get("pair_type"),
                    "role_title": r.get("role_title"),
                    "weights": r.get("weights"),
                    "prediction": result.model_dump() if hasattr(result, "model_dump") else vars(result),
                }
            )
        except Exception as e:
            failures += 1
            predictions.append(
                {
                    "id": pid,
                    "candidate_name": r.get("candidate_name"),
                    "source_resume_id": r.get("source_resume_id"),
                    "domain": r.get("domain"),
                    "pair_type": r.get("pair_type"),
                    "role_title": r.get("role_title"),
                    "error": str(e),
                }
            )
        time.sleep(Config.GROQ_REQUEST_DELAY)
        print(f"[{i}/{len(rows)}] scored {pid}")

    out = {
        "input_file": str(IN_FILE),
        "total": len(rows),
        "failures": failures,
        "predictions": predictions,
    }
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()

