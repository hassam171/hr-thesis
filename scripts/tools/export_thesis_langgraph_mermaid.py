"""
Export thesis-ready LangGraph Mermaid assets (finance branch removed).

Outputs:
  docs/thesis/figures/langgraph/langgraph_overview_no_finance.mmd
  docs/thesis/figures/langgraph/langgraph_overview_no_finance.md
  docs/thesis/figures/langgraph/langgraph_overview_no_finance.png
"""

from __future__ import annotations

import base64
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "thesis" / "figures" / "langgraph"
OUT_DIR.mkdir(parents=True, exist_ok=True)


MERMAID = """---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    intent(intent)
    auth(auth)
    slot_check(slot_check)
    leave(leave)
    resume(resume)
    bias(bias)
    explain(explain)
    correction(correction)
    hr_pipeline(hr_pipeline)
    project(project)
    general(general)
    scoring_fanout(scoring_fanout)
    parallel_weight(parallel_weight)
    parallel_extract(parallel_extract)
    scoring(scoring)
    route_intent(route_intent)
    __end__([<p>__end__</p>]):::last
    __start__ --> intent;
    auth -. &nbsp;end&nbsp; .-> __end__;
    auth -.-> slot_check;
    intent --> auth;
    parallel_extract --> scoring;
    parallel_weight --> scoring;
    route_intent -.-> bias;
    route_intent -.-> correction;
    route_intent -.-> explain;
    route_intent -.-> general;
    route_intent -.-> hr_pipeline;
    route_intent -.-> leave;
    route_intent -.-> project;
    route_intent -.-> resume;
    route_intent -.-> scoring_fanout;
    scoring_fanout --> parallel_extract;
    scoring_fanout --> parallel_weight;
    slot_check -. &nbsp;end&nbsp; .-> __end__;
    slot_check -. &nbsp;route&nbsp; .-> route_intent;
    bias --> __end__;
    correction --> __end__;
    explain --> __end__;
    general --> __end__;
    hr_pipeline --> __end__;
    leave --> __end__;
    project --> __end__;
    resume --> __end__;
    scoring --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
"""


def save_text_assets() -> tuple[Path, Path]:
    mmd_path = OUT_DIR / "langgraph_overview_no_finance.mmd"
    md_path = OUT_DIR / "langgraph_overview_no_finance.md"
    mmd_path.write_text(MERMAID, encoding="utf-8")
    md_path.write_text(f"# LangGraph Overview (No Finance)\n\n```mermaid\n{MERMAID}\n```\n", encoding="utf-8")
    return mmd_path, md_path


def save_png() -> Path:
    png_path = OUT_DIR / "langgraph_overview_no_finance.png"
    payload = base64.urlsafe_b64encode(MERMAID.encode("utf-8")).decode("ascii")
    url = f"https://mermaid.ink/img/{payload}?type=png"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    png_path.write_bytes(response.content)
    return png_path


if __name__ == "__main__":
    mmd_file, md_file = save_text_assets()
    print(f"Saved: {mmd_file}")
    print(f"Saved: {md_file}")
    try:
        png_file = save_png()
        print(f"Saved: {png_file}")
    except Exception as exc:
        print(f"PNG export failed (you still have Mermaid sources): {exc}")
