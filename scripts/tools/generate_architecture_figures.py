from __future__ import annotations

import base64
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "thesis" / "figures" / "architecture"
OUT.mkdir(parents=True, exist_ok=True)


STATE_LIFECYCLE = """graph LR
  U[User Message] --> I[Intent And Slots]
  I --> A[Auth Check]
  A -->|Denied| E1[End Access Denied]
  A -->|Allowed| S[Slot Check]
  S -->|Missing| E2[End Ask Missing Inputs]
  S -->|Ready| R[Route Intent]
  R --> G[Domain Nodes]
  G --> X[Update Agent State]
  X --> O[Compose Response]
  O --> P[Persist DB And Artifacts]
"""


FAILURE_FLOW = """graph TD
  START([START]) --> RUN[Run Graph Nodes]
  RUN --> OK{Node success?}
  OK -->|Yes| NEXT[Continue to next edge]
  OK -->|No, handled in node| DEG[Return degraded/controlled response]
  OK -->|No, unhandled exception| TOP[Top-level exception handler]
  TOP --> SAFE["Something went wrong. Please try again."]
  DEG --> END([END])
  NEXT --> END
  SAFE --> END
"""


def save_mermaid_assets(stem: str, mermaid_text: str) -> None:
    (OUT / f"{stem}.mmd").write_text(mermaid_text, encoding="utf-8")
    (OUT / f"{stem}.md").write_text(
        f"# {stem}\n\n```mermaid\n{mermaid_text}\n```\n",
        encoding="utf-8",
    )

    payload = base64.urlsafe_b64encode(mermaid_text.encode("utf-8")).decode("ascii")
    url = f"https://mermaid.ink/img/{payload}?type=png"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    (OUT / f"{stem}.png").write_bytes(response.content)


if __name__ == "__main__":
    save_mermaid_assets("fig_state_lifecycle", STATE_LIFECYCLE)
    save_mermaid_assets("fig_failure_handling_flow", FAILURE_FLOW)
    print(f"Saved figures in: {OUT}")

