"""
Interactive Weight Assignment Agent — Manual Test

Paste any job description (LinkedIn, manual, etc.) and see the agent
assign weights in real time. Shows retrieved few-shots, distances, and
the final weight table.

Usage:
    python scripts/run_weight_agent.py

Then:
    1. Paste your JD text at the prompt
    2. Type  ---END---  on a new line to submit
    3. See weights + diagnostics

Author: Hassam Kafeel
"""

import sys
from pathlib import Path

# Windows console: force UTF-8 so box-drawing chars don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.vector_store.chroma_manager import ChromaManager


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║         Weight Assignment Agent — Interactive Test           ║
║         Model : {model:<42}║
║         Threshold : {threshold:<38}║
╚══════════════════════════════════════════════════════════════╝
""".format(model=Config.OLLAMA_MODEL, threshold=str(Config.RELEVANCE_THRESHOLD))


def read_jd_from_stdin() -> str:
    print("Paste your JD text below.")
    print("Type  ---END---  on a new line when finished.\n")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "---END---":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def preview_retrieval(jd_text: str) -> None:
    """Show what ChromaDB would retrieve before calling the LLM."""
    print("\n── Retrieval Preview ─────────────────────────────────────────")
    chroma = ChromaManager()

    # Show ALL top-5 candidates (including filtered ones)
    raw = chroma._collection.query(query_texts=[jd_text], n_results=5)
    ids       = raw["ids"][0]
    metas     = raw["metadatas"][0]
    distances = raw["distances"][0]

    for doc_id, meta, dist in zip(ids, metas, distances):
        within = dist <= Config.RELEVANCE_THRESHOLD
        marker = "✓ USED" if within else "✗ FILTERED (too dissimilar)"
        print(
            f"  [{marker}]  {doc_id}  {meta['role_title']}"
            f"  ({meta['seniority']}, {meta['domain']})"
            f"  dist={dist:.3f}"
        )
    print()


def main() -> None:
    print(BANNER)

    # Read JD
    jd_text = read_jd_from_stdin()

    if not jd_text:
        print("ERROR: No JD text provided. Exiting.")
        sys.exit(1)

    print(f"\n── JD received ({len(jd_text)} chars) ─────────────────────────────")

    # Show retrieval diagnostics
    preview_retrieval(jd_text)

    # Run agent
    print("── Running agent ─────────────────────────────────────────────")
    agent = WeightAssignAgent()

    try:
        result = agent.run(jd_text)
    except RuntimeError as exc:
        print(f"\n  AGENT FAILED: {exc}")
        sys.exit(1)

    # Print result
    print(f"\n{result}\n")

    # Breakdown
    print("── Section breakdown ─────────────────────────────────────────")
    total = sum(result.weights.to_dict().values())
    for section, value in result.weights.to_dict().items():
        bar = "█" * int(value * 4)
        print(f"  {section:<20} {value:>4}  {bar}")
    print(f"  {'TOTAL':<20} {total:>4}")

    if result.few_shots_used == 0:
        print(
            "\n  NOTE: No relevant few-shots found for this JD.\n"
            "  Weights were assigned using rubric + company policy only.\n"
            "  This is expected for domains not represented in the few-shot set."
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
