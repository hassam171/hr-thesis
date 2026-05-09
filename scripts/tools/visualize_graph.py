"""
LangGraph visualization exporter for thesis diagrams.

Usage:
    python scripts/tools/visualize_graph.py

Outputs in /diagrams:
    - langgraph_ascii.txt
    - langgraph_mermaid.md            (raw auto-generated)
    - langgraph_structure.txt          (nodes + edges)
    - architecture_mermaid.md          (thesis-ready curated diagrams)
    - langgraph_mermaid.png            (best effort)
"""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    from src.graph.main_graph import get_compiled_graph
except ModuleNotFoundError as exc:
    print("Import error while loading graph modules.")
    print(f"Missing dependency: {exc}")
    print("Install dependencies first, e.g.:")
    print("  pip install -r requirements.txt")
    raise SystemExit(1)


def main():
    print("Building LangGraph structure (no LLM calls)...")
    graph = get_compiled_graph()
    g = graph.get_graph()
    out_dir = ROOT / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Option 1: ASCII in terminal ───────────────────────────────────────────
    print("\n" + "="*60)
    print("ASCII FLOW DIAGRAM")
    print("="*60)
    ascii_diagram = g.draw_ascii()
    print(ascii_diagram)
    (out_dir / "langgraph_ascii.txt").write_text(ascii_diagram, encoding="utf-8")

    # ── Option 2: Mermaid code ────────────────────────────────────────────────
    mermaid_code = g.draw_mermaid()
    print("\n" + "="*60)
    print("MERMAID CODE — paste at https://mermaid.live")
    print("="*60)
    print(mermaid_code)

    # Save raw mermaid
    raw_mermaid_file = out_dir / "langgraph_mermaid.md"
    raw_mermaid_file.write_text(
        "# LangGraph Auto-Generated Diagram\n\n```mermaid\n"
        f"{mermaid_code}\n```\n",
        encoding="utf-8",
    )
    print(f"\nRaw Mermaid saved to: {raw_mermaid_file}")

    # Save structure dump
    structure_file = out_dir / "langgraph_structure.txt"
    structure_file.write_text(str(g), encoding="utf-8")
    print(f"Graph structure saved to: {structure_file}")

    # ── Option 3: PNG ─────────────────────────────────────────────────────────
    png_file = out_dir / "langgraph_mermaid.png"
    try:
        g.draw_mermaid_png(output_file_path=str(png_file))
        print(f"PNG saved to: {png_file}")
    except Exception as e:
        print(f"\nPNG generation skipped: {e}")
        print("Tip: export from https://mermaid.live or install image dependencies.")
        print("Or open the Mermaid code at https://mermaid.live and export from there.")


if __name__ == "__main__":
    main()
