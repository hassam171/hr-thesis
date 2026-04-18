"""
LangGraph Visualization Script
Generates graph flow diagrams — NO LLM required (reads compiled graph structure only).

Usage:
    python scripts/tools/visualize_graph.py

Outputs:
    1. ASCII diagram in terminal
    2. Mermaid code (paste at mermaid.live for clean web diagram)
    3. architecture_diagram.png (if pygraphviz installed)

Author: Hassam Kafeel
"""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.graph.main_graph import get_compiled_graph


def main():
    print("Building LangGraph structure (no LLM calls)...")
    graph = get_compiled_graph()
    g = graph.get_graph()

    # ── Option 1: ASCII in terminal ───────────────────────────────────────────
    print("\n" + "="*60)
    print("ASCII FLOW DIAGRAM")
    print("="*60)
    print(g.draw_ascii())

    # ── Option 2: Mermaid code ────────────────────────────────────────────────
    mermaid_code = g.draw_mermaid()
    print("\n" + "="*60)
    print("MERMAID CODE — paste at https://mermaid.live")
    print("="*60)
    print(mermaid_code)

    # Save mermaid to file
    mermaid_file = ROOT / "architecture_diagram.md"
    mermaid_file.write_text(f"```mermaid\n{mermaid_code}\n```", encoding="utf-8")
    print(f"\nMermaid code saved to: {mermaid_file}")

    # ── Option 3: PNG ─────────────────────────────────────────────────────────
    png_file = ROOT / "architecture_diagram.png"
    try:
        g.draw_mermaid_png(output_file_path=str(png_file))
        print(f"PNG saved to: {png_file}")
    except Exception as e:
        print(f"\nPNG generation skipped: {e}")
        print("To generate PNG, install: pip install pygraphviz")
        print("Or open the Mermaid code at https://mermaid.live and export from there.")


if __name__ == "__main__":
    main()
