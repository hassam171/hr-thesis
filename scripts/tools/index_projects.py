"""
Index all project documents into ChromaDB for the ProjectManagementAgent.

Run this once before using the project agent or running evaluations.

Usage:
    python scripts/tools/index_projects.py
    python scripts/tools/index_projects.py --force   # re-index even if already done

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.project_agent import ProjectManagementAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Index project documents into ChromaDB")
    parser.add_argument("--force", action="store_true", help="Re-index even if already done")
    args = parser.parse_args()

    print("Indexing project documents into ChromaDB...")
    agent = ProjectManagementAgent()
    n = agent.index_projects(force=args.force)

    if n == 0:
        print("Already indexed (use --force to re-index).")
    else:
        print(f"Done. {n} project documents indexed into 'project_documents' collection.")


if __name__ == "__main__":
    main()
