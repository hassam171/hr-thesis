"""
Split JD Dataset into Few-Shots and Test Set

Splits all_jds.jsonl into:
- few_shots.jsonl (first 15 JDs) - for agent training
- test_set.jsonl (last 20 JDs) - for evaluation

Author: Hassam Kafeel
Usage: python scripts/split_jd_dataset.py
"""

import json
from pathlib import Path


def split_dataset():
    """Split JD dataset into few-shots and test set."""

    print("=" * 70)
    print("SPLITTING JD DATASET")
    print("=" * 70)

    # Paths
    input_file = Path("data/datasets/job_descriptions/all_jds.jsonl")
    few_shots_file = Path("data/datasets/job_descriptions/few_shots.jsonl")
    test_set_file = Path("data/datasets/job_descriptions/test_set.jsonl")

    # Load all JDs
    print(f"\nLoading: {input_file}")
    jds = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                jds.append(json.loads(line))

    print(f"✅ Loaded {len(jds)} JDs")

    if len(jds) != 35:
        print(f"❌ Expected 35 JDs, got {len(jds)}")
        return

    # Split
    few_shots = jds[:15]  # First 15
    test_set = jds[15:]  # Last 20

    print(f"\n📂 Splitting:")
    print(f"  Few-shots: {len(few_shots)} JDs (jd_001 to jd_015)")
    print(f"  Test set: {len(test_set)} JDs (jd_016 to jd_035)")

    # Save few-shots
    print(f"\n💾 Saving few-shots to: {few_shots_file}")
    with open(few_shots_file, 'w', encoding='utf-8') as f:
        for jd in few_shots:
            f.write(json.dumps(jd) + '\n')
    print(f"✅ Saved {len(few_shots)} few-shot examples")

    # Save test set
    print(f"\n💾 Saving test set to: {test_set_file}")
    with open(test_set_file, 'w', encoding='utf-8') as f:
        for jd in test_set:
            f.write(json.dumps(jd) + '\n')
    print(f"✅ Saved {len(test_set)} test examples")

    print("\n" + "=" * 70)
    print("✅ DATASET SPLIT COMPLETE!")
    print("\nFiles created:")
    print(f"  1. {few_shots_file}")
    print(f"  2. {test_set_file}")
    print("\nNext step: Install ChromaDB and setup vector database")
    print("=" * 70)


if __name__ == "__main__":
    split_dataset()