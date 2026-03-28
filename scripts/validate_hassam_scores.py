"""
Validate Hassam Scores

Validates scored JDs (both few-shot and test sets) to ensure:
- All required fields present
- Weights sum to exactly 10.0
- Weights within valid ranges

Author: Hassam Kafeel
Usage:
    python scripts/validate_hassam_scores.py --type few_shot
    python scripts/validate_hassam_scores.py --type test
    python scripts/validate_hassam_scores.py --type both
"""

import json
import argparse
from pathlib import Path


def validate_scores(scores_file: Path, expected_count: int, file_type: str):
    """
    Validate scored JDs from a file.

    Args:
        scores_file: Path to the scores file
        expected_count: Expected number of JDs
        file_type: Type description for display
    """
    print("\n" + "=" * 70)
    print(f"VALIDATING {file_type.upper()}")
    print("=" * 70)

    if not scores_file.exists():
        print(f"\n❌ File not found: {scores_file}")
        print("\nMake sure you saved Claude's output to this location!")
        return False

    print(f"\n📂 Loading: {scores_file}")

    # Load scores
    scores = []
    with open(scores_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    score = json.loads(line)
                    scores.append(score)
                except json.JSONDecodeError as e:
                    print(f"❌ Line {line_num}: Invalid JSON - {e}")
                    return False

    print(f"✅ Loaded {len(scores)} scored JDs")

    # Validate count
    if len(scores) != expected_count:
        print(f"\n❌ Expected {expected_count} JDs, got {len(scores)}")
        return False

    print(f"✅ Count is correct ({expected_count} JDs)")

    # Validate each score
    print(f"\n🔍 Validating weights...")

    all_valid = True

    for i, score in enumerate(scores, 1):
        jd_id = score.get('jd_id', f'Unknown_{i}')

        # Check required fields
        required = ['jd_id', 'jd_text', 'weights', 'domain', 'seniority', 'role_title']
        missing = [field for field in required if field not in score]
        if missing:
            print(f"  ❌ {jd_id}: Missing fields: {missing}")
            all_valid = False
            continue

        # Check weights structure
        weights = score.get('weights', {})
        weight_fields = ['basic_info', 'skills', 'experience', 'education', 'self_evaluation']

        missing_weights = [field for field in weight_fields if field not in weights]
        if missing_weights:
            print(f"  ❌ {jd_id}: Missing weight fields: {missing_weights}")
            all_valid = False
            continue

        # Calculate sum
        total = sum(weights.values())

        # Check if sum is 10.0 (allow tiny floating point error)
        if abs(total - 10.0) > 0.01:
            print(f"  ❌ {jd_id}: Sum = {total:.2f} (should be 10.0)")
            print(f"      Weights: {weights}")
            all_valid = False
        else:
            # Check ranges
            valid_ranges = {
                'basic_info': (0.5, 1.0),
                'skills': (2.0, 5.0),
                'experience': (2.0, 5.0),
                'education': (0.5, 2.0),
                'self_evaluation': (0.5, 1.0)
            }

            range_errors = []
            for field, (min_val, max_val) in valid_ranges.items():
                value = weights[field]
                if not (min_val <= value <= max_val):
                    range_errors.append(f"{field}={value} (range: {min_val}-{max_val})")

            if range_errors:
                print(f"  ⚠️  {jd_id}: Out of range: {', '.join(range_errors)}")
                # Don't fail for range warnings, just warn
            else:
                print(f"  ✅ {jd_id}: Sum={total:.1f}, All weights in range")

    # Final summary
    print("\n" + "=" * 70)
    if all_valid:
        print(f"✅ {file_type.upper()} VALIDATION PASSED!")
    else:
        print(f"❌ {file_type.upper()} VALIDATION FAILED")
    print("=" * 70)

    return all_valid


def main():
    """Main validation function."""
    parser = argparse.ArgumentParser(description='Validate Hassam scored JDs')
    parser.add_argument('--type', type=str, choices=['few_shot', 'test', 'both'],
                       default='both',
                       help='Which dataset to validate (default: both)')

    args = parser.parse_args()

    print("=" * 70)
    print("HASSAM SCORES VALIDATION")
    print("=" * 70)

    base_path = Path("data/ground_truth/weight_assignment")

    results = []

    # Validate few-shot scores
    if args.type in ['few_shot', 'both']:
        few_shot_file = base_path / "hassam_few_shot_scores.jsonl"
        result = validate_scores(few_shot_file, 15, "Few-Shot Scores")
        results.append(result)

    # Validate test scores
    if args.type in ['test', 'both']:
        test_file = base_path / "hassam_test_scores.jsonl"
        result = validate_scores(test_file, 20, "Test Scores")
        results.append(result)

    # Overall summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)

    if all(results):
        print("\n✅ ALL VALIDATIONS PASSED!")
        print("\nScores are ready to use for embeddings!")
        print("\nNext step:")
        print("  python scripts/create_embeddings.py \\")
        print("    --input hassam_few_shot_scores.jsonl \\")
        print("    --collection jd_weights_hassam_few_shots")
    else:
        print("\n❌ SOME VALIDATIONS FAILED")
        print("\nFix the errors above before proceeding.")

    print("=" * 70)


if __name__ == "__main__":
    main()