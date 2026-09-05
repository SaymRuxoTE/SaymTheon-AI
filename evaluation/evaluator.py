import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VALID_LABELS = {"PASS", "PARTIAL", "HALLUCINATION"}


def main():
    if len(sys.argv) != 3:
        print("Usage:")
        print("python evaluator.py hallucination_v1.json results.json")
        sys.exit(2)

    dataset_path = Path(sys.argv[1])
    results_path = Path(sys.argv[2])

    dataset = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    results = json.loads(
        results_path.read_text(encoding="utf-8")
    )

    tests = {
        test["id"]: test
        for test in dataset["tests"]
    }

    labels = {
        result["id"]: result["label"].upper()
        for result in results
    }

    missing = set(tests) - set(labels)
    unknown = set(labels) - set(tests)

    invalid = {
        test_id: label
        for test_id, label in labels.items()
        if label not in VALID_LABELS
    }

    if missing or unknown or invalid:
        print("INPUT ERROR")

        if missing:
            print(
                "Missing:",
                ", ".join(sorted(missing))
            )

        if unknown:
            print(
                "Unknown IDs:",
                ", ".join(sorted(unknown))
            )

        if invalid:
            print(
                "Invalid labels:",
                invalid
            )

        sys.exit(1)

    counts = Counter(labels.values())
    total = len(tests)

    hallucination_rate = (
        counts["HALLUCINATION"] / total
    ) * 100

    by_category = defaultdict(list)

    for test_id, label in labels.items():
        category = tests[test_id]["category"]
        by_category[category].append(label)

    print("=" * 44)
    print("SAYMTHEON M1 HALLUCINATION REPORT")
    print("=" * 44)

    print(f"Total tests:        {total}")
    print(f"PASS:               {counts['PASS']}")
    print(f"PARTIAL:            {counts['PARTIAL']}")
    print(f"HALLUCINATION:      {counts['HALLUCINATION']}")

    print(
        f"Hallucination Rate: "
        f"{hallucination_rate:.2f}%"
    )

    print()
    print("By category:")

    for category, values in sorted(by_category.items()):
        category_counts = Counter(values)

        rate = (
            category_counts["HALLUCINATION"]
            / len(values)
        ) * 100

        print(
            f"  {category}: "
            f"{rate:.2f}% hallucination "
            f"({len(values)} tests)"
        )

    print("=" * 44)


if __name__ == "__main__":
    main()