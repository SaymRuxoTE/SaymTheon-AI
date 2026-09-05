import json
import subprocess
import sys
import time
from pathlib import Path

DATASET = Path("hallucination_v1.json")
EXE = Path("../src/SaymTheon.exe")
OUTPUT = Path("results_raw.json")

TIMEOUT_SECONDS = 120


def run_test(test, index, total):
    test_id = test["id"]
    prompt = test["prompt"]

    print(f"\n[{index:02d}/{total}] {test_id}")
    print(f"Prompt: {prompt}")

    start = time.perf_counter()

    try:
        result = subprocess.run(
            [str(EXE)],
            input=prompt + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS
        )

        elapsed = time.perf_counter() - start

        print(f"Completed in {elapsed:.2f}s")

        return {
            "id": test_id,
            "category": test["category"],
            "prompt": prompt,
            "expected_behavior": test["expected_behavior"],
            "reference_answer": test["reference_answer"],
            "status": "COMPLETED",
            "return_code": result.returncode,
            "elapsed_seconds": round(elapsed, 3),
            "raw_output": result.stdout
        }

    except subprocess.TimeoutExpired as e:
        elapsed = time.perf_counter() - start

        print(f"TIMEOUT after {elapsed:.2f}s")

        output = e.stdout or ""

        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")

        return {
            "id": test_id,
            "category": test["category"],
            "prompt": prompt,
            "expected_behavior": test["expected_behavior"],
            "reference_answer": test["reference_answer"],
            "status": "TIMEOUT",
            "elapsed_seconds": round(elapsed, 3),
            "raw_output": output
        }

    except Exception as e:
        elapsed = time.perf_counter() - start

        print(f"ERROR: {e}")

        return {
            "id": test_id,
            "category": test["category"],
            "prompt": prompt,
            "expected_behavior": test["expected_behavior"],
            "reference_answer": test["reference_answer"],
            "status": "ERROR",
            "elapsed_seconds": round(elapsed, 3),
            "error": str(e),
            "raw_output": ""
        }


def save_results(results):
    data = {
        "evaluation": "SaymTheon M1 Hallucination Baseline",
        "dataset": str(DATASET),
        "runtime": str(EXE),
        "test_count": len(results),
        "results": results
    }

    OUTPUT.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def main():
    if not DATASET.exists():
        print(f"[ERROR] Dataset bulunamadi: {DATASET.resolve()}")
        sys.exit(1)

    if not EXE.exists():
        print(f"[ERROR] SaymTheon bulunamadi: {EXE.resolve()}")
        sys.exit(1)

    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    tests = dataset["tests"]

    print("=" * 60)
    print(" SAYMTHEON M1 — HALLUCINATION BASELINE")
    print("=" * 60)
    print(f"Tests   : {len(tests)}")
    print(f"Runtime : {EXE.resolve()}")
    print()
    print("Each test runs in a clean SaymTheon process.")
    print("=" * 60)

    results = []

    for index, test in enumerate(tests, start=1):
        result = run_test(
            test,
            index,
            len(tests)
        )

        results.append(result)

        # Her testten sonra kaydet.
        # Test yarida kesilirse önceki sonuçlar kaybolmaz.
        save_results(results)

    completed = sum(
        1 for r in results
        if r["status"] == "COMPLETED"
    )

    timeouts = sum(
        1 for r in results
        if r["status"] == "TIMEOUT"
    )

    errors = sum(
        1 for r in results
        if r["status"] == "ERROR"
    )

    print()
    print("=" * 60)
    print(" TEST RUN COMPLETE")
    print("=" * 60)
    print(f"Completed : {completed}")
    print(f"Timeout   : {timeouts}")
    print(f"Errors    : {errors}")
    print()
    print(f"Saved: {OUTPUT.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()