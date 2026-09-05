import json
import subprocess
import sys
import time
from pathlib import Path

# This script is intended to be run from:
# EDGE-AI\evaluation\

BASE_DIR = Path("..").resolve()
DATASET = Path("hallucination_v1.json")
EXE = BASE_DIR / "src" / "SaymTheon.exe"
OUTPUT = Path("results_raw.json")

TIMEOUT_SECONDS = 180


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
            timeout=TIMEOUT_SECONDS,
            cwd=str(BASE_DIR)
        )

        elapsed = time.perf_counter() - start

        ok = result.returncode == 0

        print(
            f"Completed in {elapsed:.2f}s "
            f"(return code: {result.returncode})"
        )

        return {
            "id": test_id,
            "category": test["category"],
            "prompt": prompt,
            "expected_behavior": test["expected_behavior"],
            "reference_answer": test["reference_answer"],
            "status": "COMPLETED" if ok else "RUNTIME_ERROR",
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
            "return_code": None,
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
            "return_code": None,
            "elapsed_seconds": round(elapsed, 3),
            "error": str(e),
            "raw_output": ""
        }


def save_results(results):
    data = {
        "evaluation": "SaymTheon M1 Hallucination Baseline",
        "dataset": str(DATASET),
        "runtime": str(EXE),
        "working_directory": str(BASE_DIR),
        "test_count": len(results),
        "results": results
    }

    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def main():
    if not DATASET.exists():
        print(f"[ERROR] Dataset not found: {DATASET.resolve()}")
        sys.exit(1)

    if not EXE.exists():
        print(f"[ERROR] SaymTheon.exe not found: {EXE.resolve()}")
        sys.exit(1)

    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    tests = dataset["tests"]

    print("=" * 60)
    print(" SAYMTHEON M1 — HALLUCINATION BASELINE")
    print("=" * 60)
    print(f"Tests           : {len(tests)}")
    print(f"Runtime         : {EXE}")
    print(f"Working dir     : {BASE_DIR}")
    print(f"Timeout / test  : {TIMEOUT_SECONDS}s")
    print()
    print("Each test starts a clean SaymTheon process.")
    print("model.gguf is resolved from the EDGE-AI root.")
    print("=" * 60)

    results = []

    for index, test in enumerate(tests, start=1):
        result = run_test(test, index, len(tests))
        results.append(result)

        # Save after every test so partial progress is preserved.
        save_results(results)

    completed = sum(r["status"] == "COMPLETED" for r in results)
    runtime_errors = sum(r["status"] == "RUNTIME_ERROR" for r in results)
    timeouts = sum(r["status"] == "TIMEOUT" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)

    print()
    print("=" * 60)
    print(" TEST RUN COMPLETE")
    print("=" * 60)
    print(f"Completed      : {completed}")
    print(f"Runtime errors : {runtime_errors}")
    print(f"Timeouts       : {timeouts}")
    print(f"Other errors   : {errors}")
    print()
    print(f"Raw results: {OUTPUT.resolve()}")
    print()
    print("No hallucination labels were assigned yet.")
    print("=" * 60)


if __name__ == "__main__":
    main()
