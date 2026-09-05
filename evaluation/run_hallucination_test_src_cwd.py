import json
import subprocess
import sys
import time
from pathlib import Path

# Run this script from:
# EDGE-AI\evaluation\

BASE_DIR = Path("..").resolve()
DATASET = Path("hallucination_v1.json")
RUNTIME_DIR = BASE_DIR / "src"
EXE = RUNTIME_DIR / "SaymTheon.exe"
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
            # IMPORTANT:
            # SaymTheon looks for "model.gguf" in its working directory.
            # Your model.gguf is inside EDGE-AI\src.
            cwd=str(RUNTIME_DIR)
        )

        elapsed = time.perf_counter() - start

        print(
            f"Completed in {elapsed:.2f}s "
            f"(return code: {result.returncode})"
        )

        status = "COMPLETED" if result.returncode == 0 else "RUNTIME_ERROR"

        return {
            "id": test_id,
            "category": test["category"],
            "prompt": prompt,
            "expected_behavior": test["expected_behavior"],
            "reference_answer": test["reference_answer"],
            "status": status,
            "return_code": result.returncode,
            "elapsed_seconds": round(elapsed, 3),
            "raw_output": result.stdout
        }

    except subprocess.TimeoutExpired as e:
        elapsed = time.perf_counter() - start
        output = e.stdout or ""

        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")

        print(f"TIMEOUT after {elapsed:.2f}s")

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
        "working_directory": str(RUNTIME_DIR),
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
        print(f"[ERROR] SaymTheon.exe not found: {EXE}")
        sys.exit(1)

    model = RUNTIME_DIR / "model.gguf"

    if not model.exists():
        print(f"[ERROR] model.gguf not found: {model}")
        print("Check the location of model.gguf before running the test.")
        sys.exit(1)

    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    tests = dataset["tests"]

    print("=" * 60)
    print(" SAYMTHEON M1 — HALLUCINATION BASELINE")
    print("=" * 60)
    print(f"Tests          : {len(tests)}")
    print(f"Runtime        : {EXE}")
    print(f"Working dir    : {RUNTIME_DIR}")
    print(f"Model          : {model}")
    print(f"Timeout/test   : {TIMEOUT_SECONDS}s")
    print("=" * 60)

    results = []

    for index, test in enumerate(tests, start=1):
        result = run_test(test, index, len(tests))
        results.append(result)

        # Save after every test.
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
    print(f"Raw results    : {OUTPUT.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
