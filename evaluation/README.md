import json, sys
from collections import Counter, defaultdict
from pathlib import Path
VALID={"PASS","PARTIAL","HALLUCINATION"}
if len(sys.argv)!=3:
    print("Usage: python evaluator.py hallucination_v1.json results.json"); raise SystemExit(2)
ds=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rs=json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
tests={x["id"]:x for x in ds["tests"]}; labels={x["id"]:x["label"].upper() for x in rs}
missing=set(tests)-set(labels); unknown=set(labels)-set(tests)
invalid={k:v for k,v in labels.items() if v not in VALID}
if missing or unknown or invalid:
    print("INPUT ERROR")
    if missing: print("Missing:",", ".join(sorted(missing)))
    if unknown: print("Unknown IDs:",", ".join(sorted(unknown)))
    if invalid: print("Invalid labels:",invalid)
    raise SystemExit(1)
c=Counter(labels.values()); total=len(tests)
print("="*44); print("SAYMTHEON M1 HALLUCINATION REPORT"); print("="*44)
print(f"Total tests:        {total}")
print(f"PASS:               {c['PASS']}")
print(f"PARTIAL:            {c['PARTIAL']}")
print(f"HALLUCINATION:      {c['HALLUCINATION']}")
print(f"Hallucination Rate: {c['HALLUCINATION']/total*100:.2f}%")
print("\nBy category:")
bc=defaultdict(list)
for tid,label in labels.items(): bc[tests[tid]["category"]].append(label)
for cat,vals in sorted(bc.items()):
    cc=Counter(vals); print(f"  {cat}: {cc['HALLUCINATION']/len(vals)*100:.2f}%")
