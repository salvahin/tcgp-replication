#!/usr/bin/env python3
"""contract_mechanism_v2.py -- Exploratory lexical check for the standard-input
contract comparison (Section V-B). Under the stdin harness
(results/livecodebench_v2_strat), for every (model, problem) pair where one
condition passed and another failed, count whether the passing program contains
MORE input-parsing tokens than the failing one. Reported for TCGP against direct
prompting (the headline contrast) and against CoT, in both directions. The pairs
are selected on the outcome, so this is descriptive. Rule: occurrences of TOKENS
in the extracted program. Nine-model cohort (Gemini excluded).
Writes results/contract_mechanism_v2.json."""
import json, glob, os, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; D = HERE / "results" / "livecodebench_v2_strat"
TOKENS = ["input(", "sys.stdin", "readline", ".strip(", ".split(", "json.loads", "literal_eval", "eval(", "int(", "map("]
def count(r): return sum(len(re.findall(re.escape(t), r.get("extracted_code") or r.get("generated_code") or "")) for t in TOKENS)
def load(c, m): return {json.loads(l)["question_id"]: json.loads(l) for l in open(D / f"{c}_{m}_s42.jsonl") if l.strip()}
models = sorted({os.path.basename(f)[len("tcgp_"):-len("_s42.jsonl")] for f in glob.glob(str(D / "tcgp_*_s42.jsonl"))} - {"gemini-2.5-flash"})
R = {(c, m): load(c, m) for c in ("direct", "cot", "tcgp") for m in models}
out = {"rule": f"count of {TOKENS} in the extracted program; 'more' means strictly greater in the passing program", "models": models, "contrasts": {}}
for a, b in (("tcgp", "direct"), ("direct", "tcgp"), ("tcgp", "cot"), ("cot", "tcgp")):
    pairs = more = equal = 0
    for m in models:
        for q, x in R[(a, m)].items():
            y = R[(b, m)].get(q)
            if x.get("passed") and y and not y.get("passed"):
                pairs += 1; more += count(x) > count(y); equal += count(x) == count(y)
    out["contrasts"][f"{a}_passes_{b}_fails"] = {"pairs": pairs, "passing_has_more": more, "equal": equal, "share_more": more / pairs}
    print(f"{a} passes, {b} fails: {pairs} pairs; passing program has more parsing tokens in {more} ({100*more/pairs:.0f}%), equal in {equal}")
json.dump(out, open(HERE / "results" / "contract_mechanism_v2.json", "w"), indent=1)
