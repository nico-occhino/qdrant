"""Appendix tables of RESULTS_A9_CROSS_DATASET.md from derived/primary_A9.json:  python3 -I a9_results_tables.py derived/primary_A9.json"""
import json, sys
d = json.load(open(sys.argv[1])); C = d["comparisons"]
SHORT = {"imagenet-align-640-normalized": "imagenet", "arxiv-nomic-768-normalized": "arxiv",
         "landmark-nomic-768-normalized": "landmark", "coco-nomic-768-normalized": "coco", "dreams": "dreams",
         "agnews-mxbai-1024-euclidean": "agnews (L2)", "llama-128-ip": "llama (IP)"}
ORDER = list(SHORT)
f = lambda v: "–" if v is None else f"{v:.3f}"
iv = lambda p: "–" if not p else f"[{p[0]:.3f}, {p[1]:.3f}]"
def notes(c):
    n = []
    for l in c.get("labels") or []:
        if l.startswith("partially unindexed"):
            pt = c.get("plain_tail") or {}
            n.append(f"PU (plain tail mean {pt.get('plain_fraction_mean',0):.3f}, max {pt.get('plain_fraction_max',0):.3f})")
        elif l.startswith("static arm unindexed"): n.append("UX")
        elif l.startswith("incomplete"): n.append("A7.5 (batches 1–19)")
        elif l.startswith("exploratory"): n.append("EXP")
        elif l.startswith("work only"): n.append("HW")
        elif l.startswith("sensitivity"): n.append("f16q")
    ub = c.get("upper_bound_batches") or {}
    if ub.get("A") or ub.get("B"):
        n.append(f"UB {c['X']}:{len(ub.get('A',[]))}, {c['Y']}:{len(ub.get('B',[]))}")
    if c.get("decision_before_bound_rule"): n.append(f"before A2: {c['decision_before_bound_rule']}")
    if c["status"] != "ok": n.append(f"attained {c['attained_both']}/20")
    if c.get("resamples_not_reached"): n.append(f"dropped resamples {c['resamples_not_reached']}")
    return "; ".join(n)
def dec(c):
    return "— (A7.5)" if c["decision"] is None else f"**{c['decision']}**" if c["decision"] in ("supported","better","worse") else c["decision"]
def key(c): return (ORDER.index(c["dataset"]), c["workload"], c["variant"] != "primary")
def table(fam, cols_xy=True):
    rows = sorted([c for c in C if c["family"] == fam], key=lambda c: (key(c), c["X"], c["Y"], c["metric"] != "work"))
    out = ["| Dataset | W | Variant | X vs Y | Metric | R | 95% CI | Bonferroni CI | Decision | Notes |", "|---|---|---|---|---|---:|---|---|---|---|"]
    for c in rows:
        out.append(f"| {SHORT[c['dataset']]} | {c['workload']} | {'f16q' if c['variant']!='primary' else 'primary'} | {c['X']} vs {c['Y']} | {c['metric']} | {f(c['R'])} | {iv(c['ci95'])} | {iv(c['ci_bonferroni'])} | {dec(c)} | {notes(c)} |")
    return "\n".join(out)
for fam in ("A9-A", "A9-B", "A9-C"):
    print(f"\n<!-- {fam} -->\n" + table(fam))
