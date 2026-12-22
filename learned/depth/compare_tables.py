"""Markdown tables of ``compare_resolution.py``'s compare.json: ``python3 compare_tables.py compare.json > tables.md`` (plain python, no deps)."""
import json
import sys

t = json.load(open(sys.argv[1]))
ctl = t["control"]
models = list(t["models"])
G = ["0-3", "3-6", "6-10", "10-20", "20-30", "0-30", "6-30"]
f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
print(f"Input sizes: {t['sizes']}. Control = `{ctl}`. Edge band = {t['edge_px']} px of the 640x360 label grid; bootstrap blocks of {t['block']} frames.\n")
print("### Per band AbsRel (all labelled pixels), fail % = frames with delta1 < 0.5\n")
print("| model | " + " | ".join(G[:5]) + " | 0-30 | 6-30 | fail % |\n|" + "---|" * 9)
for m in models:
    s = t["models"][m]["subsets"]["all"]
    print(f"| {m} | " + " | ".join(f(s[g]["absrel"]) for g in G) + f" | {100 * t['models'][m]['fail']:.1f} |")
print("\n### Difference vs control (model - control, AbsRel; 95 % paired block-bootstrap CI; * = CI excludes 0, negative = better)\n")
def cell(d):
    if d["diff"] != d["diff"]:
        return "-"
    star = "*" if (d["lo"] > 0 or d["hi"] < 0) else ""
    return f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]{star}"
for sub in ("all", "edge", "flat", "thin"):
    print(f"\n**{sub}**\n\n| model | " + " | ".join(G) + " |\n|" + "---|" * 8)
    for m in models:
        if m == ctl:
            continue
        print(f"| {m} | " + " | ".join(cell(t["diff"][m][sub][g]) for g in G) + " |")
print("\n**frame-failure rate**\n")
for m in models:
    if m != ctl:
        d = t["diff"][m]["fail"]
        print(f"- {m}: {100 * d['a']:.2f} % vs {100 * d['b']:.2f} %, diff {100 * d['diff']:+.2f} pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]")
for sub, title in (("edge", "Edge band"), ("flat", "Away from edges"), ("thin", "Thin objects (pole + traffic-light + traffic-light pedestrians + traffic-sign)")):
    print(f"\n### {title}: AbsRel (label pixels n of the control)\n\n| model | " + " | ".join(G) + " |\n|" + "---|" * 8)
    for m in models:
        s = t["models"][m]["subsets"][sub]
        print(f"| {m} | " + " | ".join(f(s[g]["absrel"]) for g in G) + " |")
    s = t["models"][ctl]["subsets"][sub]
    print("| n pixels | " + " | ".join(f"{int(s[g]['n']):,}" for g in G) + " |")
print("\n### Thin classes (0-30 m pooled and 0-10 m; pixels over the 583 frames)\n\n| class | n (0-30 m) | " + " | ".join(models) + " |\n|" + "---|" * (2 + len(models)))
for c in ("pole", "traffic-sign", "traffic-light", "traffic-light pedestrians", "sidewalk-obstacle", "sign"):
    s0 = t["models"][ctl]["subsets"][c]
    print(f"| {c} | {int(s0['0-30']['n']):,} | " + " | ".join(f(t["models"][m]["subsets"][c]["0-30"]["absrel"]) for m in models) + " |")
print("\n### SANPO val, all-band AbsRel (side column; zero conditioning)\n\n| model | chest | head | synthetic |\n|---|---|---|---|")
for m, v in t["sanpo"].items():
    print(f"| {m} | " + " | ".join(f(v.get(k)) for k in ("sanpo-real_chest", "sanpo-real_head", "sanpo-synthetic")) + " |")
