"""Figures and number table for report/report.md, parsed from the saved summaries
in results/followup7 (no numbers are typed by hand)."""
import re, os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "followup7")
NUM = r"([+-]\d\.\d+(?:e[+-]\d+)?)"
LINE = re.compile(r"^\s+(\S+)\s+err " + NUM + r" \[" + NUM + ", " + NUM + r"\]\s+W1 (\S+)")
HEAD = re.compile(r"^== size (\d+), course (\w+)")


def parse(path):
    out, key = {}, None
    for ln in open(path, encoding="utf-8"):
        h = HEAD.match(ln)
        if h:
            key = (int(h.group(1)), h.group(2)); out[key] = {}
            continue
        m = LINE.match(ln)
        if m and key:
            out[key][m.group(1)] = dict(err=float(m.group(2)), lo=float(m.group(3)),
                                        hi=float(m.group(4)), w1=float(m.group(5)))
    return out


def family(a):
    for p, f in (("ELed2", "ELed2"), ("S17", "S17"), ("VIj", "VI (Jacobi)"), ("VIgs", "VI (Gauss-Seidel)"),
                 ("PSm", "Prioritized sweeping"), ("LRa", "LRTDP"), ("RTDP", "RTDP")):
        if a.startswith(p):
            return f
    return a


s23 = {}
for size in (16, 24):
    for course in ("block", "none"):
        s23.update(parse(os.path.join(RES, f"s23_stage3_posthoc_sci_{size}_{course}.txt")))
s24 = parse(os.path.join(RES, "s24_fix_summary.txt"))

style = {"ELed2": ("o", "#c0392b"), "S17": ("s", "#e67e22"), "VI (Jacobi)": ("^", "#2980b9"),
         "VI (Gauss-Seidel)": ("v", "#16a085"), "Prioritized sweeping": ("D", "#8e44ad"),
         "LRTDP": ("P", "#2c3e50"), "RTDP": ("X", "#7f8c8d")}
cname = {"block": "blocked passage", "none": "no change"}

fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), sharey=False)
axs = axs.ravel()
for ax, key in zip(axs, [(16, "block"), (24, "block"), (16, "none"), (24, "none")]):
    seen = set()
    for a, d in sorted(s23[key].items()):
        f = family(a); mk, col = style[f]
        ax.scatter(d["w1"], d["err"], marker=mk, color=col, s=40, label=f if f not in seen else None, zorder=3)
        seen.add(f)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-5); ax.set_ylim(-1e-4, 1e-2)
    ax.axhline(0, color="k", lw=.6)
    ax.set_title(f"{key[0]}×{key[0]}, {cname[key[1]]}", fontsize=10)
    ax.set_xlabel("operations after the change (W1)")
    ax.grid(True, which="major", alpha=.3)
axs[0].set_ylabel("planning error (symlog)"); axs[2].set_ylabel("planning error (symlog)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.suptitle("Fig. 1  Planning error vs operation count, held-out maps 185–196 (s23, post hoc)", fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(HERE, "fig1_error_vs_ops.png"), dpi=150)

order = ["ELed2", "Rs", "Ra", "Ram", "Rad", "Rall", "Rall2"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
keys = [(16, "block"), (16, "none"), (24, "block"), (24, "none")]
w = 0.2
for i, key in enumerate(keys):
    e = [s24[key][a]["err"] for a in order]
    c = [s24[key][a]["w1"] / s24[key]["ELed2"]["w1"] for a in order]
    xs = [j + (i - 1.5) * w for j in range(len(order))]
    lab = f"{key[0]}×{key[0]}, {cname[key[1]]}"
    axs[0].bar(xs, e, width=w, label=lab)
    axs[1].bar(xs, c, width=w, label=lab)
for ax in axs:
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
    ax.grid(True, axis="y", alpha=.3)
axs[0].set_yscale("symlog", linthresh=1e-5); axs[0].set_ylabel("planning error (symlog)")
axs[1].set_yscale("log"); axs[1].set_ylabel("operations (W1) / ELed2"); axs[1].axhline(1, color="k", lw=.8)
axs[0].legend(fontsize=7)
fig.suptitle("Fig. 2  Count-based variants on development maps 101–106 (s24)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_count_variants.png"), dpi=150)

json.dump({"s23_posthoc": {f"{k[0]}_{k[1]}": v for k, v in s23.items()},
           "s24_dev": {f"{k[0]}_{k[1]}": v for k, v in s24.items()}},
          open(os.path.join(HERE, "numbers_parsed.json"), "w"), indent=1)
print("ok")
