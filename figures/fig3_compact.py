"""Fig. 3, single column: tram 9 around avenue de Jette, Sep-Oct 2024 vs 2025. The map panel is replaced by a strip
above the profile that carries the same per-segment verdict (less / more time / no clear change)."""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as _t
def t_crit(df, alpha=0.05): return float(_t.ppf(1 - alpha / 2, df))   # same value as microsegments.readable.t_crit

D = json.load(open("fig1_data.json"))["dirs"][0]
LINKS = [("Simonis", "Broustin"), ("Broustin", "Miroir"), ("Miroir", "Bruxellois")]
seg = [s for s in D["segments"] if (s["from"], s["to"]) in LINKS]
x0 = min(s["x0"] for s in seg); X1 = max(s["x0"] + s["len"] for s in seg) - x0
BLUE, RED, OLD = "#1565c0", "#c62828", "#6e6e6e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif"], "font.size": 8,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": .6})
fig = plt.figure(figsize=(3.45, 1.95))
ab = fig.add_axes([.115, .72, .875, .06])     # verdict strip
ax = fig.add_axes([.115, .2, .875, .5], sharex=ab)
TQ = {"a": t_crit(D["days"][0] - 1.0), "b": t_crit(D["days"][1] - 1.0)}
def speed(s, side):
    t, e = s[side]["time"], TQ[side] * s[side]["se_time"]
    return 3.6 * s["len"] / t, 3.6 * s["len"] / (t + e), 3.6 * s["len"] / max(t - e, t * .5)
for s in seg:
    a, b = s["x0"] - x0, s["x0"] - x0 + s["len"]
    if s["stop_zone"]:
        ax.axvspan(a, b, color="#ececec", lw=0, zorder=0); ab.axvspan(a, b, color="white", lw=0); continue
    ok = s["level"] < 2 and s["b"]
    c = {"shorter": BLUE, "longer": RED}.get(s["verdict"], "#444444") if ok else "#cccccc"
    ab.axvspan(a, b, color=c, lw=0)
    if not ok:
        continue
    for side, col in (("a", OLD), ("b", BLUE)):
        v, lo, hi = speed(s, side)
        ax.fill_between([a, b], lo, hi, color=col, alpha=.18, lw=0)
        ax.plot([a, b], [v, v], color=col, lw=1.3, solid_capstyle="butt")
ab.set_ylim(0, 1); ab.axis("off")
ax.set_xlim(0, X1); ax.set_ylim(0, 50); ax.set_yticks([0, 20, 40]); ax.set_ylabel("km/h", labelpad=1)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=.6, length=2.5, pad=1.5)
ax.set_xlabel("Distance towards Roi Baudouin (m)", labelpad=1)
for k, (f, t) in enumerate(LINKS):
    r = [s for s in seg if (s["from"], s["to"]) == (f, t)]
    a, b = min(s["x0"] for s in r) - x0, max(s["x0"] + s["len"] for s in r) - x0
    ab.text((a + b) / 2, 1.5, f"{f} → {t}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if k == 1 else "normal", transform=ab.get_xaxis_transform())
    if k:
        ax.axvline(a, color="#999", lw=.6, ls=":")
ax.plot([], [], color=OLD, lw=1.3, label="Sep–Oct 2024"); ax.plot([], [], color=BLUE, lw=1.3, label="Sep–Oct 2025")
ax.fill_between([], [], [], color="#ececec", label="stop area")
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, 1.01), ncol=3, frameon=False, fontsize=7, handlelength=1.4, columnspacing=1)
fig.savefig("fig1.pdf", dpi=400); fig.savefig("fig1.png", dpi=200)
