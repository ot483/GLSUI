"""Supplementary Fig. 7: workflow schematic.

Replaces the earlier detailed flowchart (fig_workflow.png). Each box gives
what a step does (bold) and the one fact needed to read it (grey); all
facts follow the Methods.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).resolve().parents[1] / "figures" / "fig_workflow")

avail = {f.name for f in font_manager.fontManager.ttflist}
for name in ("Arial", "Helvetica", "Liberation Sans"):
    if name in avail:
        plt.rcParams["font.family"] = name
        break

# Okabe-Ito hues: edge colour, light fill
URB = ("#0072B2", "#E8F1F8")
CTL = ("#666666", "#F2F2F2")
LST = ("#D55E00", "#FBEDE5")
RES = ("#333333", "#FFFFFF")
TXT, SUB = "#1A1A1A", "#555555"

fig, ax = plt.subplots(figsize=(7.2, 4.9))
ax.set_xlim(0, 7.2)
ax.set_ylim(0.3, 5.2)
ax.axis("off")

W, H = 2.2, 0.62


def box(x, y, title, detail, col, w=W, h=H, dashed=False):
    edge, fill = col
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fill, ec=edge, lw=1.0,
                                ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x, y + 0.11, title, ha="center", va="center", fontsize=8.5,
            weight="bold", color=TXT)
    ax.text(x, y - 0.13, detail, ha="center", va="center", fontsize=7,
            color=SUB)


def arrow(x0, y0, x1, y1, col="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=col,
                                mutation_scale=9, shrinkA=0, shrinkB=0))


L, M, R = 1.2, 3.6, 6.0
rows = [4.45, 3.6, 2.75, 1.9]

for x, label, col in [(L, "Shoreline urbanization", URB),
                      (M, "Controls", CTL),
                      (R, "Lake surface temperature", LST)]:
    ax.text(x, 5.05, label, ha="center", va="center", fontsize=9.5,
            weight="bold", color=col[0])
    ax.plot([x - W / 2, x + W / 2], [4.9, 4.9], color=col[0], lw=1.2)

# Urbanization branch
left = [("Lake outlines", "HydroLAKES, 185,181 lakes ≥ 1 km²"),
        ("Five shoreline rings", "0-300 m to 5-10 km from shore"),
        ("Three indicators per ring", "built-up area (2 maps), population"),
        ("GLSUI", "percentile-normalized, averaged")]
for y, (t, d) in zip(rows, left):
    box(L, y, t, d, URB)
for y0, y1 in zip(rows[:-1], rows[1:]):
    arrow(L, y0 - H / 2, L, y1 + H / 2)

# Temperature branch
right = [("Satellite surface temperature", "MODIS 1 km, night, 2010-2024"),
         ("Water pixels only", "≥ 50% open water per 1 km cell"),
         ("Validation", "Landsat 30 m, Great Lakes buoys")]
for y, (t, d) in zip(rows, right):
    box(R, y, t, d, LST)
for y0, y1 in zip(rows[:2], rows[1:3]):
    arrow(R, y0 - H / 2, R, y1 + H / 2)

# Controls
box(M, rows[2], "Climate and morphometry", "ERA5-Land; lake area and depth", CTL)

# Analysis
AY, AW, AH = 0.85, R - L + W, 0.62
box(M, AY, "Partial rank correlation of GLSUI with lake temperature",
    "within each climate zone, controlling for climate and morphometry",
    RES, w=AW, h=AH)
top = AY + AH / 2
arrow(L, rows[3] - H / 2, L, top)
arrow(M, rows[2] - H / 2, M, top)
arrow(R, rows[2] - H / 2, R, top)

fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.05,
            facecolor="white")
fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.05,
            facecolor="white")
