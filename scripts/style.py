"""Shared figure style. Canvases are given in big points (1/72 inch), so figures are included at natural size."""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.textpath import TextPath
HERE = Path(__file__).resolve().parent
TNR = os.environ.get("UNFURL_FONT", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
if not os.path.exists(TNR): TNR = fm.findfont("DejaVu Serif")  # layout is tuned for Times New Roman
fm.fontManager.addfont(TNR)
FP = fm.FontProperties(fname=TNR)
S_LAB, S_TICK, S_SUB = 9.0, 8.5, 8.3
plt.rcParams.update({"font.family": FP.get_name(), "font.size": S_LAB, "axes.titlesize": S_LAB, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
    "xtick.labelsize": S_TICK, "ytick.labelsize": S_TICK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.pad": 2.2, "ytick.major.pad": 2.2, "axes.unicode_minus": True, "legend.frameon": False, "lines.solid_capstyle": "round"})
BLUE, RED, GREEN, GOLD, GRAY, INK, PURPLE = "#1F4E8C", "#C8502B", "#2F8168", "#D99A2B", "#7A7F87", "#22262B", "#7B5AA6"
COL, FULL = 251.0, 514.0

def canvas(w, h):
    return plt.figure(figsize=(w / 72, h / 72))
def axes(fig, x, y, w, h, open_box=True):
    W, H = fig.get_size_inches() * 72
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if open_box:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return ax
def width(t, size): 
    if not t: return 0.0
    lead = len(t) - len(t.lstrip(" ")); trail = len(t) - len(t.rstrip(" ")); core = t.strip(" ")
    sp = size * 0.25
    if not core: return sp * len(t)
    a = FP.get_name(); from matplotlib.ft2font import FT2Font
    f = width.cache.setdefault("f", FT2Font(TNR)); f.set_size(100, 72); f.set_text(core, 0.0)
    adv = sum(f.load_char(ord(c)).linearHoriAdvance / 65536 for c in core)
    return adv * size / 100 + sp * (lead + trail)
width.cache = {}
def rich(fig, x, y, parts, ha="center", rot=0, color=INK, size=S_LAB, z=20):
    """Text with true Times New Roman subscripts. parts: string or list of str / (str, 'sub'|'sup')."""
    W, H = fig.get_size_inches() * 72
    if isinstance(parts, str): parts = [parts]
    items = [(p, size, 0.0) if isinstance(p, str) else (p[0], S_SUB, -2.0 if p[1] == "sub" else 3.2) for p in parts]
    tot = sum(width(t, s) for t, s, _ in items); off = {"center": -tot / 2, "left": 0, "right": -tot}[ha]
    for t, s, dy in items:
        lead = (len(t) - len(t.lstrip(" "))) * s * 0.25
        px, py = (x + off + lead, y + dy) if rot == 0 else (x - dy, y + off + lead)
        fig.text(px / W, py / H, t.strip(" "), fontproperties=FP, fontsize=s, color=color, ha="left", va="baseline", rotation=rot, rotation_mode="anchor", zorder=z)
        off += width(t, s)
def panel(fig, x, y, letter): rich(fig, x, y, f"({letter})", size=S_LAB)
def legend(fig, x, y, items, gap=10, handle=15, ha="center", size=S_TICK):
    """One frameless legend line. items: (label parts, dict(color, ls, marker, mfc, patch))."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    W, H = fig.get_size_inches() * 72
    def lw(p): return sum(width(q if isinstance(q, str) else q[0], size if isinstance(q, str) else S_SUB) for q in ([p] if isinstance(p, str) else p))
    tot = sum((handle if not k.get("patch") else 9) + 3 + lw(p) for p, k in items) + gap * (len(items) - 1)
    cx = x - {"center": tot / 2, "left": 0, "right": tot}[ha]
    for p, k in items:
        hw = 9 if k.get("patch") else handle
        if k.get("patch"): fig.add_artist(Rectangle((cx / W, (y - 0.4) / H), hw / W, 6 / H, facecolor=k["color"], edgecolor=k.get("ec", "none"), linewidth=0.5, hatch=k.get("hatch")))
        else: fig.add_artist(Line2D([cx / W, (cx + hw / 2) / W, (cx + hw) / W], [(y + 2.7) / H] * 3, color=k["color"], ls=k.get("ls", "-"), lw=k.get("lw", 1.3), marker=k.get("marker"), markevery=[1] if k.get("marker") else None, ms=k.get("ms", 4), mfc=k.get("mfc", k["color"]), mec=k.get("mec", BLUE if k["color"] == "none" else k["color"]), mew=0.8))
        rich(fig, cx + hw + 3, y, p, ha="left", size=size); cx += hw + 3 + lw(p) + gap
def results():
    return json.load(open(HERE.parent / "results/aggregate.json"))
def save(fig, name, dirs=("figures",)):
    for d in dirs:
        o = HERE.parent / d; o.mkdir(exist_ok=True); fig.savefig(o / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
