# render_benchmark.py
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ---------- Data ----------
headers = ["MODEL", "AVG SCORE", "MAIN FIRES", "SIDE FIRES", "SOLVED %"]
rows = [
    ("1. Random (Untrained)",     "-175.88",  "23.6",  "43.5",  "0%"),
    ("2. PPO Baseline",             "121.97", "287.0", "139.0", "35%"),
    ("3. Reward-Hacked (Hover)",   "-69.84", "503.6", "256.9",  "0%"),
    ("4. Fixed Reward",             "149.40", "149.1",  "87.0", "65%"),
    ("5. Eco-Fuel (Suicide Burn)",  "240.54",  "73.5",  "37.6", "85%"),
]
winner_idx = 4

# ---------- Palette (GitHub dark) ----------
bg          = "#ffffff"
panel       = "#f6f8fa"
border      = "#d0d7de"
header_text = "#57606a"
row_text    = "#24292f"
muted       = "#6e7781"
win_bg      = "#dafbe1"
win_text    = "#1a7f37"
win_border  = "#2da44e"
title_color = "#0d1117"
subtitle    = "#57606a"

# ---------- Figure ----------
fig = plt.figure(figsize=(12, 6.2), dpi=200)
fig.patch.set_facecolor(bg)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off"); ax.set_facecolor(bg)

# ---------- Title ----------
fig.text(0.5, 0.93, "5 Agent Configurations Compared",
         ha="center", va="center", color=title_color,
         fontsize=19, fontweight="bold")
fig.text(0.5, 0.87, "PPO · 500k timesteps each · 20 eval episodes · fixed seeds",
         ha="center", va="center", color=subtitle,
         fontsize=10.5, style="italic")

# ---------- Column layout ----------
col_x     = [0.05, 0.42, 0.60, 0.78, 0.95]
col_align = ["left", "right", "right", "right", "right"]

# ---------- Rows ----------
top_y    = 0.78
row_h    = 0.105
header_y = top_y
first_y  = top_y - row_h

# Header strip
ax.add_patch(patches.Rectangle(
    (0.03, header_y - 0.035), 0.94, 0.07,
    facecolor=panel, edgecolor=border, linewidth=1))
for label, x, align in zip(headers, col_x, col_align):
    fig.text(x, header_y, label, ha=align, va="center",
             color=header_text, fontsize=10.5,
             fontweight="bold", family="DejaVu Sans Mono")

# Data rows
for i, row in enumerate(rows):
    y = first_y - i * row_h
    is_winner = (i == winner_idx)

    row_bg   = win_bg if is_winner else (panel if i % 2 == 0 else bg)
    row_edge = win_border if is_winner else "none"
    ax.add_patch(patches.Rectangle(
        (0.03, y - row_h/2 + 0.01), 0.94, row_h - 0.02,
        facecolor=row_bg, edgecolor=row_edge,
        linewidth=1.5 if is_winner else 0))

    for j, (val, x, align) in enumerate(zip(row, col_x, col_align)):
        fig.text(x, y, val, ha=align, va="center",
                 color=win_text if is_winner else row_text,
                 fontsize=11,
                 fontweight="bold" if is_winner else "normal",
                 family="DejaVu Sans" if j == 0 else "DejaVu Sans Mono")

# ---------- Footer ----------
fig.text(0.5, 0.05, "4× fewer main-engine activations than baseline · 85% of episodes scored ≥200",
         ha="center", va="center", color=muted, fontsize=10, style="italic")

# ---------- Save ----------
out = "benchmark_table.png"
fig.savefig(out, dpi=200, facecolor=bg)
print(f"Saved: {out}")