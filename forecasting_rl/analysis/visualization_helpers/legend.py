import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------
# Settings – increase size as needed
# --------------------------------------------------
fig_width, fig_height = 6.0, 3.5   # adjust for bigger fonts
font_size_main = 18                # increased font size
font_size_title = 18

plt.rcParams.update({
    "font.size": font_size_main,
    "font.family": "serif",
})

# --------------------------------------------------
# Create empty figure
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(fig_width, fig_height))
ax.axis("off")

# --------------------------------------------------
# 1) COLOR LEGEND (split into 2 rows, 2 columns)
# --------------------------------------------------
color_handles = [
    Line2D([], [], color="#1f77b4", lw=4, label="Reward"),
    Line2D([], [], color="#d62728", lw=4, label="SAP+"),
    Line2D([], [], color="#9467bd", lw=4, label="IF"),
    Line2D([], [], color="#2ca02c", lw=4, label="WMU"),
]

legend_colors = ax.legend(
    handles=color_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.88),
    ncol=2,                     # split into 2 columns → 2 rows automatically
    frameon=False,
    handlelength=3.2,
    handletextpad=0.7,
    columnspacing=1.8,
)

ax.add_artist(legend_colors)

# --------------------------------------------------
# 2) LINESTYLE LEGEND (L = 2,5,10) with title
# --------------------------------------------------

# Title "Linestyle"
ax.text(
    0.5, 0.48,
    "Linestyle",
    ha="center",
    va="center",
    fontsize=font_size_title,
)

style_handles = [
    Line2D([], [], color="black", lw=3, ls="--", label=r"$L=2$"),
    Line2D([], [], color="black", lw=3, ls=":",  label=r"$L=5$"),
    Line2D([], [], color="black", lw=3, ls="-",  label=r"$L=10$"),
]

legend_styles = ax.legend(
    handles=style_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.20),
    ncol=3,
    frameon=False,
    handlelength=3.0,
    handletextpad=0.8,
    columnspacing=2.0,
)

fig.tight_layout()

# --------------------------------------------------
# Save
# --------------------------------------------------
fig.savefig("legend_forecasting_iclr.pdf", bbox_inches="tight")
fig.savefig("legend_forecasting_iclr.png", dpi=300, bbox_inches="tight")
plt.close(fig)
