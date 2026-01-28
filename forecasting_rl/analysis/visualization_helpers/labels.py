

x_labels = {
    "forecasting_loss_weight": r"$\lambda$",
    "forecasting_penalty": r"$\kappa$",
    "alpha": r"$\alpha$",
}

text_sizes = {
    1: {       
        "font.size": 9,      # base text
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
    },
    3: {
        "font.size": 10,       # base
        "axes.labelsize": 11,  # axis labels
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "lines.markersize": 6,
    },
    6: {
        "font.size": 12,       # base (need to oversize more since plots shrink a lot)
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
    },
}