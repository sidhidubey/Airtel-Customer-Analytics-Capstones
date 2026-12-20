
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

def chart_city_bar(tickets):
    closed = tickets.loc[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots()
    means.plot(kind="bar", ax=ax)
    ax.set_title(f"Mean resolution time by metro city: {means.mean():.1f} hours")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)
    return fig

def chart_resolution_hist(tickets):
    x = tickets.loc[tickets["resolution_hours"].notna(), "resolution_hours"]
    fig, ax = plt.subplots()
    ax.hist(x, bins=30)
    ax.set_title(f"Closed-ticket resolution times: mean {x.mean():.1f} hours")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    return fig

def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    ax.set_title(f"Feature correlation matrix: {len(corr.columns)} numeric features")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    return fig
