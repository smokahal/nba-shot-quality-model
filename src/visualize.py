import io
import base64
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Arc, Circle, Rectangle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def draw_court(ax, color="black", lw=1.5, outer_lines=False):
    basket = Circle((0, 0), radius=7.5, linewidth=lw, color=color, fill=False)
    backboard = patches.FancyArrowPatch((-30, -7.5), (30, -7.5), arrowstyle="-", color=color, lw=lw)
    outer_box = Rectangle((-80, -47.5), 160, 190, linewidth=lw, color=color, fill=False)
    inner_box = Rectangle((-60, -47.5), 120, 190, linewidth=lw, color=color, fill=False)
    top_free_throw = Arc((0, 142.5), 120, 120, theta1=0, theta2=180, linewidth=lw, color=color)
    bottom_free_throw = Arc((0, 142.5), 120, 120, theta1=180, theta2=0, linewidth=lw, color=color, linestyle="dashed")
    restricted = Arc((0, 0), 80, 80, theta1=0, theta2=180, linewidth=lw, color=color)
    corner_three_a = patches.FancyArrowPatch((-220, -47.5), (-220, 92.5), arrowstyle="-", color=color, lw=lw)
    corner_three_b = patches.FancyArrowPatch((220, -47.5), (220, 92.5), arrowstyle="-", color=color, lw=lw)
    three_arc = Arc((0, 0), 475, 475, theta1=22, theta2=158, linewidth=lw, color=color)
    center_outer = Arc((0, 422.5), 120, 120, theta1=180, theta2=0, linewidth=lw, color=color)

    court_elements = [
        basket, backboard, outer_box, inner_box,
        top_free_throw, bottom_free_throw, restricted,
        corner_three_a, corner_three_b, three_arc,
        center_outer,
    ]
    if outer_lines:
        court_elements.append(Rectangle((-250, -47.5), 500, 470, linewidth=lw, color=color, fill=False))

    for el in court_elements:
        ax.add_patch(el)

    ax.set_xlim(-250, 250)
    ax.set_ylim(-47.5, 422.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def plot_shot_chart(shots_df, model, X, title, filter_mask=None, save_path=None, return_fig=False):
    df = shots_df.copy()
    xfg = model.predict_proba(X)[:, 1]
    df["xFG"] = xfg

    if filter_mask is not None:
        df = df[filter_mask].reset_index(drop=True)

    if df.empty:
        return None if return_fig else print("No shots match the selected filter.")

    fig, ax = plt.subplots(figsize=(10, 9))
    draw_court(ax, outer_lines=True)

    norm = Normalize(vmin=0.2, vmax=0.7)
    cmap = plt.cm.RdYlGn

    made = df[df["SHOT_MADE_FLAG"] == 1]
    missed = df[df["SHOT_MADE_FLAG"] == 0]

    ax.scatter(missed["LOC_X"], missed["LOC_Y"], c=missed["xFG"], cmap=cmap, norm=norm,
               s=18, marker="x", alpha=0.6, linewidths=0.8, label="Miss")
    ax.scatter(made["LOC_X"], made["LOC_Y"], c=made["xFG"], cmap=cmap, norm=norm,
               s=25, marker="o", alpha=0.7, linewidths=0, label="Make")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cbar.set_label("xFG%", fontsize=11)
    cbar.set_ticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    cbar.set_ticklabels(["20%", "30%", "40%", "50%", "60%", "70%"])

    actual_fg = df["SHOT_MADE_FLAG"].mean()
    avg_xfg = df["xFG"].mean()
    ax.set_title(f"{title}\nShots: {len(df)}  |  Actual FG%: {actual_fg:.1%}  |  Model xFG%: {avg_xfg:.1%}",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    plt.tight_layout()

    if return_fig:
        return fig
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_hexbin_chart(shots_df, model, X, title, filter_mask=None, save_path=None, return_fig=False):
    df = shots_df.copy()
    xfg = model.predict_proba(X)[:, 1]
    df["xFG"] = xfg

    if filter_mask is not None:
        df = df[filter_mask].reset_index(drop=True)

    if df.empty:
        return None if return_fig else print("No shots match the selected filter.")

    fig, ax = plt.subplots(figsize=(10, 9))
    draw_court(ax, outer_lines=True)

    hb = ax.hexbin(df["LOC_X"], df["LOC_Y"], C=df["xFG"], gridsize=25, cmap="RdYlGn",
                   reduce_C_function=np.mean, vmin=0.2, vmax=0.7,
                   extent=(-250, 250, -47.5, 422.5), alpha=0.75, mincnt=3)

    cbar = plt.colorbar(hb, ax=ax, fraction=0.03, pad=0.01)
    cbar.set_label("Avg xFG%", fontsize=11)
    cbar.set_ticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    cbar.set_ticklabels(["20%", "30%", "40%", "50%", "60%", "70%"])

    actual_fg = df["SHOT_MADE_FLAG"].mean()
    avg_xfg = df["xFG"].mean()
    ax.set_title(f"{title}\nShots: {len(df)}  |  Actual FG%: {actual_fg:.1%}  |  Model xFG%: {avg_xfg:.1%}",
                 fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    if return_fig:
        return fig
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_zone_breakdown(shots_df, model, X, player_name, filter_mask=None, return_fig=False):
    df = shots_df.copy()
    xfg = model.predict_proba(X)[:, 1]
    df["xFG"] = xfg

    if filter_mask is not None:
        df = df[filter_mask].reset_index(drop=True)

    if df.empty:
        return None if return_fig else print("No shots match the selected filter.")

    zone_stats = (
        df.groupby("SHOT_ZONE_BASIC")
        .agg(FGA=("SHOT_MADE_FLAG", "count"), FGM=("SHOT_MADE_FLAG", "sum"), xFG_sum=("xFG", "sum"))
        .assign(FG_PCT=lambda d: d["FGM"] / d["FGA"], xFG_PCT=lambda d: d["xFG_sum"] / d["FGA"])
        .sort_values("FGA", ascending=False)
    )

    zones = zone_stats.index.tolist()
    x = np.arange(len(zones))
    width = 0.35

    fig, ax = plt.subplots(figsize=(16, 7))
    bars1 = ax.bar(x - width / 2, zone_stats["FG_PCT"], width, label="Actual FG%", color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + width / 2, zone_stats["xFG_PCT"], width, label="Model xFG%", color="coral", alpha=0.85)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)

    for i, (zone, row) in enumerate(zone_stats.iterrows()):
        ax.text(i, -0.025, f"n={row['FGA']}", ha="center", fontsize=8, color="gray")

    ax.set_title(f"{player_name} — FG% vs xFG% by Zone", fontsize=13, fontweight="bold")
    ax.set_ylabel("Field Goal %")
    ax.set_xticks(x)
    ax.set_xticklabels(zones, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, max(zone_stats["FG_PCT"].max(), zone_stats["xFG_PCT"].max()) + 0.1)
    ax.legend(fontsize=10)
    ax.axhline(y=df["SHOT_MADE_FLAG"].mean(), color="steelblue", linestyle="--", alpha=0.4, linewidth=0.8)
    ax.axhline(y=df["xFG"].mean(), color="coral", linestyle="--", alpha=0.4, linewidth=0.8)
    plt.tight_layout()

    if return_fig:
        return fig
    plt.show()
    plt.close(fig)
