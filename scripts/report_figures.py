"""Figures and summary numbers for the final report.

    python scripts/report_figures.py dataset results/p3_roundrobin_sampled_v2
    python scripts/report_figures.py models results/p3_roundrobin_sampled_v2/value_grid

Writes PNGs (300 dpi; ``--format pdf`` for vector) to ``analysis/charts/`` (``--out``
to change) and a JSON of the numbers quoted in the text next to them. Each subcommand covers one results section:

- ``dataset``: the bot round robin that generated the training data. Win rate of each
  bot against each other bot, of each bot overall, of each team overall, and of each
  team in the hands of each bot. Team win rates exclude mirror matches (a team against
  itself always wins exactly half), and ties count as half a win throughout.
- ``models``: the value-function grid of ``scripts/value_grid.py`` (its output
  directory). Standardized coefficients of the compact Monte Carlo logistic model, held-
  out log loss of every (features, model, target) at full data, learning curves over
  the fraction of training games, and a sweep of the linear TD(λ) step size α (test log
  loss after every iteration, on the grid's cached features and train/test split).
- ``bracket``: the single-elimination tournament of ``scripts/bracket.py`` (its
  ``results/<name>/bracket.json``). The bracket with series scores, turns per game per
  entrant, decision time per entrant, and decision time over the course of a game.

Error games are excluded everywhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from champions.agents.td_lambda import log_loss
from champions.eval.stats import side_scores, wilson_interval
from champions.sim.showdown import REPO_ROOT

# Reference palette (dataviz skill, light mode).
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
          "#ec4647"]
# Diverging blue (wins) <-> red (losses) with a neutral gray midpoint at 50%.
DIVERGING = LinearSegmentedColormap.from_list(
    "winloss", ["#ec4647", "#f6a3a3", "#efefef", "#9dc8f7", "#257de0"])

BOT_ORDER = ["random", "max_damage", "max_damage_eps", "speed_switch", "speed_switch_eps"]
BOT_LABELS = {
    "random": "Random",
    "max_damage": "Max damage",
    "max_damage_eps": "Max damage ε=0.3",
    "speed_switch": "Speed switch",
    "speed_switch_eps": "Speed switch ε=0.3",
    "max_damage_eps0.1": "Max damage ε=0.1",
    "mc_logistic_d1": "MC + logistic, depth 1",
    "td_logistic_d1": "TD(0.8) + logistic, depth 1",
    "mc_net_d2": "MC + network, depth 2",
    "td_net_d2": "TD(0.8) + network, depth 2",
}
#: The learned (search) agents of the bracket, each with a fixed categorical slot.
AGENT_COLORS = {"mc_logistic_d1": SERIES[0], "td_logistic_d1": SERIES[1],
                "mc_net_d2": SERIES[2], "td_net_d2": SERIES[3]}

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

#: File extension of the figures (``--format``).
FORMAT = "png"


def label(bot: str) -> str:
    return BOT_LABELS.get(bot, bot)


def short_team(team: str) -> str:
    return team.replace("sampled_", "")


def _clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def rate_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = df.groupby(by).win.agg(wins="sum", games="count").reset_index()
    out["rate"] = out["wins"] / out["games"]
    ci = [wilson_interval(w, n) for w, n in zip(out["wins"], out["games"], strict=True)]
    out["ci_low"], out["ci_high"] = zip(*ci, strict=True) if ci else ([], [])
    return out


# --------------------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------------------

def bot_matrix(s: pd.DataFrame, bots: list[str], path: Path) -> pd.DataFrame:
    """Row bot's win rate against the column bot (pooled over teams)."""
    table = rate_table(s[s["bot"] != s["opp_bot"]], ["bot", "opp_bot"])
    rates = table.pivot(index="bot", columns="opp_bot", values="rate").reindex(
        index=bots, columns=bots)
    n = len(bots)
    fig, ax = plt.subplots(figsize=(1.0 * n + 2.2, 0.75 * n + 1.0))
    im = ax.imshow(rates.to_numpy(dtype=float), cmap=DIVERGING, vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n), [label(b) for b in bots], rotation=30, ha="right")
    ax.set_yticks(range(n), [label(b) for b in bots])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            r = rates.iat[i, j]
            if np.isnan(r):
                ax.text(j, i, "–", ha="center", va="center", color=MUTED)
                continue
            ax.text(j, i, f"{100 * r:.0f}%", ha="center", va="center", fontsize=9,
                    color=SURFACE if abs(r - 0.5) > 0.3 else INK)
    ax.set_xlabel("opponent")
    ax.set_ylabel("bot")
    bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, format="{x:.0%}")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.set_label("row bot's win rate", color=MUTED)
    fig.savefig(path)
    plt.close(fig)
    return table


def dot_ci(table: pd.DataFrame, labels: list[str], path: Path, *, xlabel: str,
           height_per_row: float = 0.32) -> None:
    """Horizontal dot + Wilson 95% CI per row (``labels`` in ``table``'s row order),
    sorted by win rate, with a 50% reference line."""
    t = table.assign(label=labels).sort_values("rate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.5, 0.6 + height_per_row * len(t)))
    y = np.arange(len(t))
    ax.axvline(0.5, color=MUTED, linewidth=0.8, zorder=1)
    ax.hlines(y, t["ci_low"], t["ci_high"], color=SERIES[0], linewidth=2, zorder=2)
    ax.scatter(t["rate"], y, s=36, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5,
               zorder=3)
    ax.set_yticks(y, t["label"])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(xlabel)
    _clean_axes(ax)
    fig.savefig(path)
    plt.close(fig)


def bar_ci(table: pd.DataFrame, labels: list[str], path: Path, *, ylabel: str) -> None:
    """Vertical bars of win rate (``labels`` in ``table``'s row order), highest first,
    with Wilson 95% CIs as error bars and each rate printed above its bar."""
    t = table.assign(label=labels).sort_values("rate", ascending=False)
    t = t.reset_index(drop=True)
    x = np.arange(len(t))
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
    fig, ax = plt.subplots(figsize=(1.1 * len(t) + 1.2, 3.4))
    ax.bar(x, t["rate"], width=0.6, color=SERIES[0], zorder=2)
    ax.errorbar(x, t["rate"], yerr=err, fmt="none", ecolor=INK, elinewidth=1.2,
                capsize=4, zorder=3)
    ax.axhline(0.5, color=MUTED, linewidth=0.8, zorder=1)
    for xi, (r, hi) in enumerate(zip(t["rate"], t["ci_high"], strict=True)):
        ax.text(xi, hi + 0.015, f"{100 * r:.1f}%", ha="center", va="bottom",
                color=INK, fontsize=8)
    ax.set_xticks(x, t["label"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel(ylabel)
    _clean_axes(ax, grid_axis="y")
    fig.savefig(path)
    plt.close(fig)


def team_bot_heatmap(s: pd.DataFrame, bots: list[str], path: Path) -> pd.DataFrame:
    """Win rate of each team (rows) when played by each bot (columns), all opponents
    and opponent teams except the team itself."""
    t = rate_table(s[s["team"] != s["opp_team"]], ["team", "bot"])
    rates = t.pivot(index="team", columns="bot", values="rate").reindex(columns=bots)
    order = rates.mean(axis=1).sort_values(ascending=False).index
    rates = rates.loc[order]
    n_rows, n_cols = rates.shape
    fig, ax = plt.subplots(figsize=(0.95 * n_cols + 2.4, 0.3 * n_rows + 1.4))
    im = ax.imshow(rates.to_numpy(dtype=float), cmap=DIVERGING, vmin=0, vmax=1,
                   aspect="auto")
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n_cols), [label(b) for b in bots], rotation=30, ha="right")
    ax.set_yticks(range(n_rows), [f"team {short_team(x)}" for x in rates.index])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n_rows):
        for j in range(n_cols):
            r = rates.iat[i, j]
            if not np.isnan(r):
                ax.text(j, i, f"{100 * r:.0f}", ha="center", va="center", fontsize=7,
                        color=SURFACE if abs(r - 0.5) > 0.3 else INK)
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, format="{x:.0%}")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.set_label("team's win rate with this bot", color=MUTED)
    fig.savefig(path)
    plt.close(fig)
    return t


def turns_by_pairing(s: pd.DataFrame, bots: list[str], path: Path) -> pd.DataFrame:
    """Distribution of game length (turns) per bot pairing, as box plots."""
    games = s.drop_duplicates("game_id").copy()
    rank = {b: i for i, b in enumerate(bots)}
    games["pair"] = [
        " vs ".join(label(b) for b in sorted((x, y), key=rank.get))
        for x, y in zip(games["bot"], games["opp_bot"], strict=True)
    ]
    order = games.groupby("pair").turns.median().sort_values().index.tolist()
    data = [games.loc[games["pair"] == p, "turns"].to_numpy() for p in order]
    fig, ax = plt.subplots(figsize=(5.5, 0.6 + 0.34 * len(order)))
    ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0]},
               medianprops={"color": SERIES[0], "linewidth": 2},
               whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]})
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set_xlabel("turns per game (boxes: quartiles; whiskers: 1.5 IQR, outliers hidden)")
    _clean_axes(ax)
    fig.savefig(path)
    plt.close(fig)
    return games.groupby("pair").turns.describe()


def dataset(results_dir: Path, out: Path) -> dict:
    games = pd.read_parquet(results_dir / "games.parquet")
    turns = pd.read_parquet(results_dir / "turns.parquet", columns=["game_id", "bot",
                                                                    "force_switch",
                                                                    "order_kind",
                                                                    "random_action"])
    s = side_scores(games)
    present = set(s["bot"])
    bots = [b for b in BOT_ORDER if b in present] + sorted(present - set(BOT_ORDER))

    matrix = bot_matrix(s, bots, out / f"dataset_bot_matrix.{FORMAT}")
    overall = rate_table(s[s["bot"] != s["opp_bot"]], ["bot"])
    bar_ci(overall, [label(b) for b in overall["bot"]],
           out / f"dataset_bot_overall.{FORMAT}",
           ylabel="win rate vs the other bots (95% Wilson CI)")
    teams = rate_table(s[s["team"] != s["opp_team"]], ["team"])
    dot_ci(teams, [f"team {short_team(t)}" for t in teams["team"]],
           out / f"dataset_team_overall.{FORMAT}",
           xlabel="win rate, all bots pooled, mirror matches excluded (95% Wilson CI)")
    team_bot = team_bot_heatmap(s, bots, out / f"dataset_team_by_bot.{FORMAT}")
    length = turns_by_pairing(s, bots, out / f"dataset_turns.{FORMAT}")

    voluntary = turns[~turns["force_switch"]]
    switch_rate = (voluntary.assign(sw=voluntary["order_kind"] == "switch")
                   .groupby("bot").sw.mean())
    stats = {
        "results_dir": str(results_dir),
        "scheduled_games": len(games),
        "ok_games": int((games["status"] == "ok").sum()),
        "error_games": int((games["status"] != "ok").sum()),
        "ties": int((games["winner"] == "tie").sum()),
        "teams": int(games["team_a"].nunique()),
        "decisions": len(turns),
        "random_decisions": int(turns["random_action"].sum()),
        "mean_turns": float(games.loc[games["status"] == "ok", "turns"].mean()),
        "median_turns": float(games.loc[games["status"] == "ok", "turns"].median()),
        "voluntary_switch_rate": switch_rate.round(4).to_dict(),
        "bot_vs_bot": matrix.round(4).to_dict("records"),
        "bot_overall": overall.round(4).to_dict("records"),
        "team_overall": teams.sort_values("rate", ascending=False).round(4)
                             .to_dict("records"),
        "team_by_bot": team_bot.round(4).to_dict("records"),
        "turns_by_pairing": length.round(2).reset_index().to_dict("records"),
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------

TARGETS = ["MC", "TD(0)", "TD(0.5)", "TD(0.8)"]
COMBOS = [("generic", "logistic"), ("generic", "net"), ("wide", "logistic"),
          ("wide", "net")]
COMBO_LABELS = {("generic", "logistic"): "Compact, logistic",
                ("generic", "net"): "Compact, network",
                ("wide", "logistic"): "Wide, logistic",
                ("wide", "net"): "Wide, network"}


def _target(row: pd.Series) -> str:
    return "MC" if row["method"] == "mc" else f"TD({row['lam']:g})"


def feature_importance(grid_dir: Path, path: Path) -> pd.DataFrame:
    """Standardized logistic coefficients of the compact MC model: the change in the
    log-odds of winning per standard deviation of the feature."""
    import joblib

    model = joblib.load(grid_dir / "win_model_generic.joblib")
    coef = model.pipeline[-1].coef_[0]
    t = pd.DataFrame({"feature": model.names, "coef": coef})
    t = t.reindex(t["coef"].abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(5.5, 0.6 + 0.26 * len(t)))
    y = np.arange(len(t))
    colors = [SERIES[0] if c > 0 else SERIES[7] for c in t["coef"]]
    ax.barh(y, t["coef"], height=0.6, color=colors)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(y, t["feature"], fontfamily="monospace", fontsize=8)
    ax.set_xlabel("change in log-odds of winning per standard deviation "
                  "(blue: raises P(win), red: lowers it)")
    _clean_axes(ax)
    fig.savefig(path)
    plt.close(fig)
    return t.iloc[::-1]


def grid_heatmap(grid: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Held-out log loss (lower is better) per model and target, full training data."""
    full = grid[grid["fraction"] == 1.0].copy()
    full["target"] = full.apply(_target, axis=1)
    loss = full.pivot_table(index=["features", "model"], columns="target",
                            values="log_loss").reindex(index=COMBOS, columns=TARGETS)
    auc = full.pivot_table(index=["features", "model"], columns="target",
                           values="auc").reindex(index=COMBOS, columns=TARGETS)
    values = loss.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    blues = LinearSegmentedColormap.from_list("blues_r", ["#1b64be", "#84b9f3",
                                                           "#eef5fd"])
    # Cap the colour scale so one diverged fit does not wash out the rest; cells above
    # the cap take the lightest colour (their numbers are printed anyway).
    finite = np.sort(values[np.isfinite(values)])
    cap = min(finite[-1], finite[0] + 0.04)
    im = ax.imshow(values, cmap=blues, aspect="auto", vmin=finite[0], vmax=cap)
    ax.set_xticks(np.arange(-0.5, len(TARGETS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(COMBOS), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(len(TARGETS)), TARGETS)
    ax.set_yticks(range(len(COMBOS)), [COMBO_LABELS[c] for c in COMBOS])
    for spine in ax.spines.values():
        spine.set_visible(False)
    best = np.nanmin(values)
    lo = np.nanmin(values)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            dark = (cap - min(v, cap)) / (cap - lo + 1e-12) > 0.6
            text = f"{v:.4f}\nAUC {auc.iat[i, j]:.3f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                    color=SURFACE if dark else INK,
                    fontweight="bold" if v == best else "normal")
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.set_label("held-out log loss (lower is better)", color=MUTED)
    fig.savefig(path)
    plt.close(fig)
    return full


def learning_curves(grid: pd.DataFrame, path: Path) -> None:
    """Held-out log loss against the number of training games, one panel per model."""
    g = grid.copy()
    g["target"] = g.apply(_target, axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), sharex=True)
    for ax, combo in zip(axes.ravel(), COMBOS, strict=True):
        part = g[(g["features"] == combo[0]) & (g["model"] == combo[1])]
        for k, target in enumerate(TARGETS):
            line = part[part["target"] == target].sort_values("train_games")
            if line.empty:
                continue
            ax.plot(line["train_games"], line["log_loss"], color=SERIES[k],
                    linewidth=2, marker="o", markersize=4, label=target)
        ax.set_xscale("log")
        ticks = sorted(part["train_games"].unique())
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(COMBO_LABELS[combo], fontsize=9)
        _clean_axes(ax, grid_axis="y")
    for ax in axes[1]:
        ax.set_xlabel("training games (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("held-out log loss")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def step_size_sweep(grid_dir: Path, path: Path, alphas: list[float], lams: list[float],
                    iterations: int, seed: int, test_frac: float,
                    feature_sets: tuple[str, ...] = ("generic", "wide")) -> dict:
    """Test log loss after each batch TD(λ) iteration of the linear model, per step size
    α: one row of panels per feature set, one column per λ. Monte Carlo logistic
    regression on the same features as a reference line."""
    from champions.agents.td_lambda import fit_td_lambda
    from champions.agents.win_model import FEATURE_SETS, fit, split_games

    names_of = {"generic": "Compact", "wide": "Wide"}
    curves: dict = {"mc_log_loss": {}, "curves": {}}
    fig, axes = plt.subplots(len(feature_sets), len(lams),
                             figsize=(3.3 * len(lams), 2.8 * len(feature_sets)),
                             sharex=True, squeeze=False)
    for row, features in zip(axes, feature_sets, strict=True):
        df = pd.read_parquet(grid_dir / f"features_{features}.parquet")
        train, test = split_games(df, test_frac, seed)
        names = list(FEATURE_SETS[features][1])
        mc = fit(train, names)
        mc_loss = log_loss(mc.predict_proba(test[names].to_numpy(dtype=float))[:, 1],
                           test["won"].to_numpy())
        curves["mc_log_loss"][features] = mc_loss
        for ax, lam in zip(row, lams, strict=True):
            for k, alpha in enumerate(alphas):
                hist = np.array(fit_td_lambda(train, names, lam, alpha, iterations,
                                              test=test).history)
                curves["curves"][f"{features},lam={lam:g},alpha={alpha:g}"] = [
                    float(h) for h in hist]
                ax.plot(np.arange(1, len(hist) + 1), hist, color=SERIES[k],
                        linewidth=2, label=f"α = {alpha:g}")
            ax.axhline(mc_loss, color=MUTED, linewidth=0.8)
            ax.text(iterations, mc_loss - 0.003, "MC logistic", ha="right", va="top",
                    color=MUTED, fontsize=7.5)
            ax.set_ylim(mc_loss - 0.02, 0.75)
            ax.set_title(f"{names_of.get(features, features)} features, TD({lam:g})",
                         fontsize=9)
            _clean_axes(ax, grid_axis="y")
        row[0].set_ylabel("held-out log loss")
    for ax in axes[-1]:
        ax.set_xlabel("iteration")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return curves


def models(grid_dir: Path, out: Path, alphas: list[float], lams: list[float],
           iterations: int) -> dict:
    grid = pd.read_csv(grid_dir / "grid.csv")
    meta = json.loads((grid_dir / "grid.json").read_text("utf-8"))
    importance = feature_importance(grid_dir, out / f"models_importance.{FORMAT}")
    full = grid_heatmap(grid, out / f"models_grid.{FORMAT}")
    learning_curves(grid, out / f"models_learning_curves.{FORMAT}")
    sweep = step_size_sweep(grid_dir, out / f"models_step_size.{FORMAT}", alphas, lams,
                            iterations, meta.get("seed", 0), meta.get("test_frac", 0.2))
    final = {k: (v[-1] if v else None) for k, v in sweep["curves"].items()}
    stats = {
        "grid_dir": str(grid_dir),
        "test_games": meta.get("test_games"),
        "importance": importance.round(4).to_dict("records"),
        "full_data": full[["features", "model", "target", "train_games", "train_rows",
                           "fit_seconds", "log_loss", "brier", "accuracy", "auc"]]
                     .round(4).to_dict("records"),
        "step_size": {"mc_log_loss": sweep["mc_log_loss"], "final_log_loss": final},
    }
    (out / "models_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    return stats


# --------------------------------------------------------------------------------------
# bracket
# --------------------------------------------------------------------------------------

def draw_bracket(bracket: dict, path: Path) -> None:
    """Bracket diagram: one column per round, each series a pair of boxes with the
    entrants' game wins, the winner's box filled; lines lead winners to the next round."""
    rounds = bracket["rounds"]
    n_first = 2 * len(rounds[0]["series"])
    box_w, box_h, gap_x = 2.9, 0.42, 0.75
    fig_w = len(rounds) * (box_w + gap_x) + box_w + 0.3
    fig, ax = plt.subplots(figsize=(fig_w, 0.62 * n_first + 0.8))
    ax.set_xlim(-0.1, fig_w)
    ax.set_ylim(-0.6, n_first)
    ax.invert_yaxis()
    ax.axis("off")

    def box(x: float, y: float, text: str, score: str, won: bool) -> None:
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y - box_h / 2), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="#cce3fd" if won else SURFACE, edgecolor=SERIES[0] if won else GRID,
            linewidth=1.2))
        ax.text(x + 0.1, y, text, va="center", ha="left", fontsize=7.5, color=INK,
                fontweight="bold" if won else "normal")
        if score:
            ax.text(x + box_w - 0.1, y, score, va="center", ha="right", fontsize=8,
                    color=INK, fontweight="bold" if won else "normal")

    # y positions of each slot per round: first round evenly spaced, later rounds at
    # the midpoint of the two feeding slots.
    ys = [float(i) for i in range(n_first)]
    for r, rnd in enumerate(rounds):
        x = r * (box_w + gap_x)
        new_ys = []
        for i, sr in enumerate(rnd["series"]):
            ya, yb = ys[2 * i], ys[2 * i + 1]
            for name, y, w in ((sr["bot_a"], ya, sr["wins_a"]), (sr["bot_b"], yb,
                                                                  sr["wins_b"])):
                box(x, y, label(name), f"{w:g}", sr["winner"] == name)
            ymid = (ya + yb) / 2
            new_ys.append(ymid)
            xr = x + box_w
            ax.plot([xr, xr + gap_x / 2, xr + gap_x / 2, xr + gap_x / 2, xr],
                    [ya, ya, ymid, yb, yb], color=MUTED, linewidth=0.8)
            ax.plot([xr + gap_x / 2, xr + gap_x], [ymid, ymid], color=MUTED, linewidth=0.8)
        ax.text(x + box_w / 2, -0.55, "Final" if len(rnd["series"]) == 1 else
                f"Round {rnd['round']}", ha="center", va="center", fontsize=9, color=MUTED)
        ys = new_ys
    x = len(rounds) * (box_w + gap_x)
    box(x, ys[0], label(bracket["champion"]), "", True)
    ax.text(x + box_w / 2, -0.55, "Champion", ha="center", va="center", fontsize=9,
            color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def _bracket_data(bracket: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Games and turns of the whole tournament: seeding round robin (if any) and every
    bracket round and decider, with a ``stage`` column ("seeding" or "bracket")."""
    dirs = []
    if "seeding" in bracket:
        dirs.append(bracket["seeding"]["config"].rsplit("/", 1)[-1].removesuffix(".yaml"))
    for rnd in bracket["rounds"]:
        dirs.append(rnd["config"].rsplit("/", 1)[-1].removesuffix(".yaml"))
        for sr in rnd["series"]:
            dirs += [d["results_dir"] for d in sr["deciders"]]
    games, turns = [], []
    for d in dict.fromkeys(dirs):
        rd = REPO_ROOT / "results" / d
        stage = "seeding" if d.endswith("_seeding") else "bracket"
        g = pd.read_parquet(rd / "games.parquet").assign(results_dir=d, stage=stage)
        t = pd.read_parquet(rd / "turns.parquet", columns=[
            "game_id", "side", "bot", "turn", "decision_index", "decision_ms",
            "force_switch", "order_kind"]).assign(results_dir=d, stage=stage)
        games.append(g)
        turns.append(t)
    return pd.concat(games, ignore_index=True), pd.concat(turns, ignore_index=True)


def _entrant_order(bracket: dict) -> list[str]:
    """Champion first, then by the round each entrant was eliminated in (later first)."""
    out = [bracket["champion"]]
    for rnd in reversed(bracket["rounds"]):
        for sr in rnd["series"]:
            loser = sr["bot_b"] if sr["winner"] == sr["bot_a"] else sr["bot_a"]
            if loser not in out:
                out.append(loser)
    return out


def bracket_turns(games: pd.DataFrame, order: list[str], path: Path) -> pd.DataFrame:
    """Turns per game for every game each entrant played (box plots)."""
    s = side_scores(games)
    data = [s.loc[s["bot"] == b, "turns"].to_numpy() for b in order]
    fig, ax = plt.subplots(figsize=(5.8, 0.6 + 0.4 * len(order)))
    ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=True,
               patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0]},
               medianprops={"color": SERIES[0], "linewidth": 2},
               whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": SERIES[0],
                           "markeredgecolor": "none", "alpha": 0.6})
    for i, d in enumerate(data, start=1):
        ax.text(1.01, i, f"n = {len(d)}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(1, len(order) + 1), [label(b) for b in order])
    ax.invert_yaxis()
    ax.set_xlabel("turns per game (boxes: quartiles; whiskers: 1.5 IQR; dots: outliers)")
    _clean_axes(ax)
    fig.savefig(path)
    plt.close(fig)
    return s.groupby("bot").turns.describe()


def seeding_matrix(bracket: dict, games: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Seeding round robin: games won by the row entrant against the column entrant
    (out of the series length), rows and columns in seed order."""
    table = bracket["seeding"]["standings"]
    order = [r["entrant"] for r in table]
    s = side_scores(games[games["stage"] == "seeding"])
    wins = s.groupby(["bot", "opp_bot"]).win.agg(["sum", "count"]).reset_index()
    rate = wins.assign(rate=wins["sum"] / wins["count"]).pivot(
        index="bot", columns="opp_bot", values="rate").reindex(index=order, columns=order)
    won = wins.pivot(index="bot", columns="opp_bot", values="sum").reindex(
        index=order, columns=order)
    n = len(order)
    fig, ax = plt.subplots(figsize=(0.85 * n + 3.6, 0.55 * n + 1.4))
    im = ax.imshow(rate.to_numpy(dtype=float), cmap=DIVERGING, vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n), [str(r["seed"]) for r in table])
    ax.set_yticks(range(n), [f"{r['seed']}. {label(r['entrant'])}  "
                             f"({r['series_won']:g} series)" for r in table])
    for spine in ax.spines.values():
        spine.set_visible(False)
    games_per = bracket["seeding"]["games_per_pair"]
    for i in range(n):
        for j in range(n):
            r = rate.iat[i, j]
            if np.isnan(r):
                continue
            w = won.iat[i, j]
            ax.text(j, i, f"{w:g}–{games_per - w:g}", ha="center", va="center",
                    fontsize=7.5, color=SURFACE if abs(r - 0.5) > 0.3 else INK,
                    fontweight="bold" if w > games_per / 2 else "normal")
    ax.set_xlabel("opponent (seed)")
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, format="{x:.0%}")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.set_label("row entrant's share of games won", color=MUTED)
    fig.savefig(path)
    plt.close(fig)
    return rate


def bracket_decision_time(turns: pd.DataFrame, order: list[str], path: Path) -> pd.DataFrame:
    """Distribution of decision time per entrant (log scale)."""
    t = turns[turns["decision_ms"] > 0]
    data = [t.loc[t["bot"] == b, "decision_ms"].to_numpy() for b in order]
    fig, ax = plt.subplots(figsize=(5.8, 0.6 + 0.4 * len(order)))
    ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=False,
               patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0]},
               medianprops={"color": SERIES[0], "linewidth": 2},
               whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]})
    for i, d in enumerate(data, start=1):
        if len(d):
            ax.text(np.max(d) * 1.4, i, f"median {np.median(d):,.2f} ms", va="center",
                    fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_yticks(range(1, len(order) + 1), [label(b) for b in order])
    ax.invert_yaxis()
    ax.set_xlabel("decision time, ms (log scale; boxes: quartiles; whiskers: 1.5 IQR)")
    _clean_axes(ax)
    fig.savefig(path)
    plt.close(fig)
    return t.groupby("bot").decision_ms.describe(percentiles=[0.5, 0.9])


def bracket_time_by_turn(turns: pd.DataFrame, path: Path, max_turn: int = 15) -> pd.DataFrame:
    """Median decision time against the turn of the game, for the search agents."""
    t = turns[(turns["bot"].isin(AGENT_COLORS)) & (turns["turn"] <= max_turn)
              & (~turns["force_switch"])]
    med = t.groupby(["bot", "turn"]).decision_ms.agg(["median", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for bot, color in AGENT_COLORS.items():
        m = med[(med["bot"] == bot) & (med["count"] >= 3)]
        if m.empty:
            continue
        ax.plot(m["turn"], m["median"], color=color, linewidth=2, marker="o",
                markersize=4, label=label(bot))
    ax.set_yscale("log")
    ax.set_xlabel(f"turn of the game (turns with at least 3 decisions, up to {max_turn})")
    ax.set_ylabel("median decision time, ms (log)")
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    _clean_axes(ax, grid_axis="y")
    fig.savefig(path)
    plt.close(fig)
    return med


def bracket(bracket_json: Path, out: Path) -> dict:
    data = json.loads(bracket_json.read_text("utf-8"))
    games, turns = _bracket_data(data)
    order = _entrant_order(data)
    draw_bracket(data, out / f"bracket.{FORMAT}")
    if "seeding" in data:
        seeding_matrix(data, games, out / f"bracket_seeding.{FORMAT}")
    length = bracket_turns(games, order, out / f"bracket_turns.{FORMAT}")
    timing = bracket_decision_time(turns, order, out / f"bracket_decision_time.{FORMAT}")
    by_turn = bracket_time_by_turn(turns, out / f"bracket_time_by_turn.{FORMAT}")
    stats = {
        "bracket": str(bracket_json),
        "champion": data["champion"],
        "series": [sr for rnd in data["rounds"] for sr in rnd["series"]],
        "games": len(games),
        "games_by_stage": games.groupby("stage").size().to_dict(),
        "seeding": data.get("seeding"),
        "game_record": side_scores(games).groupby("bot").win.agg(["sum", "count"])
                       .reset_index().to_dict("records"),
        "error_games": int((games["status"] != "ok").sum()),
        "turns_per_game": length.round(2).reset_index().to_dict("records"),
        "decision_ms": timing.round(3).reset_index().to_dict("records"),
        "decision_ms_by_turn": by_turn.round(3).to_dict("records"),
    }
    (out / "bracket_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dataset", help="bot round robin that generated the training data")
    p.add_argument("results_dir", type=Path)
    p = sub.add_parser("models", help="value-function grid (scripts/value_grid.py output)")
    p.add_argument("grid_dir", type=Path)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1, 2, 4, 8])
    p.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.8])
    p.add_argument("--iterations", type=int, default=300)
    p = sub.add_parser("bracket", help="single-elimination bracket (scripts/bracket.py)")
    p.add_argument("bracket_json", type=Path)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "analysis" / "charts")
    parser.add_argument("--format", choices=["png", "pdf"], default="png")
    args = parser.parse_args()
    global FORMAT
    FORMAT = args.format
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "dataset":
        stats = dataset(args.results_dir, args.out)
        print(json.dumps({k: v for k, v in stats.items()
                          if not isinstance(v, (list, dict))}, indent=1))
        print("voluntary switch rate:", stats["voluntary_switch_rate"])
        for r in stats["bot_overall"]:
            print(f"  {r['bot']:<18} {100 * r['rate']:5.1f}% "
                  f"[{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}] n={r['games']}")
    elif args.command == "models":
        stats = models(args.grid_dir, args.out, args.alphas, args.lams, args.iterations)
        for r in stats["importance"]:
            print(f"  {r['feature']:<22} {r['coef']:+.3f}")
        for r in stats["full_data"]:
            print(f"  {r['features']:<8} {r['model']:<9} {r['target']:<8} "
                  f"log loss {r['log_loss']:.4f}  AUC {r['auc']:.3f}")
        print("step size:", json.dumps(stats["step_size"], indent=1))
    elif args.command == "bracket":
        stats = bracket(args.bracket_json, args.out)
        print("champion:", stats["champion"], "| games:", stats["games"],
              "| errors:", stats["error_games"])
        for r in stats["decision_ms"]:
            print(f"  {r['bot']:<20} median {r['50%']:9.3f} ms  p90 {r['90%']:9.3f} ms")
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
