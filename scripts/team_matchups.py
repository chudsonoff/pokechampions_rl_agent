"""Team-vs-team results of a tournament, pooled over bots: a heatmap and a table.

    python scripts/team_matchups.py results/p3_belief_vs_maxdmg

Cell (row y, column x) is the number of games team y won against team x, out of all
games between the two teams (either side, any bots; ties count half). The diagonal
(mirror matches) is left blank. Writes ``<results_dir>/team_matchups.png`` and
``team_matchups.csv`` (wins, games and win rate per ordered pair) and prints the table.
Status-"error" games are excluded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from champions.eval.stats import side_scores

# Sequential blue ramp (light = few wins, dark = many), steps 100..700
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, MUTED, SURFACE = "#1f1f1d", "#6b6a66", "#ffffff"


def matchups(games: pd.DataFrame) -> pd.DataFrame:
    """One row per ordered (team, opponent): wins (ties half), games, rate."""
    df = side_scores(games).rename(columns={"opp_team": "opponent"})
    out = df.groupby(["team", "opponent"]).win.agg(wins="sum", games="count").reset_index()
    out["rate"] = out["wins"] / out["games"]
    return out


def short(name: str) -> str:
    return name.replace("sampled_", "")


def heatmap(table: pd.DataFrame, title: str, path: Path) -> None:
    teams = sorted(set(table["team"]) | set(table["opponent"]))
    wins = table.pivot(index="team", columns="opponent", values="wins").reindex(
        index=teams, columns=teams)
    games = table.pivot(index="team", columns="opponent", values="games").reindex(
        index=teams, columns=teams)
    n = len(teams)
    size = max(5.5, 0.42 * n + 2)
    fig, ax = plt.subplots(figsize=(size + 1.2, size), facecolor=SURFACE)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    cmap.set_bad(SURFACE)
    vmax = float(np.nanmax(games.to_numpy()))
    im = ax.imshow(wins.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=vmax)
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n), [short(t) for t in teams], color=MUTED, fontsize=9)
    ax.set_yticks(range(n), [short(t) for t in teams], color=MUTED, fontsize=9)
    ax.tick_params(length=0)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("opponent team", color=MUTED, fontsize=10)
    ax.set_ylabel("team (games won)", color=MUTED, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    font = 9 if n <= 8 else 6.5
    for i in range(n):
        for j in range(n):
            w, g = wins.iat[i, j], games.iat[i, j]
            if np.isnan(w):
                continue
            dark = w / vmax > 0.55
            label = f"{w:g}/{g:g}" if n <= 8 else f"{w:g}"
            ax.text(j, i, label, ha="center", va="center", fontsize=font,
                    color=SURFACE if dark else INK)
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("games won", color=MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    games_per_pair = sorted({int(v) for v in games.to_numpy().ravel() if not np.isnan(v)})
    ax.set_title(f"{title}\nrow team's wins vs column team\n"
                 f"(of {'/'.join(map(str, games_per_pair))} games, all bots pooled)",
                 color=INK, fontsize=10, loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    games = pd.read_parquet(args.results_dir / "games.parquet")
    table = matchups(games)
    table.to_csv(args.results_dir / "team_matchups.csv", index=False)
    heatmap(table, args.results_dir.name, args.results_dir / "team_matchups.png")
    rates = table.pivot(index="team", columns="opponent", values="rate")
    rates.index, rates.columns = map(short, rates.index), map(short, rates.columns)
    print("Win rate of the row team against the column team:")
    print((100 * rates).round(0).to_string(na_rep="-"))
    overall = table.groupby("team")[["wins", "games"]].sum()
    overall["rate"] = overall["wins"] / overall["games"]
    overall.index = map(short, overall.index)
    print("\nOverall:")
    print(overall.sort_values("rate", ascending=False).round(2).to_string())
    print(f"\nwrote {args.results_dir / 'team_matchups.png'}")


if __name__ == "__main__":
    main()
