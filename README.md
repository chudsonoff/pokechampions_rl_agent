# Pokémon Champions: an offline-RL battle agent

An agent that plays Pokémon Champions singles battles (bring 3 of 6, as on the in-game
ladder), simulated on a local Pokémon Showdown server through
[poke-env](https://github.com/hsahovic/poke-env). It learns **offline**:

1. Heuristic bots play a large round robin. Every decision is logged with a JSON
   snapshot of the battle state.
2. Value functions V(s) = P(win | s) are fitted to those games by Monte Carlo and by
   batch TD(λ), with both logistic regression and a small neural network.
3. A search agent uses a value function to score every (own action, opponent action)
   pair one or two turns ahead. It plays the equilibrium mixed strategy of that
   simultaneous-move game, under a Bayesian belief over the opponent's hidden sets.
4. A seeded tournament compares the learned agents with the bots.

The report's figures and the numbers quoted in it are in `analysis/charts/`.

## Setup

You need Python 3.11+, Node.js, and Git Bash on Windows (for the shell script).

```bash
pip install -e ".[dev,nn]"     # nn = PyTorch for the network value function;
                               # CPU wheels are enough:
                               # pip install torch --index-url https://download.pytorch.org/whl/cpu

# Pokémon Showdown is cloned next to this repo (or set SHOWDOWN_DIR to a clone)
git clone https://github.com/smogon/pokemon-showdown.git ../pokemon-showdown
scripts/start_showdown.sh      # serves http://localhost:8000; leave it running
python scripts/smoke_test.py   # optional: checks the whole stack with two random bots
```

The server is only needed to **play games**. Fitting models, making figures and the tests
all run offline. Results go to `results/` and data pulls to `data/`; both are gitignored.

> **Run the server only on a trusted network.** `start_showdown.sh` starts Showdown with
> `--no-security` (no login checks), and it listens on all network interfaces on port
> 8000, so other machines on your network can connect while it runs. Stop it (Ctrl+C)
> when you are done, or firewall port 8000.

## Reproducing the experiments

Every run is driven by a YAML config in `configs/`. A config's results are written to
`results/<config name>/`:

| File | Contents |
|---|---|
| `games.parquet` | one row per game |
| `turns.parquet` | one row per decision, with the state snapshot |
| `summary.json` | win rates with Wilson 95% CIs, and Bradley-Terry ratings |
| `config.yaml` | the config that was run |
| `run_meta.json` | seeds, git commit, package versions, Showdown commit |

Showdown's battle RNG is not seeded, so a rerun is statistically equivalent to the
original, not identical.

```bash
# 0. Check the harness: random vs max_damage, 100 games
python scripts/run_eval.py configs/experiments/smoke.yaml

# 1. The training dataset: 5 heuristic bots (two of them ε = 0.3), bring-3-of-6 on 20
#    sampled teams, 8000 games. Teams sampled_20..24 are held out for evaluation.
python scripts/run_eval.py configs/experiments/p3_roundrobin_sampled_v2.yaml

# 2. Value functions on that dataset: the grid of {compact, wide features} x
#    {logistic, network} x {MC, TD(0), TD(0.5), TD(0.8)} x training fractions
#    -> results/p3_roundrobin_sampled_v2/value_grid/ (models, grid.csv, cached features)
python scripts/value_grid.py results/p3_roundrobin_sampled_v2 \
    --priors teams/singles_6v6/sampled_v2/priors.json
#    The bracket's TD(0.8) wide logistic model uses step size α = 1 (α = 2 diverges)
python scripts/train_win_model.py results/p3_roundrobin_sampled_v2 --features wide \
    --method td --lam 0.8 --alpha 1 --priors teams/singles_6v6/sampled_v2/priors.json

# 3. Final tournament: 4 learned agents vs 4 bots on held-out team sampled_22, with a
#    seeding round robin (best of 11) then a seeded best-of-51 bracket. The round
#    configs it generates are committed (configs/experiments/p4_seeded_*.yaml); rounds
#    whose results/ already exist are reused, not replayed.
python scripts/bracket.py configs/brackets/p4_seeded_bracket.yaml

# 4. The report's figures and quoted numbers -> analysis/charts/
python scripts/report_figures.py dataset results/p3_roundrobin_sampled_v2
python scripts/report_figures.py models results/p3_roundrobin_sampled_v2/value_grid
python scripts/report_figures.py bracket results/p4_seeded/bracket.json
```

### Other experiments

Each of these configs is run the same way, with `python scripts/run_eval.py <config>`:

| Config | What it tests |
|---|---|
| `p3_roundrobin_balance_a` | first dataset: 3 bots, one fixed 3v3 team |
| `p3_search_eval` | known-sets search agent (`type: search`) on that team; its model comes from `train_win_model.py results/p3_roundrobin_balance_a` |
| `p3_speed_switch_smoke` | speed-switch bot vs random and max_damage |
| `p3_roundrobin_sampled_small` | the earlier dataset, on the v1 team pool |
| `p3_belief_vs_maxdmg*` | belief-search variants vs max_damage, on held-out teams |
| `p3_belief_depth2_vs_maxdmg` | depth-2 search vs max_damage |
| `p4_exhibition_final` | 5 games between the finalists, saving HTML replays |

The `p3_belief_*` configs use models from three grids on `p3_roundrobin_sampled_small`
(v1 priors, `teams/singles_6v6/sampled/priors.json`), fitted as the wide feature set
grew:

| Grid | Wide features |
|---|---|
| `value_grid` | 107 |
| `value_grid_strength` | 111 |
| `value_grid_active` | 115 (the current set) |

Saved models keep their own feature list, so all three still load and play. Rerunning
`value_grid.py` today reproduces only the 115-feature version.

`scripts/team_matchups.py <results dir>` draws a team-vs-team heatmap for any run.
`scripts/self_play_value.py` runs self-play rounds (approximate policy iteration). It is
built and smoke-tested, but no full rounds have been run.

### Data and teams (already in the repo)

The sampled teams (`teams/singles_6v6/sampled_v2/`) and their usage priors
(`priors.json`) are committed. Rebuilding them needs these external pulls and the
Showdown clone:

```bash
python scripts/fetch_smogon.py configs/data/smogon_2026-09.yaml   # Smogon usage stats
python scripts/fetch_usage.py                                     # in-game ladder usage
python scripts/export_pokedex.py                                  # species data, from the clone
python scripts/build_teams.py --sample 25 --seed 0 --out-dir teams/singles_6v6/sampled_v2
```

Each pull requests only what its plan in `configs/data/` lists, with a generic
User-Agent. Responses are cached under `data/raw/` and spaced out, so reruns cost
nothing.

## Tests

```bash
pytest              # offline, about 15 s; no Showdown server needed
pytest -m slow      # also validates every team file against the Showdown clone (~45 s)
```

Tests that need the built Showdown clone skip without it.

`tests/test_configs.py` loads every experiment config and bracket spec and builds each
of its bots. Bots whose saved models are not in `results/` are skipped.

## Layout

```
configs/experiments/   one YAML per tournament (bots, teams, games, seed)
configs/brackets/      tournament specs for scripts/bracket.py
configs/data/          request plans for the external data pulls
teams/                 Showdown-format teams: singles_3v3/ fixed, singles_6v6/sampled_v2/ pool
scripts/               command-line entry points (above)
src/champions/
  bots/                BaseBot (seeded, ε-random, turn/error hooks), random, max_damage,
                       speed_switch; BOT_TYPES maps a config's `type` to a class
  agents/              win_model (datasets, fitting, WinModel), td_lambda, value_net,
                       search_core (LP solvers, one-turn simulation, SearchAgent),
                       search (known sets), belief_search (hidden sets, depth 1-2)
  calc/                Champions stats, exact damage distributions, turn order
  sim/                 state snapshots and features, opponent-set beliefs, Showdown paths
  data/                usage pulls (Smogon, championsbattledata.com), team building, priors
  eval/                tournament harness: config, schedule, runner, records, stats
tests/                 offline pytest suite
analysis/charts/       report figures and quoted numbers (scripts/report_figures.py)
docs/approximations.md every known approximation and why it was made
```

## Data credits

- Usage statistics: [Smogon University](https://www.smogon.com/stats/).
- In-game ladder usage: [Pokémon Champions Battle Data](https://championsbattledata.com).
- Battle simulation: [Pokémon Showdown](https://github.com/smogon/pokemon-showdown)
  (`champions` mod) and [poke-env](https://github.com/hsahovic/poke-env).

Both data sources are fan-run. Keep request rates low.
