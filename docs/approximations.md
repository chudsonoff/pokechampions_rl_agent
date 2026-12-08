# Approximations

The known approximations in the data, the simulator and the agents, each with the reason
it was made.

## Data and teams

| Approximation | Why |
|---|---|
| Usage-built sets take the most-used ability, item and spread, and the top four moves (`data/teams.py`). A set can mix pieces of different builds. | Smogon publishes only per-move, per-item and per-spread usage, with no joint statistics. |
| A sampled team's next member is drawn from the previous member's teammate percentages (a Markov chain). | The data has only pairwise teammate rates. |
| Moves are drawn 4 without replacement from the top 10, in proportion to usage. All-status draws are redrawn (since `sampled_v2`). Ability, item and spread are the modal ones. | Only the top 10 per-move inclusion rates are published. All-status sets (e.g. three Hippowdon in v1) cannot attack. |
| The belief's P(moveset \| Pokémon) uses the sampler's own draw model. | No joint moveset data exists. The model is exact for the sampled pool, but not for real ladder teams. |
| Opponent items, spreads and abilities are each entry's most-used values. They are not inferred. | This keeps the belief over movesets only, which is what battles reveal. |
| Every bot brings a uniformly random 3 of its 6. | Unseen opponent members are then equally likely to have been brought, so no team-selection model is needed. |

## Simulator (Showdown + poke-env)

| Approximation | Why |
|---|---|
| 3v3 fixed-team games use `gen9championscustomgame`. Teams are validated offline against `gen9championsbssregmc` with `Min Team Size = 3`. | The in-game format rejects 3-Pokémon teams, and Custom Game does no validation. |
| `BaseBot.teampreview` sets `battle._max_team_size` from `maxChosenTeamSize`. | poke-env 0.16 reads a field Showdown does not send, so it would bring the whole team. |
| Aegislash is presumably always scored with Shield stats. | poke-env never reported `aegislashblade` in 1140 games (it does report `mimikyubusted`). |
| Client-side move and Pokémon data (power, accuracy, priority, types, base stats) are poke-env's Scarlet/Violet values. | poke-env has no Champions data. The server's battle results are Champions-accurate. |
| `calc/stats.py` does not cover Level Clause Mod formats. | No experiment uses them. They follow the mainline level-based formula. |

## Agents and bots

| Approximation | Why |
|---|---|
| The damage calculator (`calc/damage.py`) ignores abilities and items except Levitate, and ignores weather, terrain, screens and spread moves. Crits keep negative attack and positive defense stages. Multi-hit moves use expected hits. | It is kept minimal and fast for the search, and covers what decides most exchanges. |
| `SearchBot` and the roster `faster` feature use the team file as the opponent's set. | They are exact in the single-team mirror they were built for. The belief agent handles hidden sets. |
| The search treats status and setup moves as doing nothing, and ignores Volt Switch's switch-out and the opponent's Choice lock. | The value model's features cannot see boosts or burns, so it could not value them anyway. |
| Actions with identical payoffs share their probability. Protect is not offered right after a successful Protect. | Status moves tie (an LP would always pick the first). A repeat Protect succeeds only 1/3 of the time, which the search does not model. |
| Belief search reduces each damage distribution to the exact KO chance plus 4 survivor-HP buckets, and computes successor features from their affine dependence on the actives' HP. | Speed: each decision scores hundreds of outcomes. The affine dependence is tested. |
| Belief search never models the opponent switching to an unrevealed Pokémon. A switching-in opponent uses its most likely set. Beliefs ignore observed damage and turn order. | This keeps the game small. Moves are the reliable evidence. |
| Depth 2 searches only the top 3 own actions × 3 replies. Each first-turn outcome collapses to its mean survivor HP per faint pattern, and the opponent replaces a fainted active with its worst-for-us *seen* Pokémon. | Even pruned, depth 2 is about 6× slower than depth 1 (~400 vs ~55 ms per decision). |
| Turn order (`calc/speed.py`) is computed from the decision-time state, so Showdown's within-turn Speed updates (after switches and Mega Evolution, e.g. Drizzle on switch-in) are missed. Stall with Quick Claw lets Quick Claw win (unchecked). | Showdown recomputes Speed within the turn, which would need a turn simulator. The rules are otherwise tested against the sim. |
| The heuristic bots score moves from base stats, power, accuracy, STAB and type only, with no abilities, items, weather or boosts (`heuristic_damage`). | The opponent's spread is hidden, and the bots are cheap behaviour policies, not exact players. |
| `speed_switch` estimates Speed from base Speed with stages, paralysis, Tailwind and Trick Room (no SP, nature, Scarf or abilities; ties count as slower). It assumes a power-80 STAB attack per type until all 4 opponent moves are seen. | The same hidden-spread reason. Stand-ins cover unrevealed coverage moves. |
