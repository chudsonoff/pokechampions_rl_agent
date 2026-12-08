"""Battle stats from base stats, Skill Points, and nature.

Mirrors ``statModify`` in the Showdown clone's ``data/mods/champions/scripts.ts`` for
formats without Level Clause Mod, which covers every format this repo plays
(``gen9championscustomgame``, ``gen9championsbssregmc``):

- HP = base + SP + 75
- other stats = base + SP + 20, then x1.1 or x0.9 (truncated) for the nature

The level does not enter the formula. Formats with Level Clause Mod
(``gen9championsrandombattle``) use the mainline level-based formula instead, which is
not implemented here. Megas use the Mega's base stats; Showdown keeps the HP calculated
for the base form, which is the same number because Mega Evolution never changes base HP.
"""

from __future__ import annotations

from collections.abc import Mapping

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
MAX_SP_PER_STAT = 32
MAX_SP_TOTAL = 66

#: nature -> (raised stat, lowered stat); neutral natures raise and lower nothing.
NATURES: dict[str, tuple[str | None, str | None]] = {
    "Hardy": (None, None), "Docile": (None, None), "Serious": (None, None),
    "Bashful": (None, None), "Quirky": (None, None),
    "Lonely": ("atk", "def"), "Brave": ("atk", "spe"),
    "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"), "Relaxed": ("def", "spe"),
    "Impish": ("def", "spa"), "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"), "Hasty": ("spe", "def"),
    "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"),
    "Quiet": ("spa", "spe"), "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"), "Gentle": ("spd", "def"),
    "Sassy": ("spd", "spe"), "Careful": ("spd", "spa"),
}  # fmt: skip

_NATURES_BY_ID = {name.lower(): effect for name, effect in NATURES.items()}


def nature_effect(nature: str) -> tuple[str | None, str | None]:
    """(raised stat, lowered stat) for a nature name, case-insensitive."""
    try:
        return _NATURES_BY_ID[nature.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown nature {nature!r}") from None


def calc_stat(stat: str, base: int, sp: int, nature: str = "Hardy") -> int:
    """One battle stat. ``stat`` is one of ``STATS``; ``sp`` is 0-32 Skill Points."""
    if stat not in STATS:
        raise ValueError(f"unknown stat {stat!r}; expected one of {STATS}")
    if not 0 <= sp <= MAX_SP_PER_STAT:
        raise ValueError(f"{stat} has {sp} Skill Points; allowed 0-{MAX_SP_PER_STAT}")
    if stat == "hp":
        return base + sp + 75
    value = base + sp + 20
    raised, lowered = nature_effect(nature)
    if stat == raised:
        value = value * 110 // 100
    elif stat == lowered:
        value = value * 90 // 100
    return value


def calc_stats(
    base_stats: Mapping[str, int], skill_points: Mapping[str, int], nature: str = "Hardy"
) -> dict[str, int]:
    """All six battle stats. Stats missing from ``skill_points`` get 0 SP."""
    unknown = set(skill_points) - set(STATS)
    if unknown:
        raise ValueError(f"unknown stats in skill_points: {sorted(unknown)}")
    total = sum(skill_points.values())
    if total > MAX_SP_TOTAL:
        raise ValueError(f"{total} Skill Points in total; allowed {MAX_SP_TOTAL}")
    return {
        stat: calc_stat(stat, base_stats[stat], skill_points.get(stat, 0), nature)
        for stat in STATS
    }
