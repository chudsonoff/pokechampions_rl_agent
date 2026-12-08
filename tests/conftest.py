"""Shared fixtures. Everything here runs offline: no Showdown server is needed."""

import pytest

from champions.sim.beliefs import SetPriors
from champions.sim.features import load_team
from helpers import BALANCE, write_priors


@pytest.fixture(scope="session")
def balance_team():
    """``teams/singles_3v3/balance_a.txt`` as a ``KnownTeam``."""
    return load_team(BALANCE)


@pytest.fixture(scope="session")
def priors(tmp_path_factory):
    """Usage priors for Salamence (Mega and base entries) and Garchomp."""
    entries = [
        {"entry": "Salamence-Mega", "species": "Salamence", "weight": 300.0,
         "item": "Salamencite", "ability": "Intimidate", "nature": "Adamant",
         "sp": {"hp": 2, "atk": 32, "spe": 32},
         "moves": [["doubleedge", 80], ["earthquake", 70], ["dragondance", 70],
                   ["roost", 60], ["fireblast", 20]]},
        {"entry": "Salamence", "species": "Salamence", "weight": 100.0,
         "item": "Choice Scarf", "ability": "Moxie", "nature": "Jolly",
         "sp": {"atk": 32, "spe": 32},
         "moves": [["outrage", 90], ["earthquake", 80], ["fireblast", 50],
                   ["dragonclaw", 40], ["uturn", 30]]},
        {"entry": "Garchomp", "species": "Garchomp", "weight": 200.0, "item": "Life Orb",
         "ability": "Rough Skin", "nature": "Jolly", "sp": {"atk": 32, "spe": 32},
         "moves": [["earthquake", 99], ["dragonclaw", 60], ["rockslide", 50],
                   ["swordsdance", 40], ["firefang", 20]]},
    ]
    return SetPriors.load(write_priors(tmp_path_factory.mktemp("priors") / "priors.json",
                                       entries))
