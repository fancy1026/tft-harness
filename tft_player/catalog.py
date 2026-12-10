"""Set data: champions (cost, traits, range), traits (thresholds), augments."""
from __future__ import annotations

import json
from dataclasses import dataclass

from tft_player.gamedata import catalogue_path, load


@dataclass(frozen=True)
class Unit:
    name: str
    cost: int
    traits: tuple[str, ...]
    range: float
    hp: float
    armor: float
    shop_tier: int | None = None
    pool_count: int | None = None

    @property
    def melee(self):
        return self.range <= 1.5


class Catalog:
    def __init__(self, path=None):
        path = catalogue_path(load().set) if path is None else path
        d = json.loads(path.read_text(encoding='utf-8'))
        self.set = d['set']
        self.units: dict[str, Unit] = {}
        self._raw = d['champions']
        for name, c in d['champions'].items():
            st = c.get('stats') or {}
            self.units[name] = Unit(name, int(c['base_cost']), tuple(c.get('traits') or ()),
                                    float(st.get('range') or 1), float(st.get('hp') or 0),
                                    float(st.get('armor') or 0), c.get('shop_tier'), c.get('pool_count'))
        self.traits = {k: tuple(v.get('thresholds') or ()) for k, v in d['traits'].items()}
        self.non_unique_traits = {name: self.traits[name] for name, t in d['traits'].items()
                                  if t.get('type') != 'unique'}
        self.augments = dict(d['augments'])

    def unit(self, name):
        return self.units.get(name)

    def champion_raw(self, name):
        return self._raw.get(name)


CATALOG = Catalog()
