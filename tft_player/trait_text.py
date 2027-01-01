"""Trait effects and breakpoints from the MetaTFT game lookup."""
from __future__ import annotations

import re
from functools import lru_cache

from tft_player.gamedata import load


@lru_cache(maxsize=1)
def _traits():
    return {trait['name']: trait for trait in load().traits}


def choice_names():
    """Known trait titles for choice screens."""
    return sorted(_traits())


def trait_name(api_name):
    """A trait's game-data id, in any case or punctuation ('da_18_zyrauniquetrait') -> its name
    ('Thornmaiden'), or None."""
    key = lambda x: re.sub(r'[^a-z0-9]', '', x.lower())
    return {key(t.get('apiName') or ''): n for n, t in _traits().items()}.get(key(api_name))



def _effects(name):
    return sorted(_traits().get(name, {}).get('effects') or (), key=lambda row: row[0])


def trait_effects(name):
    """The trait tooltip with all its breakpoint effects, or None for an unknown trait."""
    trait = _traits().get(name)
    if trait is None:
        return None
    rows = [text for _, text in _effects(name) if text]
    out = trait['desc']
    if rows:
        out += (' | ' if out else '') + 'levels: ' + ' | '.join(rows)
    if trait.get('note'):
        out += ' | ' + trait['note']
    from tft_player.patch_data import with_note
    return with_note('traits', name, out)


def level_effect(name, count):
    """The active breakpoint description, or None if inactive or unavailable."""
    levels = [(n, text) for n, text in _effects(name) if n <= count]
    if not levels:
        return None
    return '; '.join(re.sub(r'^\(\d+(?: stars)?\)\s*', '', text) for n, text in levels if n == levels[-1][0] and text) or None


def trait_line(name, count):
    """'<name> <count>: <what it does> | levels: (2) ..., (3) ... | now: 2, next: 3' (None if unknown)."""
    if name not in _traits():
        return None
    out = f'{name} {count}: {trait_effects(name)}'
    steps = sorted({n for n, _ in _effects(name)})
    if not steps:
        return out
    now = max((s for s in steps if s <= count), default=None)
    nxt = min((s for s in steps if s > count), default=None)
    out += f" | now: {now if now else 'inactive'}" + (f', next: {nxt}' if nxt else ', top level')
    return out



@lru_cache(maxsize=None)
def counts_stars(name):
    """The trait's breakpoints are star levels, not champions: the data prints a star after the number ("(3*) POP/STARS",
    K/DA). Each champion counts once, with its star level."""
    rows = [e.get('desc') or '' for t in load().raw['traits'] if t['name'] == name for e in t.get('effects') or []]
    return any(re.match(r'\(\d+\s*<img id="icon\.star"', r, re.I) for r in rows)


# -- champion rules the trait texts state (team slots, bonus trait counts, evolutions) -------------------------

def _plain(text):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', text or '')).strip()


def _trait_champions(trait):
    from tft_player.catalog import CATALOG
    return [n for n, u in CATALOG.units.items() if trait in u.traits]


@lru_cache(maxsize=1)
def champion_rules():
    """{champion: {'slots': n, 'bonus': {trait: n}, 'evolves': (trait, ...)}} from the game data's trait texts:
    "Elder Dragon takes up 2 team slots and grants +2 to the Riftbeast trait" (Apex Predator), "Takedowns evolve
    Kha'Zix, permanently granting him your choice of Executioner, Rapidfire, Ravager, or Spellweaver" (Rival).
    Mechanisms read off the text, not a list of names: a new set's wording that matches works the same way."""
    out = {}
    for name, t in _traits().items():
        desc = _plain(t.get('desc'))
        holders = _trait_champions(name)
        for champ, n in re.findall(r"([A-Z][\w' ]*?) takes up (\d+) team slots", desc):
            out.setdefault(champ.strip(), {})['slots'] = int(n)
        for n, trait in re.findall(r'grants \+(\d+) to the ([A-Z][\w ]*?) trait', desc):
            m = re.search(r"([A-Z][\w' ]*?) takes up", desc)
            for champ in ([m.group(1).strip()] if m else holders):
                out.setdefault(champ, {}).setdefault('bonus', {})[trait] = int(n)
        for champ, opts in re.findall(r"evolve ([A-Z][\w']*(?: [A-Z][\w']*)?), permanently granting \w+ your "
                                      r"choice of ([^.]+)\.", desc):
            names = [o.strip() for o in re.split(r',\s*(?:or\s+)?|\s+or\s+', opts) if o.strip()]
            out.setdefault(champ, {})['evolves'] = tuple(o for o in names if o in _traits())
    return out


def pair_hosts():
    """Champions an ally is paired with by dragging it onto them ("Drag an ally onto your strongest Taric to pair
    them", Emerald Aspect). The pair is a line between the two and holds through moves and rounds (the user,
    2026-10-13)."""
    return {m for t in _traits().values()
            for m in re.findall(r"[Dd]rag an ally onto your strongest ([A-Z][\w']*) to pair", _plain(t.get('desc')))}


def unit_slots(name):
    """Team slots a fielded champion uses (Elder Dragon: 2; everyone else 1)."""
    return (champion_rules().get(name) or {}).get('slots', 1)


def trait_bonus(name):
    """{trait: extra count} a champion adds beyond counting once for its own traits. "grants +2 to the Riftbeast
    trait" means Elder Dragon counts as 2 Riftbeast in all (the user, 2026-10-13, from games; MetaTFT's board of 6
    Riftbeast champions with him shows Riftbeast 7): +1 over its own count."""
    from tft_player.catalog import CATALOG
    own = set(CATALOG.unit(name).traits) if CATALOG.unit(name) else set()
    return {t: n - 1 if t in own else n for t, n in ((champion_rules().get(name) or {}).get('bonus') or {}).items()
            if (n - 1 if t in own else n) > 0}


@lru_cache(maxsize=None)
def trait_chain(trait):
    """The names a trait goes through in a game, in order, when its text says a champion becomes the next one: Seraphine's
    Indie -> Rising Star -> Superstar (all three rows carry the same text). () for any other trait."""
    from tft_player.catalog import CATALOG
    text = next((t['desc'] for t in load().traits if t['name'] == trait), '') or ''
    later = [n for n in re.findall(r'\bbecomes an? ([A-Z]\w*(?: [A-Z]\w*)*)', text) if n in CATALOG.traits]
    if not later:
        return ()
    first = [t['name'] for t in load().traits if t['desc'] == text and t['name'] not in later and t['name'] in CATALOG.traits]
    return tuple(first[:1] + later)


def evolutions():
    """{champion: (trait options)} - champions that gain one trait of their choice for good (Kha'Zix)."""
    return {c: r['evolves'] for c, r in champion_rules().items() if r.get('evolves')}
