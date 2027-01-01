"""What this game's prices, XP needs and limits are, taken from the screen (the Buy XP button, the XP bar, the shop cards)
and from the held augments' own texts, read by meaning. Before anything else was read, the normal rules hold.

One game per process: Player.__init__ calls reset()."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

XP_BASE = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 68}     # XP from level L to L+1 (7->8: 60 in patch 19.1)
XP_TO_NEXT = dict(XP_BASE)      # the same, corrected in place by what the XP bar shows this game (note_xp_need)


class _Now:
    xp_cost = 4                 # gold one XP buy costs: the price on the Buy XP button
    xp_per_buy = 4              # XP one buy gives (Player.note_xp_per_buy)
    needs = {}                  # {level: {need: the XP points it was read with}}


NOW = _Now()


def reset():
    NOW.xp_cost, NOW.xp_per_buy, NOW.needs = 4, 4, {}
    XP_TO_NEXT.clear()
    XP_TO_NEXT.update(XP_BASE)


# -- XP ---------------------------------------------------------------------------------------------------------------
def note_xp_need(level, xp):
    """The XP bar's "points/need" at a level. The need counts once it was read with two different points (a misread
    digit does not repeat when the points change). Another level off the table by the same amount: the later levels are
    taken to be off by it too, until their own bar is read (an encounter that makes each level cheaper: 4, 8, 18, 34, 58,
    66). -> True when the table changed."""
    if not (isinstance(level, int) and level in XP_BASE and isinstance(xp, (tuple, list)) and len(xp) == 2
            and all(isinstance(v, int) for v in xp) and 0 <= xp[0] < xp[1]):
        return False
    points, need = xp
    seen = NOW.needs.setdefault(level, {}).setdefault(need, set())
    seen.add(points)
    if XP_TO_NEXT.get(level) == need or len(seen) < 2:
        return False
    XP_TO_NEXT[level] = need
    off = need - XP_BASE[level]
    if any(n - XP_BASE[lv] == off for lv, seen in NOW.needs.items() if lv < level for n in seen):
        _shift(level + 1, off)
    return True


def _shift(first, off):
    for lv in range(first, max(XP_BASE) + 1):
        if not any(len(p) >= 2 for p in NOW.needs.get(lv, {}).values()):
            XP_TO_NEXT[lv] = XP_BASE[lv] + off


def note_rule(text):
    """A game rule's text (the encounter banner) that prices levels: "each level to cost 2 XP less". -> True if it does."""
    m = re.search(r'\beach level\b[^.]*?\bcosts? (\d+) XP (less|more)\b', text or '', re.I)
    if not m:
        return False
    _shift(3, int(m[1]) * (-1 if m[2].lower() == 'less' else 1))
    return True


def xp_after(level, xp, points):
    """(level, (points, need)) after `points` more XP from this level and XP bar."""
    have, need = xp[0] + points, xp[1]
    while need and have >= need:
        have, level = have - need, level + 1
        need = XP_TO_NEXT.get(level)
    return level, (have, need)


def xp_line(level=None):
    """The state's facts on XP where this game differs from the normal rules, or ''."""
    out = []
    if NOW.xp_cost != 4:
        out.append(f'The Buy XP button costs {NOW.xp_cost} gold now.')
    if NOW.xp_per_buy != 4:
        out.append(f'One XP buy gives {NOW.xp_per_buy} XP (measured on our own buys).')
    later = [f'{lv} -> {lv + 1}: {n}' for lv, n in sorted(XP_TO_NEXT.items()) if n != XP_BASE[lv] and lv > (level or 2)]
    if later:
        out.append(f'XP the later levels need this game: {", ".join(later)}.')
    return ' '.join(out)


# -- shop cards that are not one 1-star copy at the champion's own price ----------------------------------------------
@dataclass(frozen=True)
class Offer:
    """A champion's shop card with another price printed on it: three copies' gold is a 2-star, nine copies' a 3-star."""
    name: str
    price: int
    star: int = 1


def offers(names, prices, costs):
    """{slot: Offer} for the cards of one shop whose printed price is not the champion's cost."""
    out = {}
    for i, (name, price, cost) in enumerate(zip(names, prices, costs)):
        if name and price and cost and price != cost:
            out[i] = Offer(name, price, {3: 2, 9: 3}.get(price / cost, 1))
    # one odd price alone is a misread digit unless it is the price of a 2-star or 3-star copy
    return out if len(out) >= 2 else {i: o for i, o in out.items() if o.star > 1}


# -- limits an augment changes, by the meaning of its text ------------------------------------------------------------
def held():
    """The augments taken this game, in order."""
    from tft_player.comp_rules import HELD_AUGMENTS
    return HELD_AUGMENTS


def _texts(augments=None):
    """[(name, card text)] of the augments held."""
    return _card_texts(tuple(str(a) for a in (held() if augments is None else augments) or ()))


@lru_cache(maxsize=64)
def _card_texts(augments):
    from tft_player.coach import augment_text
    out = []
    for a in augments:
        try:
            out.append((str(a), augment_text(str(a), full=True) or ''))
        except Exception:
            out.append((str(a), ''))
    return out


def interest_cap(augments=None):
    """The most interest a round: 5, or what the held augments' texts say (0: no interest at all)."""
    cap, none = 5, False
    for _, text in _texts(augments):
        none = none or bool(re.search(r'\bno longer (?:gain|earn|receive)s? interest\b', text, re.I))
        m = re.search(r'\bmax(?:imum)? interest (?:is |becomes )?(?:now |increased |raised |reduced )?(to|by)? ?(\d+)', text, re.I)
        if m:
            cap = cap + int(m[2]) if (m[1] or '').lower() == 'by' else int(m[2])
    return 0 if none else cap


def interest(gold, cap=None):
    return min(interest_cap() if cap is None else cap, max(0, gold) // 10)


def cap_gold(augments=None):
    """The gold from which more gold earns no more interest."""
    return 10 * interest_cap(augments)


def interest_texts(augments=None):
    """The held augments whose text speaks of interest or of gold held above an amount: quoted beside the arithmetic."""
    return [f'{n}: "{t}"' for n, t in _texts(augments)
            if re.search(r'\binterest\b|\bper \d+ gold\b|\bevery \d+ gold (?:above|over)\b', t, re.I)]


def team_size_changed(augments=None):
    """A held augment's text speaks of the team size: a size on screen below the level is then no misread."""
    return any(re.search(r'\bteam size\b', t, re.I) for _, t in _texts(augments))
