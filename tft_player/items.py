"""Item bench recognition and item decisions.

Recognition: the item bench is a column of 10 slots on the left; icons are
the official item art, so each slot is matched against the 50 item icons
(normalised correlation on the centre, clear of the count badge).

Decisions: slam completed items early onto the right holder - the carry gets
damage items of its type, the front-line tank gets defensive items, a
Tactician's crown/cape/shield goes on anyone. Items combine by dropping the
second component onto a unit already holding the first.
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from tft_player.catalog import CATALOG
from tft_player.emblems import BY_PAIR as EMBLEM_PAIRS
from tft_player.gamedata import item_category, item_name, load

DATA = Path(__file__).resolve().parent.parent / 'data'
SLOT_X = 32
SLOT_Y0, SLOT_STEP = 285, 53
SLOT_HALF = 19                     # slot icon ~38px at 1080p
COLUMN_STEP = 55                   # an 11th item opens a second column of 10, this far right (the user, 2026-10-08)
N_SLOTS = 20


def slot_point(i):
    """1080p reference point; 'L' = anchored to the left edge (the item bench
    hugs the left side at any aspect ratio). Slots 10-19 are the second column."""
    return SLOT_X + COLUMN_STEP * (i // 10), SLOT_Y0 + SLOT_STEP * (i % 10), 'L'


def bench_columns(frame):
    """1, or 2 when the item bench has a second column. The trait panel then moves right: its teal left
    border stands at x 132 instead of 82 (1080p; a relative colour test, so it holds under a choice screen's
    dimming). With no trait panel to see, the second column's empty slots (pure black squares) tell. A second
    column always ends in empty slots (20 items are not handled): its last slot must be black - without that,
    loading screens, carousels and covered frames read 7-10 phantom items there. Without this function, items
    11+ were never read (runs 152203 4-1..5-3: up to 4 items unseen, 221257 4-2..5-1)."""
    s = frame.shape[0] / 1080
    y0, y1 = round(300 * s), round(760 * s)
    half = round(12 * s)

    def black(k):
        x, y, _ = slot_point(k)
        c = frame[round(y * s) - half:round(y * s) + half, round(x * s) - half:round(x * s) + half]
        return c.size > 0 and c.max() <= 30

    def teal(x):
        c = frame[y0:y1, round((x - 2) * s):round((x + 3) * s)].astype(np.int16)
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        return float(((g > r * 1.3 + 5) & (b > r * 1.3 + 5)).mean())
    if not black(19):
        return 1
    t1, t2 = teal(82), teal(132)
    if t1 or t2:
        return 2 if t2 > t1 else 1
    return 2 if sum(black(k) for k in range(11, 20)) >= 3 else 1


def _load_items():
    cat = json.loads((DATA / 'item-assets' / 'catalogue.json').read_text(encoding='utf-8'))['items']
    recipes, icons, components = {}, {}, []
    for it in cat:
        name = item_name(it['name'])
        comps = [item_name(c) for c in it.get('components') or []]
        img = cv2.imread(str(DATA / 'item-assets' / Path(it['path']).name))
        if img is None:
            continue
        icons[name] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if comps and it.get('category') != 'emblem':
            recipes[name] = tuple(sorted(comps))
        elif it.get('category', 'component') == 'component':
            components.append(name)
    return recipes, icons, components


RECIPES, ICONS, COMPONENTS = _load_items()
# The separate Radiant bank records which ordinary item each Radiant shares its art with (radiant_form).
RADIANT_ASSETS = Path(__file__).resolve().parent / 'assets' / 'radiant-items'
RADIANT_CATALOGUE = json.loads((RADIANT_ASSETS / 'catalogue.json').read_text(encoding='utf-8'))['items']
RADIANT_ICONS = {}
for _item in RADIANT_CATALOGUE:
    _img = cv2.imread(str(RADIANT_ASSETS / _item['file']))
    if _img is None:
        raise ValueError(f"Missing Radiant item icon: {_item['file']}")
    RADIANT_ICONS[_item['name']] = cv2.cvtColor(_img, cv2.COLOR_BGR2RGB)
# ordinary <-> Radiant name, by their shared picture (Crownguard's is "Prismatic Crownguard")
_RADIANT_OF = {n: it['name'] for it in RADIANT_CATALOGUE for n in map(item_name, it['shared_with']) if n in ICONS}
_PLAIN_OF = {v: k for k, v in _RADIANT_OF.items()}
BY_PAIR = {v: k for k, v in RECIPES.items()}
# what two components on one unit become in the game: BY_PAIR and the emblems. BY_PAIR stays the list the pairing
# rules choose from; every check of what a give does reads MAKES.
MAKES = {**BY_PAIR, **EMBLEM_PAIRS}


def ordinary(name):
    """A Radiant item's ordinary form; any other name as it is."""
    return _PLAIN_OF.get(name, name)


def keep_form(read, held):
    """Names read off a unit's panel, in the form the records hold: an item does not change form on a unit."""
    spare, out = list(held or []), []
    for n in read:
        k = next((x for x in spare if x == n), None) or next((x for x in spare if radiant_twin(x, n)), None)
        if k is not None:
            spare.remove(k)
        out.append(k or n)
    return out


def radiant_twin(a, b):
    """'Radiant X' and 'X' (uses counts aside): the icon read does not tell them apart, the tooltip and the model
    can name either (game 59 5-2, log 1884-1889: the bench state said "Giant Slayer", the give for it found the tooltip
    "Radiant Giant Slayer" and failed; 5-3, log 2013: the Radiant one landed and Elder Dragon's row read "Giant Slayer",
    reported missing)."""
    plain = lambda n: re.sub(r'^Radiant\s+', '', ordinary(re.sub(r'\s*\(.*$', '', n or '')))
    return bool(a) and bool(b) and a != b and plain(a).lower() == plain(b).lower() and plain(a) != ''


def held_after_give(items, item, done=None):
    """What a unit holds after we drop `item` on it, from what it held (`items`; unread icons left out): the item
    added, or - when it completed `done` with a component it held - that component replaced by `done`. At most 3."""
    held = [i for i in items or [] if i and i != 'unknown']
    if done:
        used = next((c for c in held if c in COMPONENTS and MAKES.get(tuple(sorted((c, item)))) == done), None)
        if used:
            held.remove(used)
    return (held + [done or item])[:3]


def fitting(held, incoming):
    """The items of `incoming` a unit holding `held` can still take, in order: a component completes a lone component
    it holds (no new slot), anything else needs one of the 3 slots; Thief's Gloves fills all 3. Unread icons take a
    slot too."""
    held = [i for i in held or [] if i]
    if any(fills_row(i) for i in held):
        return []
    out = []
    for item in incoming or []:
        part = next((c for c in held if item in COMPONENTS and c in COMPONENTS
                     and MAKES.get(tuple(sorted((c, item))))), None)
        if part is not None:
            held[held.index(part)] = MAKES[tuple(sorted((part, item)))]
        elif len(held) < 3:
            held.append(item)
        else:
            continue
        out.append(item)
    return out

# value of a completed item on a holder type (0 = don't build it for them)
VALUE = {
    'AD': {"Infinity Edge": 10, "Giant Slayer": 9, "Last Whisper": 9, "Deathblade": 8, "Bloodthirster": 8,
           "Guinsoo's Rageblade": 8, "Kraken's Fury": 8, "Red Buff": 7, "Hand Of Justice": 7,
           "Titan's Resolve": 6, "Sterak's Gage": 6, "Edge of Night": 6, "Spear of Shojin": 6,
           "Quicksilver": 5, "Void Staff": 3},
    'AP': {"Jeweled Gauntlet": 10, "Archangel's Staff": 9, "Rabadon's Deathcap": 9, "Blue Buff": 9,
           "Spear of Shojin": 8, "Nashor's Tooth": 8, "Guinsoo's Rageblade": 7, "Morellonomicon": 7,
           "Hextech Gunblade": 7, "Void Staff": 7, "Hand Of Justice": 7, "Ionic Spark": 5,
           "Quicksilver": 5, "Adaptive Helm": 5},
    'tank': {"Gargoyle Stoneplate": 10, "Warmog's Armor": 9, "Bramble Vest": 9, "Dragon's Claw": 9,
             "Sunfire Cape": 8, "Spirit Visage": 8, "Steadfast Heart": 8, "Crownguard": 7,
             "Protector's Vow": 7, "Evenshroud": 7, "Titan's Resolve": 7, "Ionic Spark": 7,
             "Adaptive Helm": 6, "Edge of Night": 4},
}
ANYONE = {"Tactician's Crown": 12, "Tactician's Cape": 12, "Tactician's Shield": 12, "Thief's Gloves": 6}


def is_remover(name):
    return bool(name) and 'Remover' in name


def is_reforger(name):
    return bool(name) and name.startswith('Reforger')


def is_consumable(name):
    """Used up when dragged onto a champion (it is never equipped): Duplicators, Removers,
    Reforgers, Knick-Knacks ... - from the game's own text ("[Consumable - This item disappears
    when used.]"). Stat Boosters (Health Booster, Attack Speed Booster ...) have no text in the game
    data, but they are used up too: 9 of 9 hand-outs in runs 152203..213127 left the item bench and
    no unit's item row ever showed one (each was logged as 'it may be on another unit')."""
    base = re.sub(r'\s*\(.*$', '', name or '')
    # every item the game describes as "Use on a champion ..." is used up by the drop - some have no Consumable tag
    # (benchmark game 20261018-110145: a Lucky Item Chest given to Diana was logged 'missing'; -131328: a Masterwork
    # Upgrade - "Use on a champion to choose a Radiant version ..." - would have been too).
    if not base or is_reusable(base):
        return False
    desc = item_desc(base)
    return bool(re.search(r'Duplicator|Remover|Reforger|\bBooster$|\bChest$', base)
                or 'Consumable' in desc or re.match(r'Use on a champion\b', desc))


def is_duplicator(name):
    """It puts a 1-star copy of its target on the bench (the item's own text; a Duplicator by name too)."""
    return bool(name) and ('Duplicator' in name
                           or bool(re.search(r'\bcreate an? 1-star copy\b', item_desc(name), re.I)))


def takes_all_items(name):
    """A consumable that takes every item off its target (its text): the unit's item record ends with the drop."""
    return is_consumable(name) and bool(re.search(r'\b(?:remove|unequip) all\b[^.]*\bitems\b', item_desc(name), re.I))


def uses_left(name):
    m = re.search(r'\((\d+) uses left\)', name or '')
    return int(m.group(1)) if m else None


def same_slot_item(a, b):
    """Two reads of one item-bench slot name the same item: a consumable's uses count may differ between them (the
    tooltip's count, the tracker's older one, the picture's none). Run 20261030-132522 5-5: slot 0 read "Item Remover",
    "Item Remover (7 uses left)" and "Item Remover (6 uses left)" in turn, never twice the same, so the next_round
    plan's two Removers waited ~8 s and ran at timer 11 and 9 - their six re-gives were left to the fight."""
    strip = lambda n: re.sub(r'\s*\(\d+ uses left\)$', '', n) if isinstance(n, str) else n
    return strip(a) == strip(b)


def consumable_note(name):
    """What the model is told next to a consumable on the item bench (None: not one)."""
    n = uses_left(name)
    uses = f'{n} uses left' if n else ('infinite uses' if name and 'Golden' in name else 'uses not read')
    if is_remover(name) or is_reforger(name):
        return '' if n else uses           # a count read off the tooltip is in the name already
    return None


def holder_kind(unit):
    info = unit.info
    if not info:
        return None
    if info.melee and (info.armor >= 45 or info.hp >= 800 or (info.cost == 1 and info.armor >= 40)):
        return 'tank'
    c = CATALOG.champion_raw(info.name)
    desc = ((c or {}).get('ability') or {}).get('description', '').lower()
    phys, magic = desc.count('physical damage'), desc.count('magic damage')
    if phys > magic:
        return 'AD'
    if magic > phys:
        return 'AP'
    return 'AD' if not info.melee else 'tank'


# ---- recognition ------------------------------------------------------------------

_icon_cache: dict = {}


def _icon_bank(size):
    if size not in _icon_cache:
        names, vecs = [], []
        for n, img in ICONS.items():
            v = _vec(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
            names.append(n)
            vecs.append(v)
        _icon_cache[size] = (names, np.stack(vecs))
    return _icon_cache[size]


@cache
def numbered_items():
    families = {}
    for item in load().items:
        name = item_name(item['name'])
        if m := re.fullmatch(r'(.+?)\s+#(\d+)', name):
            families.setdefault(m[1], {})[m[2]] = name
    return {title: variants for title, variants in families.items() if len(variants) > 1}


@cache
def _tooltip_only_items():
    # Shared art and numbered variants require the slot's title before binding an identity.
    names, bank = _icon_bank(24)
    art = {}
    for name, vector in zip(names, bank):
        art.setdefault(vector.tobytes(), set()).add(name)
    shared = {name for group in art.values() for name in group
              if any(other != name and not radiant_twin(name, other) for other in group)}
    return shared | {name for variants in numbered_items().values() for name in variants.values()}


def tooltip_only(name):
    return _base(name) in _tooltip_only_items()


def _vec(icon):
    """Centre 60% of the icon (clear of the count badge), zero-mean unit-norm."""
    s = icon.shape[0]
    k0, k1 = round(s * 0.25), round(s * 0.85)
    c = cv2.resize(icon[k0:k1, round(s * 0.2):round(s * 0.8)], (16, 16), interpolation=cv2.INTER_AREA)
    v = c.astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


# In-game icon crops with their names (data/item-icons-game, labels.json): the official art in
# item-assets differs from what the game draws this set (B.F. Sword scored 0.49-0.62 against it,
# Negatron Cloak 0.51, Infinity Edge 0.69; the Champion Duplicator matched "Guinsoo's" 0.55).
# Labels come from the game's own text: item-bench tooltip reads and the names of item drags in the
# run logs (votes per icon group), and for icons over units the group's art checked against those.
# Icons named at runtime (tooltip read, the model, a drag's outcome) are added in
# data/item-icons-learned, so a name is read once and then known from the picture.
# The bank is compared as fingerprints: the sample times a fixed random 256 x 768 matrix (similarities kept, the
# picture not). The release ships the fingerprints (data/item-fingerprints.npz, tools/make_release.py), no crops of
# the game; experiments/README.md section 3: the same names as the crops on 1110 of 1119 icons, none wrong.
GAME_ICONS = DATA / 'item-icons-game'
LEARNED_ICONS = DATA / 'item-icons-learned'
FINGERPRINTS = DATA / 'item-fingerprints.npz'
_P = np.random.default_rng(18).standard_normal((256, 768)).astype(np.float32) / 16.0
_game = None
_curated = None


def fingerprint(v):
    """A _vec sample (768 numbers) -> its 256-number fingerprint, unit length."""
    f = _P @ v
    return f / (np.linalg.norm(f) + 1e-6)


def _icon_fp(crop):
    return fingerprint(_vec(cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)))


def _folder_fps(folder, keep=None):
    try:
        labels = json.loads((folder / 'labels.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    out = []
    for f, name in labels.items():
        if keep and not keep(folder / f):
            continue
        img = cv2.imread(str(folder / f))
        if img is not None:
            out.append((name, _icon_fp(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
    return out


def _load_banks():
    """The in-game bank: shipped fingerprints (curated: hand-labelled in-game icons; the rest learned) plus the icons
    in the local folders."""
    global _game, _curated
    shipped, cur = [], []
    if FINGERPRINTS.exists():
        z = np.load(FINGERPRINTS)
        for n, v, c in zip(z['names'], z['vecs'], z['curated']):
            shipped.append((str(n), v.astype(np.float32)))
            if c:
                cur.append(shipped[-1])
    game = _folder_fps(GAME_ICONS)
    _curated = cur + game
    _game = shipped + game + _folder_fps(LEARNED_ICONS)


def _game_bank():
    """[(name, fingerprint)] of in-game icons (labelled + learned)."""
    if _game is None:
        _load_banks()
    return _game


def save_fingerprints(path=FINGERPRINTS, keep=None):
    """The local folders' icons (those keep(path) accepts) as fingerprints only: the release's
    data/item-fingerprints.npz."""
    rows = [(n, v, True) for n, v in _folder_fps(GAME_ICONS, keep)] + \
        [(n, v, False) for n, v in _folder_fps(LEARNED_ICONS, keep)]
    np.savez_compressed(path, names=np.array([n for n, _, _ in rows]), vecs=np.stack([v for _, v, _ in rows]),
                        curated=np.array([c for _, _, c in rows]))
    return len(rows)


def contradicted(crop, name, match=0.85, margin=0.08):
    """Another item's name when the references (official art, the hand-labelled in-game icons - never the learned
    ones) match this crop clearly better than `name` does, else None."""
    if _curated is None:
        _load_banks()
    best = {}
    names, bank = _icon_bank(30)
    for n, sim in zip(names, bank @ _vec(cv2.resize(crop, (30, 30), interpolation=cv2.INTER_AREA))):
        best[n] = max(best.get(n, -1.0), float(sim))
    v = _icon_fp(crop)
    for n, w in _curated:
        best[n] = max(best.get(n, -1.0), float(v @ w))
    if not best:
        return None
    top = max(best, key=best.get)
    if top != name and best[top] >= match and best[top] - best.get(name, -1.0) >= margin and \
            not (name.startswith('Radiant ') and top == name[len('Radiant '):]):
        return top
    return None


def learn_icon(crop, name):
    """Keep an icon whose name was established (tooltip text, a confirmed drag outcome, the
    model naming it from the screenshot): next time it is known from the picture."""
    import hashlib
    global _game
    if crop is None or not name or crop.size == 0 or tooltip_only(name):
        return
    v = _icon_fp(crop)
    if any(n == name and float(v @ w) > 0.97 for n, w in _game_bank()):
        return                                  # already known
    other = contradicted(crop, name)
    if other:
        # the official art or a hand-labelled in-game icon clearly shows another item: the name is wrong (a tooltip
        # read off another slot, a drag that landed elsewhere) - never learned (2026-10-12: 25 of 128 learned icons
        # were mislabelled; the carousel then read a Giant's Belt as Archangel's Staff and a Chain Vest as a Rod)
        print(f'learn_icon: not learning {name!r} - the picture is {other}')
        return
    LEARNED_ICONS.mkdir(parents=True, exist_ok=True)
    f = f"{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}__{hashlib.md5(crop.tobytes()).hexdigest()[:8]}.png"
    cv2.imwrite(str(LEARNED_ICONS / f), cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2BGR))
    path = LEARNED_ICONS / 'labels.json'
    try:
        labels = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        labels = {}
    labels[f] = name
    path.write_text(json.dumps(labels, indent=1), encoding='utf-8')
    _game_bank().append((name, v))


WEAK_NAMED = 0.92                        # a faint-framed icon over a unit counts named this clearly (fingerprints:
                                         # the same icons score 0.922-0.930 that scored 0.931-0.935 as pictures)
GAME_MATCH, GAME_MARGIN = 0.90, 0.08     # in-game icons: same art, so a close match is required (fingerprints:
                                         # 0.90 keeps every name the crops gave at 0.85 bar 9 of 1119, none wrong)
ART_MATCH, ART_MARGIN = 0.90, 0.15       # official art: different drawing, only near-identical counts
ART_DECISIVE, ART_LEAD = 0.80, 0.30      # ... or a clear lead over every other item


_gmat = None


def _game_matrix():
    """(names, name index per row, matrix) of the in-game bank, rebuilt when it grows."""
    global _gmat
    bank = _game_bank()
    if _gmat is None or _gmat[3] != len(bank):
        names = sorted({n for n, _ in bank})
        idx = np.array([names.index(n) for n, _ in bank], dtype=np.int64)
        mat = np.stack([v for _, v in bank]) if bank else np.zeros((0, 256), np.float32)
        _gmat = (names, idx, mat, len(bank))
    return _gmat


def identify_icon(crop):
    """An item icon crop (RGB, any size) -> (name or 'unknown', score). 'unknown' = an item is
    there but no reference is close enough: never a guess."""
    name, score, _ = identify_best([crop])
    return name, score


_framed_cache: dict = {}


def _framed(name, bench):
    """(ordinary, Radiant) samples of an item's official art as the game frames it, the frames drawn in code: a Radiant
    has a gold border and a gold leaf over its lower right corner, everywhere; an ordinary item a tan border on the
    item bench and none over a unit or on the carousel."""
    if (name, bench) not in _framed_cache:
        art, n, out = ICONS.get(name), 66, []
        art = RADIANT_ICONS[name] if art is None else art
        for border in ((190, 165, 112) if bench else None, (232, 192, 85)):
            if border is None:
                out.append(_whole(art))
                continue
            a = np.full((n, n, 3), border, np.uint8)
            a[4:-4, 4:-4] = (14, 4, 0)
            a[5:-5, 5:-5] = cv2.resize(art, (n - 10, n - 10), interpolation=cv2.INTER_AREA)
            if border[1] > 180:
                poly = lambda *pts: [np.array([(x * n, y * n) for x, y in pts]).round().astype(np.int32)]
                cv2.fillPoly(a, poly((.47, .92), (.62, .79), (.74, .75), (.81, .58), (.93, .50), (1, .60), (1, 1),
                                     (.55, 1)), (225, 195, 95))
                cv2.fillPoly(a, poly((.48, .92), (.70, .87), (.68, .93)), (90, 78, 25))
                cv2.fillPoly(a, poly((.88, .56), (.93, .58), (.92, .74), (.87, .70)), (90, 78, 25))
            out.append(_whole(a))
        _framed_cache[name, bench] = np.stack(out)
    return _framed_cache[name, bench]


def _whole(img):
    v = cv2.resize(img, (22, 22), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def has_radiant(name):
    """An item that exists in both forms."""
    return name in _RADIANT_OF or name in _PLAIN_OF


def radiant_form(frame, centre, halves, name, bench=False, reach=1):
    """`name` in the form its frame shows: the identity match uses the icon's middle, where a Radiant and the ordinary
    item are one picture. centre: of the icon in frame pixels, tried +-reach px; halves: half the side of the square an
    ordinary and a Radiant icon fill (over a unit the Radiant one is drawn a little smaller)."""
    if not has_radiant(name):
        return name
    plain, score = _PLAIN_OF.get(name, name), []
    for sample, half in zip(_framed(plain, bench), halves):
        n, V = round(2 * half), []
        x0, y0 = round(centre[0] - half), round(centre[1] - half)
        for y in range(y0 - reach, y0 + reach + 1):
            for x in range(x0 - reach, x0 + reach + 1):
                c = frame[max(0, y):y + n, max(0, x):x + n]
                if c.shape[:2] == (n, n):
                    V.append(_whole(c))
        score.append(float((np.stack(V) @ sample).max()) if V else 0.0)
    return _RADIANT_OF[plain] if score[1] > score[0] else plain


def _top_two(S, names):
    """Per row of S (crops x references named `names`): the best score and the best score of another item - a
    reference of the same item or its Radiant twin (the same picture) is no rival (run 20261212-204055: Morellonomicon
    read 0.93 against its art and 0.93 against Radiant Morellonomicon's, a lead of 0, so it stayed 'unknown' and
    every give of it counted missing)."""
    top = S.max(axis=1)
    k = S.argmax(axis=1)
    second, seen = np.full(len(S), -1.0), {}
    for i in range(len(S)):
        n0 = names[int(k[i])]
        if n0 not in seen:
            seen[n0] = [j for j, n in enumerate(names) if n != n0 and not radiant_twin(n, n0)]
        rivals = seen[n0]
        if rivals:
            second[i] = S[i, rivals].max()
    return top, second


def identify_best(crops):
    """The best-named of several crops of one icon (small shifts): (name or 'unknown', score,
    index of the crop). One matrix product for all of them."""
    V = np.stack([_vec(cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA)) for c in crops])
    gnames, gidx, gmat, _ = _game_matrix()
    best = ('unknown', -1.0, 0)
    if len(gnames):
        S = (V @ _P.T) / (np.linalg.norm(V @ _P.T, axis=1, keepdims=True) + 1e-6) @ gmat.T   # crops x references
        per = np.full((len(crops), len(gnames)), -1.0)
        for j in range(len(gnames)):
            per[:, j] = S[:, gidx == j].max(axis=1)
        top, second = _top_two(per, gnames)
        ok = (top >= GAME_MATCH) & (top - second >= GAME_MARGIN)
        k = int(np.argmax(np.where(ok, top, -1)))
        if ok[k]:
            name = gnames[int(per[k].argmax())]
            return ('unknown' if tooltip_only(name) else name), float(top[k]), k
        k = int(top.argmax())
        best = ('unknown', float(top[k]), k)
    names, bank = _icon_bank(24)
    S = V @ bank.T
    srt = np.stack(_top_two(S, names)[::-1], axis=1)
    # official art: near-identical, or clearly the only candidate (a stack counter or count badge
    # over the icon lowers the score but not the lead: Titan's Resolve 0.83, 0.47 ahead). Checked
    # on held-out icons and 250 tooltip-named bench crops: no wrong name.
    ok = (((srt[:, -1] >= ART_MATCH) & (srt[:, -1] - srt[:, -2] >= ART_MARGIN))
          | ((srt[:, -1] >= ART_DECISIVE) & (srt[:, -1] - srt[:, -2] >= ART_LEAD)))
    k = int(np.argmax(np.where(ok, srt[:, -1], -1)))
    if ok[k]:
        name = names[int(S[k].argmax())]
        return ('unknown' if tooltip_only(name) else name), float(srt[k, -1]), k
    k2 = int(srt[:, -1].argmax())
    return ('unknown', float(srt[k2, -1]), k2) if srt[k2, -1] > best[1] else best


def bench_slot_crop(frame, i, dx=0, dy=0):
    h, w = frame.shape[:2]
    s = h / 1080
    half = round(SLOT_HALF * s)
    x, y, _ = slot_point(i)
    cx, cy = round(x * s) + dx, round(y * s) + dy
    return frame[cy - half:cy + half, cx - half:cx + half]


def _base(n):
    return re.sub(r'\s*\(.*$', '', n or '').strip()


def _unrelated(a, b):
    """Different items; only a consumable's uses count may differ. Radiant and ordinary forms are distinct."""
    a, b = _base(a).lower(), _base(b).lower()
    return a != b


class ItemTracker:
    """What is on the item bench, slot by slot, kept from events (the user, 2026-10-15: "the bench should have a
    tracker all the time for everything on it"). Our own give takes an item off and the game closes the gap: the
    items below move up one slot (run 20261015-003101 3-2: Tear, Tear, Chain Vest -> Tear, Chain Vest). A name read
    as text (the tooltip) or known from an event is never replaced by a picture match - a picture that disagrees
    marks the slot disputed until its tooltip is read again; the screen adds what arrives (orbs, carousels, a
    Remover's returns) and corrects names only guessed from the picture."""

    def __init__(self, n=N_SLOTS):
        self.n = n
        self.slots = [None] * n          # name, or None (empty)
        self.text = [False] * n          # the name was read as text (tooltip) or follows from our own action
        self.coming = []                 # [(name, time)]: items a sold unit held, on their way to the item bench
        self.disputed = [None] * n       # a picture name that differs from the text name: the tooltip settles it
        self.fresh = [False] * n         # read as text in this round (a give then needs no tooltip check)
        self.changes = []                # [(slot, was, now, stage)]: names the game changed, not our own action
        self.arrived = None              # (time, [names]) of the last items that arrived below the ones held
        self.stage = None                # the stage of the last read

    def expect(self, names, now):
        """A sold unit's items come back to the item bench; the picture often knows no completed item (game 36: Infinity
        Edge and Evenshroud from the sold Xayah and Rakan arrived as 'unknown', 'unknown' at 4-2, the player could
        not give them and fought 4-2 without them). The next 'unknown' arrivals take these names (not as text: a
        tooltip read still corrects them, and a give confirms its slot by the tooltip first)."""
        self.coming += [(n, now) for n in names if n and n != 'unknown']

    def _name_arrivals(self, slots, now=None, named=True):
        """Name 'unknown' slots among `slots` from the items expected back (within 120 s of their sell); an arrival
        read by name (named=True) uses up its expectation."""
        import time as _t
        now = _t.time() if now is None else now
        self.coming = [(n, t) for n, t in self.coming if now - t < 120]
        plain = lambda n: re.sub(r'\s*\(.*$', '', n or '').strip()
        for i in slots:
            n = self.slots[i]
            hit = next((k for k, (c, _) in enumerate(self.coming)
                        if named and n not in (None, 'unknown') and plain(c) == plain(n)), None)
            if hit is None and n == 'unknown' and self.coming:
                hit = 0
                self.slots[i], self.text[i] = self.coming[0][0], False
            if hit is not None:
                del self.coming[hit]

    def names(self):
        # A contradicted tooltip is historical evidence, not the current item. Keep it internally for the
        # correction log, but never tell the planner/executor it owns that item while the new tooltip is pending.
        return ['unknown' if self.disputed[i] and not self.text[i] else n for i, n in enumerate(self.slots)]

    def taken(self, i):
        """Our give took the item off slot i: the rest move up (within the first column, then the second)."""
        if 0 <= i < self.n:
            del self.slots[i], self.text[i], self.disputed[i], self.fresh[i]
            self.slots.append(None)
            self.text.append(False)
            self.disputed.append(None)
            self.fresh.append(False)

    def confirm(self, i, name):
        """Slot i holds `name`, read as text."""
        if 0 <= i < self.n:
            old = self.slots[i]
            if old not in (None, 'unknown') and _unrelated(old, name):
                self.changes = (self.changes + [(i, old, name, self.stage)])[-8:]
            self.slots[i], self.text[i], self.fresh[i] = name, True, True
            if self.disputed[i] and not _unrelated(self.disputed[i], name):
                self.disputed[i] = None          # the tooltip agrees with the picture; else that picture is refuted

    def new_round(self):
        """A new round: the game can change items on the bench at a round's start without any action of ours (game
        37, run 20261029-042013: the components changed every round from 2-5, the same slots holding Chain Vest and
        B.F. Sword at 2-6, two Rods at 2-7). A name read as text last round still holds against the picture, but the
        first give of a round confirms its slot by the tooltip again."""
        self.fresh = [False] * self.n
        for i, name in enumerate(self.slots):
            if tooltip_only(name):
                self.slots[i], self.text[i], self.disputed[i] = 'unknown', False, None

    def returned(self, names, read, tool_slot=None, tool_consumed=None):
        """A Remover (or Reforger) took a unit's items off: `names` are back on the item bench ('unknown': a
        Reforger's random item); `read`: the item bench just after (per slot a picture name, 'unknown' or None). The
        fight reads no item bench - this tracker stands in for it - so a transfer's give must find them here (run
        20261023-063338 4-6: Evenshroud, taken off a benched Rakan in the countdown, stayed "not on the item bench"
        for the give to Taric; he fought 4-6 and 4-7 without it). They fill the first free slots, as arrivals do; a
        tool used up on the way leaves its slot (the items below move up). -> the slots they took."""
        held = sum(1 for n in self.slots if n is not None)
        consumed = (sum(1 for n in read if n is not None) == held + len(names) - 1
                    if tool_consumed is None else tool_consumed)
        if tool_slot is not None and consumed:
            self.taken(tool_slot)
        # other items can have landed since the last read - a sold unit's, an orb's. They stand in the free slots too:
        # filling "the first free slots" then filed the returned item under another item's slot (Set 19 benchmark, opus-5
        # 4-7: Viego sold with Edge of Night and Warmog's, Chain Vest taken off Swain - tracked on slot 2, which held
        # Edge of Night; the give found the Vest on slot 4, slot 2 kept a second Vest that never existed, and the next
        # plan ordered it twice)
        shown = [i for i in range(self.n) if self.slots[i] is None and i < len(read) and read[i] is not None]
        foreign = set()
        if len(shown) > len(names):
            left, ours = list(names), set()
            for i in shown:
                hit = next((m for m in left if m != 'unknown' and not _unrelated(read[i], m)), None)
                if hit is not None:
                    ours.add(i)
                    left.remove(hit)
            rest = [i for i in shown if i not in ours]
            rest.sort(key=lambda i: (read[i] != 'unknown', -i))      # an unread picture first, else the last arrivals
            foreign = set(shown) - ours - set(rest[:len(left)])
            for i in foreign:
                self.slots[i], self.text[i], self.fresh[i] = read[i], False, False
            self._name_arrivals(sorted(foreign))
        left, new = list(names), []
        for i in range(self.n):
            if not left:
                break
            if self.slots[i] is not None:
                continue
            seen = read[i] if i < len(read) else None
            # (an unread picture takes a name that no later picture shows)
            later = [read[j] for j in range(i + 1, min(self.n, len(read))) if self.slots[j] is None]
            first = next((m for m in left if m not in later), left[0]) if seen == 'unknown' else left[0]
            name = seen if seen in left or (left[0] == 'unknown' and seen) else first
            left.remove(name if name in left else left[0])
            # a name from the unit's own record, not contradicted by the picture, follows from our own action: its give
            # needs no tooltip first (the owner, game 88 4-6, x32.6: "after removal, it clicks each item to confirm,
            # and then there is no time left to give them")
            known = name not in (None, 'unknown') and seen in (None, 'unknown', name)
            self.slots[i], self.text[i], self.fresh[i] = name, known, known
            new.append(i)
        return new

    def changed_lines(self, stage):
        """The state's mark for item-bench slots whose item the game changed in this stage (no give of ours)."""
        got = [(i, a, b) for i, a, b, st in self.changes if st == stage and self.slots[i] == b]
        out = [('Item bench changed by the game this round (no give of ours): '
                + ', '.join(f'slot {i}: {a} -> {b}' for i, a, b in got))] if got else []
        dis = [(i, self.slots[i], p) for i, p in enumerate(self.disputed) if p and self.slots[i]]
        if dis:
            out.append('Item bench slots whose icon changed since their name was read (being read again; a give '
                       'there checks the tooltip first): ' + ', '.join(f'slot {i}: {a} (the picture now reads {p})'
                                                                   for i, a, p in dis))
        return out

    def sync(self, read, text=None, now=None, stage=None):
        """A stable read of the bench: per slot a name, 'unknown' or None; text[i]: that name was read as text.
        -> what changed, for the log ('' when nothing did)."""
        text = list(text or [False] * len(read))
        self.stage = stage if stage is not None else self.stage
        occ_t = [n is not None for n in self.slots]
        occ_r = [n is not None for n in read]
        if occ_t == occ_r:
            changed = []
            for i, n in enumerate(read):
                if n is None:
                    continue
                old = self.slots[i]
                # a picture name (a stable read) for another item than the text name: the game may have changed the
                # item (game 37 3-7: the tracker kept "Recurve Bow", read as text at 3-6, on a slot the picture read
                # Sparring Gloves at 1.00; the give skipped its tooltip check and Gromp's Recurve Bow + the Gloves made
                # Last Whisper), or the picture misreads (run 20261015-003101: "Negatron Cloak" on a Chain Vest).
                # The name stays, the slot is disputed: no longer text, so the idle read and the give's check read
                # its tooltip, which settles it
                if (self.text[i] and not text[i] and n != 'unknown' and old not in (None, 'unknown')
                        and _unrelated(old, n)):
                    if self.disputed[i] == n:
                        continue                     # the tooltip was read after this picture and kept the name
                    self.disputed[i] = n
                    changed.append(f'{i}: {old} disputed (the picture reads {n})')
                    self.text[i] = self.fresh[i] = False
                    continue
                if self.disputed[i] and not text[i] and n != 'unknown':
                    if _unrelated(self.disputed[i], n):
                        self.disputed[i] = None      # another icon again: as any read
                    else:
                        continue                     # the same disputed picture: the tooltip decides
                if text[i] or old in (None, 'unknown') or (not self.text[i] and n != 'unknown'):
                    if old != n:
                        changed.append(f'{i}: {old} -> {n}')
                        if old not in (None, 'unknown') and _unrelated(old, n):
                            self.changes = (self.changes + [(i, old, n, stage)])[-8:]
                    if text[i]:
                        self.disputed[i] = None
                    self.slots[i], self.text[i] = n, text[i] or (self.text[i] and old == n)
                    self.fresh[i] = text[i] or (self.fresh[i] and old == n)
            return '; '.join(changed)
        k_t, k_r = sum(occ_t), sum(occ_r)
        prefix = lambda occ: all(occ[:sum(occ)])
        if prefix(occ_t) and prefix(occ_r) and k_r > k_t:
            # new items arrived below what we hold: keep ours, take the new ones as read
            for i in range(k_t, k_r):
                self.slots[i], self.text[i], self.fresh[i] = read[i], text[i], text[i]
            self._name_arrivals(range(k_t, k_r), now)
            self.arrived = (now, self.slots[k_t:k_r])
            return f'arrived: {self.slots[k_t:k_r]}'
        # something we did not do: start again from the screen
        old = [n for n in self.slots if n]
        self.slots = list(read) + [None] * (self.n - len(read))
        self.text = text + [False] * (self.n - len(text))
        self.disputed = [None] * self.n
        self.fresh = list(self.text)
        self._name_arrivals(range(self.n), now, named=False)
        return f'reset from the screen (tracked {old}, read {[n for n in read if n]})'


def bench_filled(frame: np.ndarray):
    """-> per item-bench slot, whether an item is there (read_item_bench's empty test, without naming the icons:
    ~0.1 ms against ~27 ms). A give's or a Remover's outcome shows in it at once: the bench closes up after a give, the
    unit's items fill the first free slots after a Remover."""
    h = frame.shape[0]
    size = 2 * round(SLOT_HALF * h / 1080)
    used = 10 * bench_columns(frame)
    out = []
    for i in range(N_SLOTS):
        crop = bench_slot_crop(frame, i)
        out.append(i < used and crop.shape[:2] == (size, size) and not (crop.mean() < 30 and crop.std() < 18))
    return out


def read_item_bench(frame: np.ndarray, detail=False):
    """-> list of 20 (two columns of 10): item name, 'unknown' (an item is there, not recognised), or None
    (empty). detail=True -> list of (name, score, crop)."""
    h, w = frame.shape[:2]
    s = h / 1080
    size = 2 * round(SLOT_HALF * s)
    out = []
    used = 10 * bench_columns(frame)         # no second column: the trait panel's icons stand there
    for i in range(N_SLOTS):
        crop = bench_slot_crop(frame, i)
        if i >= used or crop.shape[:2] != (size, size) or (crop.mean() < 30 and crop.std() < 18):
            out.append((None, 0.0, None) if detail else None)
            continue
        # icons are small: the match is only sharp when aligned to ~1px, so search a little
        crops = [bench_slot_crop(frame, i, dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
        crops = [c for c in crops if c.shape[:2] == (size, size)]
        name, score, j = identify_best(crops)
        x, y, _ = slot_point(i)
        name = radiant_form(frame, (x * s, y * s), SLOT_HALVES * s, name, True, 2)
        out.append((name, score, crops[j].copy()) if detail else name)
    return out


# The item icons over a unit: up to 3 squares in a row under the left end of its health bar
# (1080p offsets from the bar point board.green_bars gives), each in a dark frame. Measured on
# recorded frames: the frame's top-left is 36.7 left / 10.0 below the bar point, frames are 25.0
# wide and touch (25.0 apart); the art inside starts 0.75 in and is 22.8 wide.
UNIT_ICON = dict(dx=-36.7, dy=10.0, step=24.98, frame=25.0, inset=0.75, art=22.8)


def _best_frame(f, x0, y0, n, rx, ry):
    """(score, x, y): the n x n square near (x0, y0) (+-rx, +-ry) whose 2-px border is darkest -
    score = share of dark pixels in that border."""
    ys, xs = y0 - ry, x0 - rx
    reg = f[max(0, ys):ys + n + 2 * ry + 1, max(0, xs):xs + n + 2 * rx + 1]
    if ys < 0 or xs < 0 or reg.shape[0] < n + 2 * ry + 1 or reg.shape[1] < n + 2 * rx + 1:
        return 0.0, x0, y0
    dark = (reg.max(axis=2) < 70).astype(np.int32)
    ii = np.pad(dark.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def rect(y, x, m):                    # sums of every m x m square with top-left (y.., x..)
        return ii[y + m:y + m + 2 * ry + 1, x + m:x + m + 2 * rx + 1] - ii[y:y + 2 * ry + 1, x + m:x + m + 2 * rx + 1] \
            - ii[y + m:y + m + 2 * ry + 1, x:x + 2 * rx + 1] + ii[y:y + 2 * ry + 1, x:x + 2 * rx + 1]
    ring = (rect(0, 0, n) - rect(2, 2, n - 4)) / (n * n - (n - 4) ** 2)
    j = np.unravel_index(int(ring.argmax()), ring.shape)
    return float(ring[j]), xs + int(j[1]), ys + int(j[0])


EXPECT_MATCH = 0.90     # an icon is the item a give expects at this score against that item alone (identify_among):
                        # true icons 0.95-0.98, other items and empty slots <= 0.77 (run 20261018-102854 fails 01/12/14)


def read_unit_items(frame: np.ndarray, bar, expect=None):
    """Items shown over one unit: bar = (x, y) of its health bar in 1080p coordinates
    (board.green_bars). -> list of (name or 'unknown', score, art crop), left to right; [] = none.
    An icon counts only with its dark frame and a coloured inside (no frame: no item - items fill
    from the left, so the row ends there). expect: the item a give just put there - an icon that matches it
    alone at EXPECT_MATCH is named it, also in a faint frame (run 20261018-102854: a Sunfire Cape named at 0.913
    against all items, 0.978 against itself, in a 0.75 frame, ended the row: 'no items', the give 'missing')."""
    h, w = frame.shape[:2]
    s = h / 1080
    ins, art = round(UNIT_ICON['inset'] * s), round(UNIT_ICON['art'] * s)
    cx, cy = w / 2 + (bar[0] - 960) * s, bar[1] * s
    out, px, py, n = [], None, None, None
    for k in range(3):
        if px is None:
            # the bar point can be ~12 px off (where the green run starts varies), and a glowing
            # icon's frame reads 1 px wider: search sizes and a wider window for the first icon
            x0, y0 = round(cx + UNIT_ICON['dx'] * s), round(cy + UNIT_ICON['dy'] * s)
            r, px, py, n = max(_best_frame(frame, x0, y0, m, 14, 6) + (m,)
                               for m in {round((UNIT_ICON['frame'] + d) * s) for d in (-0.7, 0, 0.7)})
        else:
            r, px, py = _best_frame(frame, px + n, py, n, 2, 1)
        inner = frame[py + 3:py + n - 3, px + 3:px + n - 3]
        # a faint frame (0.55-0.75: its top edge on the blue mana bar, a glow behind it) counts only around a
        # clearly named icon: Sentinel's Protector's Vow and Aphelios's Bloodthirster were missed round after
        # round at 0.56-0.66 (runs 152104, 213127), while dark bodies there match Hand Of Justice at <= 0.91
        weak = r < 0.75
        if r < 0.55 or inner.size == 0 or inner.std() < 25 or inner.max(axis=2).mean() < 60:
            break
        # the name is only sharp when the art is aligned to ~1 px: try small shifts
        o = ins + (n - round(UNIT_ICON['frame'] * s)) // 2
        crops = [frame[py + o + dy:py + o + dy + art, px + o + dx:px + o + dx + art]
                 for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
        crops = [c for c in crops if c.shape[:2] == (art, art)]
        if not crops:
            break
        name, score, j = identify_best(crops)
        if expect and name != expect:
            own = identify_among(crops, [expect])[1]
            if own >= EXPECT_MATCH and (name == 'unknown' or score < own):
                name, score = expect, own
        middle = (px + n / 2, py + n / 2)
        if name == 'unknown' and not weak:
            # a Radiant's art is drawn smaller, inside its gold border: named at that size, and only if it has the border
            h = round(UNIT_HALVES[1] * n * 56 / 66)
            x0, y0 = round(middle[0]) - h, round(middle[1]) - h
            small = [frame[y0 + dy:y0 + dy + 2 * h, x0 + dx:x0 + dx + 2 * h] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            other, match, _ = identify_best(small)
            if has_radiant(other) and radiant_form(frame, middle, UNIT_HALVES * n, other) in _PLAIN_OF:
                name, score = other, match
        name = radiant_form(frame, middle, UNIT_HALVES * n, name)
        if weak and not (expect and ordinary(name) == ordinary(expect) and score >= EXPECT_MATCH) and (name == 'unknown' or score < WEAK_NAMED):
            break
        out.append((name, score, crops[j].copy()))
    return out


PANEL_ITEMS = [(1728, 573), (1800, 573), (1872, 573)]     # item slots of a unit's info panel (right-anchored)
# half the side an ordinary and a Radiant icon fill there, on the item bench (1080p) and over a unit (of its dark frame)
PANEL_HALVES, SLOT_HALVES, UNIT_HALVES = np.array([32.2, 32.2]), np.array([22.2, 22.2]), np.array([.455, .43])


def panel_item_crops(frame, k=0):
    """Shifted crops of item slot k of an open unit info panel, or None when the slot is empty."""
    h, w = frame.shape[:2]
    s = h / 1080
    half = round(29 * s)
    px, py = PANEL_ITEMS[k]
    cx, cy = round(w - (1920 - px) * s), round(py * s)
    c0 = frame[cy - half:cy + half, cx - half:cx + half]
    if c0.shape[:2] != (2 * half, 2 * half) or (c0.mean() < 32 and c0.std() < 12):
        return None
    return [c for dy in (-2, 0, 2) for dx in (-2, 0, 2)
            if (c := frame[cy + dy - half:cy + dy + half, cx + dx - half:cx + dx + half]).shape[:2] == (2 * half, 2 * half)]


def identify_among(crops, names):
    """Which of `names` an icon shows (shifted crops of it), by the in-game and the official icons: (name, score,
    lead over the next name). A short list - a carousel's offer - separates far better than all items."""
    names = {n for n in names if n}
    if not crops or not names:
        return None, -1.0, 0.0
    V = np.stack([_vec(cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA)) for c in crops])
    scores = {}
    gnames, gidx, gmat, _ = _game_matrix()
    if len(gnames):
        # the in-game references are fingerprints (256 projections, prints.py): the crops are projected the same
        # way (identify_best) - a raw 768-number vector against them raised a shape error since 2026-10-16
        P = V @ _P.T
        S = (P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-6)) @ gmat.T
        for j, n in enumerate(gnames):
            if n in names:
                scores[n] = max(scores.get(n, -1.0), float(S[:, gidx == j].max()))
    anames, bank = _icon_bank(24)
    S = V @ bank.T
    for j, n in enumerate(anames):
        if n in names:
            scores[n] = max(scores.get(n, -1.0), float(S[:, j].max()))
    if not scores:
        return None, -1.0, 0.0
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    lead = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else -1.0)
    return ranked[0][0], ranked[0][1], lead


def read_panel_items(frame: np.ndarray):
    """Items shown in an open unit info panel: up to 3 names ('unknown' = something unrecognised)."""
    h, w = frame.shape[:2]
    s = h / 1080
    out = []
    for k, (px, py) in enumerate(PANEL_ITEMS):
        crops = panel_item_crops(frame, k)
        if crops:
            name = identify_best(crops)[0]
            if name == 'unknown':                # the panel's icons are large: the official art alone names them
                names, bank = _icon_bank(38)
                S = np.stack([_vec(cv2.resize(c, (38, 38), interpolation=cv2.INTER_AREA)) for c in crops]) @ bank.T
                best, second = _top_two(S, names)
                j = int(best.argmax())
                if best[j] >= 0.75 and best[j] - second[j] >= 0.2 and not tooltip_only(names[int(S[j].argmax())]):
                    name = names[int(S[j].argmax())]
            out.append(radiant_form(frame, (w - (1920 - px) * s, py * s), PANEL_HALVES * s, name, reach=2))
    return out


# ---- decisions --------------------------------------------------------------------

def plan_strip(bench_items, board_units, plan, stripped):
    """-> (slot_index, unit, why): use a Remover to take items off a champion, or None.

    Only when the carry has room and a champion holds completed items that are worth
    clearly more on the carry than on itself; the items return to the bench and the
    normal item rules then hand them out (the carry weighs most). Once per unit per
    id set in `stripped`."""
    slot = next((i for i, n in enumerate(bench_items) if is_remover(n)), None)
    if slot is None:
        return None
    carry = next((u for u in board_units if u.info and plan.carry and u.name == plan.carry), None)
    if not carry or holder_kind(carry) not in ('AD', 'AP'):
        return None
    free = sum(1 for n in bench_items if not n)
    for u in board_units:
        if u is carry or u.id in stripped or not u.items or free < len(u.items):
            continue
        k = holder_kind(u)
        if k == holder_kind(carry):
            # same damage type: the items belong on the carry once it clearly outranks this holder
            rank = lambda x: (x.cost + 1) * {1: 1, 2: 1.8, 3: 3}.get(x.star, 1)
            gain = sum(VALUE[k].get(i, 0) for i in u.items if i in RECIPES) if rank(carry) >= 1.5 * rank(u) else 0
        else:
            gain = sum(VALUE[holder_kind(carry)].get(i, 0) - VALUE.get(k, {}).get(i, 0)
                       for i in u.items if i in RECIPES)
        room = 3 - len(carry.items)
        if gain >= 8 and room >= 1:
            return slot, u, f'remover: {", ".join(u.items)} are worth more on {carry} than on {u}'
    return None


def plan_item_move(bench_items, board_units, plan, stage):
    """-> (slot_index, unit, why) for the next component to hand out, or None.

    Priority: finish an item on a unit already holding a component; else
    build the best (item, holder) pair from two bench components; late in
    the game, hand a lone component to the carry anyway."""
    slots = [(i, n) for i, n in enumerate(bench_items) if n in COMPONENTS]
    full = [(i, n) for i, n in enumerate(bench_items) if n in RECIPES]
    holders = [u for u in board_units if u.info]
    if not holders:
        return None

    def kind(u):
        return holder_kind(u)

    def cap(u):
        return len(u.items) < 3

    def value(item, u):
        if item in ANYONE:
            return ANYONE[item]
        k = kind(u)
        v = VALUE.get(k, {}).get(item, 0)
        if not v:
            return 0
        weight = (u.cost + 1) * {1: 1, 2: 1.8, 3: 3}.get(u.star, 1)
        if plan.carry and u.name == plan.carry:
            weight *= 1.8
        return v * weight

    # 0. completed items straight from the bench (anvils, carousel)
    for i, n in full:
        best = max(((value(n, u), u) for u in holders if cap(u)), key=lambda t: t[0], default=None)
        if best and best[0] > 0:
            return i, best[1], f'equip {n}'

    # 1. finish a half-built item with the best-value completion
    done = None
    for u in holders:
        for c in (c for c in u.items if c in COMPONENTS):
            for i, n in slots:
                item = BY_PAIR.get(tuple(sorted((c, n))))
                v = value(item, u) if item else 0
                if v > 0 and (done is None or v > done[0]):
                    done = (v, i, u, f'{c}+{n} -> {item} on {u}')
    if done:
        return done[1:]

    # 2. start the best new item from two bench components
    best = None
    for a in range(len(slots)):
        for b in range(a + 1, len(slots)):
            item = BY_PAIR.get(tuple(sorted((slots[a][1], slots[b][1]))))
            if not item:
                continue
            for u in holders:
                if len(u.items) > 1 or any(c in COMPONENTS for c in u.items):
                    continue            # needs room for a full item, no half-built one pending
                v = value(item, u)
                if v > 0 and (best is None or v > best[0]):
                    best = (v, slots[a][0], u, item)
    if best:
        return best[1], best[2], f'build {best[3]} on {best[2]}'

    # 3. from stage 4 a lone component is still stats on the carry
    if stage and stage >= (4, 1) and slots:
        carry = max((u for u in holders if kind(u) in ('AD', 'AP') and cap(u)),
                    key=lambda u: (u.cost + 1) * u.star, default=None)
        if carry:
            return slots[0][0], carry, f'late: {slots[0][1]} on {carry}'
    return None


_DESC = {}

_REUSABLE_DATA = {item_name(it['name']): it['desc'] for it in load().items
                  if 'Item.Equippable.Reusable' in (it.get('tags') or ())}
REUSABLE = frozenset(_REUSABLE_DATA)


def is_reusable(name):
    return _base(name) in REUSABLE


@cache
def reusable_trait(name):
    """A trait required by the reusable item's target clause, when the game names one."""
    desc = _REUSABLE_DATA.get(_base(name), '')
    traits = CATALOG.traits
    target = re.search(r'\b(?:use on|drag it onto)\s+(?:an?|another)\s+([^.!?]+?)\s+(?:champion|member)\b',
                       desc, re.I)
    return next((trait for trait in traits if target and trait.casefold() == target[1].casefold()), None)


def already_marked(name, notice):
    notice = (notice or '').lower()
    return 'already your' in notice


@cache
def fills_row(name):
    """It takes all three item slots of its holder ("[Consumes 3 item slots.]"): nothing else goes on that unit."""
    return bool(re.search(r'\bconsumes 3 item slots\b', item_desc(name), re.I))


@cache
def _item_data():
    return {item_name(it['name']): it for it in load().items}


def item_kind(name):
    """component, completed, emblem, radiant, artifact, support, consumable or special (the game data's tags)."""
    item = _item_data().get(_base(name))
    return item_category(item) if item else None


def _trait_named(text):
    key = lambda s: ''.join(ch for ch in s.casefold() if ch.isalnum())
    return next((t for t in CATALOG.traits if key(t) == key(text or '')), None)


@cache
def target_limits(name):
    """Who can take an item, from the item's own data and text; only what is found there:
    {'not': traits it cannot join (the data's incompatibleTraits: an emblem and its own trait), 'trait': the trait its
    target needs, 'cost': (highest cost, exact), 'unique': one per champion}."""
    item = _item_data().get(_base(name))
    if item is None:
        return {}
    out, desc = {}, item['desc']
    api = {t['apiName'].casefold(): t['name'] for t in load().traits}
    banned = [api[a.casefold()] for a in item.get('incompatibleTraits') or () if a.casefold() in api]
    if banned:
        out['not'] = tuple(banned)
    use = re.search(r'\buse on (?:an?|another)\s+([^.!?]*?)\s*\b(?:champion|unit|member)\b( or less)?', desc, re.I)
    if use:
        words = use[1]
        cost = re.match(r'(\d)-cost\b( or less)?\s*', words)
        if cost:
            out['cost'] = (int(cost[1]), not (cost[2] or use[2]))
            words = words[cost.end():]
        if trait := _trait_named(words):
            out['trait'] = trait
    only = re.search(r'\bOnly (.+?) champions can hold this item\b', desc, re.I)
    if only and (trait := _trait_named(only[1])):
        out['trait'] = trait
    if re.search(r'\bUnique - only 1 per champion\b', desc, re.I):
        out['unique'] = True
    return out


def special_target(name):
    """An item that only some units can take (one named champion, one trait), or a quest's own item: it may have no
    target now, so no plan is sent back for leaving it on the item bench."""
    tags = (_item_data().get(_base(name)) or {}).get('tags') or ()
    return bool(exclusive_holder(name) or 'trait' in target_limits(name) or any('QuestItem' in t for t in tags))


@cache
def exclusive_holder(name):
    # An item issued for one named champion can wait for that champion.
    desc = item_desc(name)
    match = re.search(r'\bOnly (.+?) can hold this item\b', desc, re.I)
    unit = CATALOG.unit(match[1]) if match else None
    return unit.name if unit else None


def item_desc(name):
    """The item tooltip with its game-data values filled in, or an empty string."""
    base = item_name(re.sub(r'\s*\(.*$', '', name or '').strip())
    if not _DESC:
        # the stat line (Deathblade's "60% AD") is part of what hovering the item shows
        _DESC.update((item_name(it['name']), ' '.join(filter(None, (it['statLine'], it['desc']))))
                     for it in load().items)
    if base not in _DESC and base.endswith(' Emblem'):
        # an emblem the game data has no entry for (Blossom Emblem, run 20261010-010345): its trait is known
        from tft_player.catalog import CATALOG
        trait = base[:-len(' Emblem')]
        if trait in CATALOG.traits:
            _DESC[base] = f'The holder gains the {trait} trait.'
    from tft_player.patch_data import with_note
    return with_note('items', base, _DESC.get(base, ''))
