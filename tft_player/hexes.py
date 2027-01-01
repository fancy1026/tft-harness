"""Things that live on board hexes and are not units: a hex that gives its unit something (the Manager trait's
spotlight hex) and objects standing on a hex without a health bar (the Beach Pop trait's instruments).

Which of them can be there comes from the game's own texts (a fielded trait or a held augment that says "gain a ...
hex" or "gain placeable ..."), never from a list of names. WHERE they are is read off the board floor:

- The floor colour of each hex is steady in an arena (spread 1-3 of 255 over a game), so each hex is compared with
  its own colour before the mechanic came up. That works on any arena skin.
- An object lights the six hexes around it, in the planning phase only. Each lit hex has a bright rim, on every arena
  seen: read without any earlier floor (rims). In 19.1 the floor of the lit hexes was coloured too and the rim
  faint in our own games: a fixed blend over the floor (BLEND, measured on two games, residual 1-2), read second.
- A spotlight hex has a deep blue floor with a cyan rim; a unit's own floor decoration covers its middle, so the band
  along its edge is measured.

Nothing here runs an input. No source in play: no reading beyond the floor's own colour, no line in any prompt.
"""
from __future__ import annotations

import itertools
import re
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from tft_player.board import ALL_HEXES, HOME_MIN, home_similarity, hex_xy

REGION = (420, 330, 1460, 800)       # x0, y0, x1, y1 (1080p, centred): the four rows' floor
FLOOR_DY = 24                        # a hex's drawn centre lies this far under the point units are dragged to
BLEND = ((0.66, 12.8), (0.72, 9.1), (0.23, 79.1))     # r, g, b: coloured = keep * floor + add
TINT_MIN = 0.6                       # a coloured hex: at least this share of the full blend
GLOW_MIN = 0.15                      # a spotlight hex: this share of its edge band turned blue
READS, READ_S = 3, 0.35              # reads that must agree, and the time between them
BASE_READS = 12
RIM_MIN = 12                         # a rim: this much brighter than the floor on both its sides
RIM_SHARE = 0.45                     # of the sides round an object, this many must show the rim (units cover some)


def neighbours(rc):
    """The hexes touching rc. Rows 1 and 3 stand half a hex left of rows 0 and 2."""
    r, c = rc
    side = (c - 1, c) if r % 2 else (c, c + 1)
    near = [(r, c - 1), (r, c + 1)] + [(q, k) for q in (r - 1, r + 1) for k in side]
    return [h for h in near if 0 <= h[0] <= 3 and 0 <= h[1] <= 6]


@lru_cache(maxsize=1)
def _masks():
    """Per hex the pixels of its floor (the lower half: a unit stands over the upper one) and of its edge band."""
    import cv2
    plane = lambda r, c: ((c - 0.5 * (r % 2)) * 3 ** 0.5, -1.5 * r)
    M, _ = cv2.findHomography(np.float32([plane(*h) for h in ALL_HEXES]), np.float32([hex_xy(*h) for h in ALL_HEXES]))
    size = (REGION[3] - REGION[1], REGION[2] - REGION[0])

    def area(h, k):
        x, y = plane(*h)
        p = [(x + k * np.sin(np.pi / 3 * i), y + k * np.cos(np.pi / 3 * i)) for i in range(6)]
        q = cv2.perspectiveTransform(np.float32(p)[None], M)[0] + (0, FLOOR_DY) - REGION[:2]
        m = np.zeros(size, np.uint8)
        cv2.fillPoly(m, [np.int32(q)], 1)
        return m, int(q[:, 1].mean())
    out = {}
    for h in ALL_HEXES:
        floor, mid = area(h, 0.78)
        floor[:max(0, mid - 8)] = 0
        out[h] = (np.where(floor > 0), np.where((area(h, 0.97)[0] > 0) & (area(h, 0.80)[0] == 0)))
    return out


def _region(frame):
    import cv2
    h, w = frame.shape[:2]
    s = h / 1080
    X = lambda x: max(0, round(w / 2 + (x - 960) * s))
    crop = np.ascontiguousarray(frame[round(REGION[1] * s):round(REGION[3] * s), X(REGION[0]):X(REGION[2])])
    return cv2.resize(crop, (REGION[2] - REGION[0], REGION[3] - REGION[1]), interpolation=cv2.INTER_AREA)


def measure(frame):
    """frame (RGB) -> (floor colour, 28 x 3; blue share of the edge band, 28)."""
    crop = _region(frame).astype(np.int16)
    floor, glow = [], []
    for h_ in ALL_HEXES:
        a, b = _masks()[h_]
        floor.append(np.median(crop[a], axis=0))
        e = crop[b]
        glow.append(float(((e[:, 2] - e[:, 0] > 70) & (e[:, 1] - e[:, 0] > -15)).mean()))
    return np.array(floor, np.float32), np.array(glow, np.float32)


@lru_cache(maxsize=1)
def _sides():
    """The board's hex sides, each once: ({hex: indexes of its 6 sides}, sampling points in REGION, sides x points along
    the side x places across it)."""
    import cv2
    plane = lambda r, c: ((c - 0.5 * (r % 2)) * 3 ** 0.5, -1.5 * r)
    M, _ = cv2.findHomography(np.float32([plane(*h) for h in ALL_HEXES]), np.float32([hex_xy(*h) for h in ALL_HEXES]))
    index, of, pts = {}, {}, []
    along, across = np.linspace(-0.4, 0.4, 13), np.linspace(-0.24, 0.24, 17)       # (a side is 1 long)
    for h in ALL_HEXES:
        x, y = plane(*h)
        of[h] = []
        for i in range(6):
            a = np.pi / 3 * i
            n = np.array([np.cos(a), np.sin(a)])                       # out of the hex, through the side's middle
            mid = np.array([x, y]) + n * 3 ** 0.5 / 2
            key = tuple(np.round(mid, 2) + 0.0)
            if key not in index:
                index[key] = len(index)
                t = np.array([-n[1], n[0]])
                pts.append(mid + along[:, None, None] * t + across[None, :, None] * n)
            of[h].append(index[key])
    q = cv2.perspectiveTransform(np.float32(pts).reshape(1, -1, 2), M)[0] + (0, FLOOR_DY) - REGION[:2]
    return of, q.reshape(-1, len(along), len(across), 2).astype(np.float32)


def rims(frame):
    """Per side of the board's hexes, the share of its length with a bright line on it (0-1): the rim the game draws
    round every lit hex, on any arena - the lit hexes' floor itself is a deep blue on some screens and unchanged on
    others (run 20261231-083900). A line: brighter than the floor on both its sides, so no edge of a stone counts."""
    import cv2
    crop = _region(frame).astype(np.float32).mean(axis=2)
    _, pts = _sides()
    n, a, c, _ = pts.shape
    v = cv2.remap(crop, pts.reshape(n, a * c, 2), None, cv2.INTER_LINEAR).reshape(n, a, c)
    line = v[:, :, 5:12].max(axis=2)                                    # (its place varies by a few px)
    return ((line - v[:, :, :3].mean(axis=2) > RIM_MIN) & (line - v[:, :, -3:].mean(axis=2) > RIM_MIN)).mean(axis=1)


@lru_cache(maxsize=1)
def _rim_sets():
    """[(object hexes, their lit hexes' sides 0/1)] for one to three objects."""
    of, pts = _sides()
    out = []
    for S, _, _ in _rings()[0]:
        want = np.zeros(len(pts), np.float32)
        for h in S:
            for x in neighbours(h):
                if x not in S:
                    want[of[x]] = 1
        out.append((S, want))
    return out, np.array([w for _, w in out])


def find_rimmed(rim):
    """The hexes objects stand on, by the bright rims of the hexes round them. () when there is none."""
    of, _ = _sides()
    lit = (rim >= 0.5).astype(np.float32)
    if lit.sum() < 6:
        return ()
    sets, want = _rim_sets()
    # units cover sides of a lit hex, so a missing side costs less than one no object explains
    cost = 0.6 * (want * (1 - lit)).sum(axis=1) + ((1 - want) * lit).sum(axis=1) + 4.0 * np.array([len(S) for S, _ in sets])
    k = int(np.argmin(cost))
    S = sets[k][0]
    if ((1 - want[k]) * lit).sum() > 0.25 * lit.sum():                  # lines all over: the grid drawn in a drag
        return ()
    for h in S:
        ring = sorted({i for x in neighbours(h) if x not in S for i in of[x]})
        if lit[ring].mean() < RIM_SHARE:
            return ()
    return tuple(sorted(S))


def tints(floor, base):
    """Per hex: how much of the full colouring its floor shows (0 none, 1 full), 0 when it changed another way."""
    full = np.stack([k * base[:, i] + a for i, (k, a) in enumerate(BLEND)], axis=1) - base
    change = floor - base
    n = (full ** 2).sum(axis=1)
    t = (change * full).sum(axis=1) / np.maximum(n, 1)
    off = np.sqrt(((change - t[:, None] * full) ** 2).sum(axis=1))
    return np.where((off > 0.45 * np.sqrt(n)) | (n < 400), 0, np.clip(t, 0, 1.2))


@lru_cache(maxsize=1)
def _rings():
    """[(object hexes, coloured 0/1 per hex, counted 0/1 per hex)] for one to three objects."""
    at = {h: i for i, h in enumerate(ALL_HEXES)}
    out = []
    for n in (1, 2, 3):
        for S in itertools.combinations(ALL_HEXES, n):
            want, count = np.zeros(28), np.ones(28)
            for h in S:
                want[[at[x] for x in neighbours(h)]] = 1
            for h in S:
                want[at[h]], count[at[h]] = 0, 0        # its own hex holds the object: not judged
            out.append((S, want, count))
    return out, np.array([w for _, w, _ in out]), np.array([c for _, _, c in out])


def find_objects(floor, base):
    """The hexes objects stand on, by the coloured hexes round them. () when there is none."""
    t = tints(floor, base)
    if (t >= TINT_MIN).sum() < 3:
        return ()
    rings, want, count = _rings()
    # every object costs as much as one and a half unexplained hexes: no object is made up for a stray one
    cost = (((t - want) ** 2) * count).sum(axis=1) + 1.5 * np.array([len(S) for S, _, _ in rings])
    S = rings[int(np.argmin(cost))][0]
    at = {h: i for i, h in enumerate(ALL_HEXES)}
    for h in S:
        ring = [t[at[x]] for x in neighbours(h) if x not in S]
        # at most one of an object's hexes may read uncoloured (a tactician, an orb), and its own hex is not coloured
        if len(ring) < 2 or sum(v < TINT_MIN for v in ring) > (1 if len(ring) >= 4 else 0) or t[at[h]] >= TINT_MIN:
            return ()
    return tuple(sorted(S))


def object_moved(floor, base, others, old, new):
    """After a drag: do the coloured hexes fit an object on `new` better than on `old`? (others: the objects not
    dragged.) A comparison of two places holds under the splash the game draws over newly coloured hexes, which hides
    the ring from find_objects for ~2 s (video tw2959830356 1:39.7, (1,3) -> (2,2): right on every frame)."""
    full = np.stack([k * base[:, i] + a for i, (k, a) in enumerate(BLEND)], axis=1) - base
    t = np.clip(((floor - base) * full).sum(axis=1) / np.maximum((full ** 2).sum(axis=1), 1), 0, 1)

    def cost(at):
        S = {*others, at}
        ring = {x for h in S for x in neighbours(h)}
        return sum((t[i] - (h in ring)) ** 2 for i, h in enumerate(ALL_HEXES) if h not in S)
    return cost(new) + 1.0 < cost(old)


def rim_moved(rim, others, old, new):
    """object_moved, by the bright rims."""
    of, pts = _sides()
    lit = rim >= 0.5

    def cost(at):
        S = {*others, at}
        want = np.zeros(len(pts), bool)
        for h in S:
            for x in neighbours(h):
                if x not in S:
                    want[of[x]] = True
        return int((want != lit).sum())
    return cost(new) + 4 < cost(old)


def find_glow(glow, base, n=1):
    """The n hexes with a spotlight floor: the edge band turned blue."""
    d = glow - base
    order = [i for i in np.argsort(-d)[:n] if d[i] >= GLOW_MIN]
    return tuple(sorted(ALL_HEXES[i] for i in order))


# -- what can be there: the game's texts ----------------------------------------------------------------------------

PLACE_WORDS = [(r'bottom[- ]right corner', (0, 6)), (r'bottom[- ]left corner', (0, 0)),
               (r'center of the front row', (3, 3))]


@dataclass(frozen=True)
class Source:
    kind: str            # 'hex' (gives something to the unit in it) or 'object' (stands on a hex, no health bar)
    name: str            # the trait or augment
    noun: str            # the game's word: "spotlight hex", "instrument"
    text: str            # the game's own text
    n: int = 1           # how many the data says ('hex')
    at: tuple = None     # its hex, when the text itself says where


def _trait_source(name, count):
    from tft_player.gamedata import load
    t = next((t for t in load().traits if t['name'] == name), None)
    if t is None or count < max(1, min([n for n, _ in t['effects']] or [1])):
        return None
    m = re.search(r'\bgain placeable (\w+?)s\b', t['desc'], re.I)
    if m:
        return Source('object', name, m[1].lower(), t['desc'])
    m = re.search(r'\bgain an? ((?:[\w-]+ )?hex)\b', t['desc'], re.I)
    if m:
        steps = {n for n, _ in t['effects'] if n <= count}
        curve = [v for k, v in (t.get('curveTable') or {}).get('NumHexes') or [] if k <= len(steps)]
        return Source('hex', name, m[1].lower(), t['desc'], n=max(1, int(curve[-1])) if curve else 1)
    return None


def sources(traits, augments):
    """The special hexes and objects the fielded traits ({name: count}) and held augments put on the board."""
    from tft_player.gamedata import load
    out = [s for s in (_trait_source(n, c) for n, c in sorted(traits.items())) if s]
    held = [str(a).split(' (')[0].strip() for a in augments or ()]
    if not held:
        return out
    cards = {a['name']: a['desc'] for a in load().augments}
    for a in held:
        desc = cards.get(a) or ''
        m = re.search(r'\bgain (\d+) additional ([\w ]+?) hexes', desc, re.I)
        if m:
            out = [Source(s.kind, s.name, s.noun, s.text, s.n + int(m[1]))
                   if s.kind == 'hex' and s.name.lower() == m[2].lower() else s for s in out]
            continue
        at = next((h for w, h in PLACE_WORDS if re.search(w, desc, re.I)), None)
        if at:
            out.append(Source('hex', a, 'hex', desc, at=at))
    return out


@dataclass
class Thing:
    """One of them, located."""
    id: str
    source: Source
    hex: tuple
    stage: str = None

    @property
    def holds(self):
        """An object fills its hex; a special hex is there to stand in."""
        return self.source.kind == 'object'

    def __repr__(self):
        return f'{self.source.name} {self.source.noun} {self.id}'


class BoardThings:
    """The located things of this game. see() is called with planning frames at home."""

    def __init__(self):
        self.base = deque(maxlen=BASE_READS)      # reads of the plain floor
        self.reads = deque(maxlen=READS)
        self.sources, self.things, self.votes = [], [], {}
        self.at, self.based, self.ids = 0.0, 0.0, itertools.count(1)

    def by_place(self):
        """A unit's hex matters now: something is located, or a special hex is in play."""
        return bool(self.things) or any(s.kind == 'hex' for s in self.sources)

    def held(self):
        return {t.hex: t for t in self.things if t.holds}

    def expect(self, src):
        """The sources in play now; what a source no longer in play had put down is gone."""
        if src != self.sources:
            self.sources = src
            self.reads.clear()
            names = {s.name for s in src}
            self.things = [t for t in self.things if t.source.name in names]
            for t in self.things:
                t.source = next(s for s in src if s.name == t.source.name)
        for s in src:
            if s.at and not any(t.source == s for t in self.things):
                self.things.append(Thing(f'x{next(self.ids)}', s, s.at))

    def see(self, frame, stage, now=None):
        """One planning frame, no drag under way. -> a text when something was found, moved or gone, else None."""
        now = time.time() if now is None else now
        seek = [s for s in self.sources if s.at is None]
        open_ = any(not any(t.source.name == s.name for t in self.things) for s in seek)
        if now - self.at < (READ_S if open_ else 1.0 if seek else 5.0) or not seek and len(self.base) == BASE_READS:
            return None
        self.at = now
        if (home_similarity(frame) or 0) < HOME_MIN:
            return None
        got = (*measure(frame), rims(frame) if any(s.kind == 'object' for s in seek) else None)
        n = len(self.base)
        same = 28 if n < 3 else int((np.abs(got[0] - np.median([b[0] for b in self.base], axis=0)).max(axis=1) < 12).sum())
        # the plain floor is learned as long as nothing is located, also with a source in play: Beach Pop's data gives no
        # first step (0), so one Taric at 1-2 already counts as one. A floor with hexes changed is not taken
        if n < BASE_READS and now - self.based >= 5.0 and same >= 24 \
                and not any(t.source.at is None for t in self.things):
            self.base.append(got)
            self.based = now
        if not seek:
            return None
        self.reads.append(got)
        if len(self.reads) < READS:
            return None
        floor_ok = n >= 3 and same >= 7         # (under 7: another arena, a cover, the grid drawn during a drag)
        base = [np.median([b[i] for b in self.base], axis=0) for i in (0, 1)] if floor_ok else None
        read = [np.median([r[i] for r in self.reads], axis=0) for i in (0, 1)]
        said, rings = [], set()
        for s in sorted(seek, key=lambda s: s.kind != 'object'):
            old = [t for t in self.things if t.source.name == s.name]
            rimmed = tinted = ()
            if s.kind == 'object':
                rimmed = find_rimmed(np.median([r[2] for r in self.reads], axis=0))
                tinted = find_objects(read[0], base[0]) if floor_ok else ()
            if rimmed and len(rimmed) >= len(tinted):
                hexes = rimmed
                rings = {x for h in {*hexes, *(t.hex for t in old)} for x in neighbours(h)}
            elif not floor_ok:
                continue                       # (a floor's colour is judged only against its own earlier one)
            elif s.kind == 'object':
                hexes = tinted
                # a known object whose own coloured hexes are still there stands where it was: one of its hexes is
                # covered (184202 4-6: the second object came while a unit under the cursor hid a hex of the first)
                full = {ALL_HEXES[i] for i in np.flatnonzero(tints(read[0], base[0]) >= TINT_MIN)}
                full -= {x for h in hexes for x in neighbours(h)}
                hexes = tuple(sorted({*hexes, *(t.hex for t in old if len(full & set(neighbours(t.hex))) >= 2)}))
                rings = {x for h in {*hexes, *(t.hex for t in old)} for x in neighbours(h)}
            else:
                glow = read[1].copy()          # (a coloured hex round an object has a blue edge too)
                glow[[i for i, h in enumerate(ALL_HEXES) if h in rings]] = 0
                hexes = find_glow(glow, base[1], s.n)
            if {t.hex for t in old} == set(hexes):
                self.votes.pop(s.name, None)
                continue
            # another answer than the one known holds only when it repeats: a unit under the cursor or a tactician
            # covers a hex for a moment. Fewer than known (one covered, or gone) takes far longer to believe
            was, k = self.votes.get(s.name, (None, 0))
            k = k + 1 if was == hexes else 1
            self.votes[s.name] = (hexes, k)
            if len(hexes) < len(old) and (s.kind == 'hex' or k < 20) or k < 3:
                continue
            self.votes.pop(s.name, None)
            left = [t for t in old if t.hex not in hexes]
            for h in [h for h in hexes if h not in {t.hex for t in old}]:
                t = left.pop(0) if left else None
                if t is None:
                    t = Thing(f'x{next(self.ids)}', s, h)
                    self.things.append(t)
                t.hex, t.stage = h, stage
                said.append(f'{t} is at {h}')
            for t in left:
                self.things.remove(t)
                said.append(f'{t} is not on the board any more')
        return '; '.join(said) or None


def lines(roster, movable=True):
    """The state's lines on them: what, where, who stands there or next to it, and how to move an object."""
    bt = getattr(roster, 'things', None)
    if bt is None or not bt.sources:
        return []

    def who(h):
        u = roster.at(('board', *h))
        t = bt.held().get(h)
        return f'{u.name or "?"} (unit {u.id})' if u is not None else repr(t) if t is not None else 'empty'
    out = []
    for s in bt.sources:
        mine = [t for t in bt.things if t.source.name == s.name]
        if s.kind == 'hex':
            where = '; '.join(f'hex {t.hex}: {who(t.hex)}' for t in mine) or 'its hex is not read yet'
            out.append(f'- {s.name}: {where}. Game text: {s.text}')
        elif mine:
            out += [f'- {t} stands on hex {t.hex} (it is no unit and uses no team slot). Adjacent hexes: '
                    + ', '.join(f'{h} {who(h)}' for h in neighbours(t.hex)) + '.' for t in mine]
            out.append(f'  {s.name}, game text: {s.text}')
            if movable:
                out.append(f'  To move one: {{"object": "{mine[0].id}", "hex": [row, col]}} as an entry of "board", onto '
                           f'a hex with no unit left on it. A unit cannot be sent to a hex one stands on unless '
                           f'the same plan moves it away.')
    return ['Special hexes and objects on the board:'] + out if out else []
