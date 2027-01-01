"""Bench slots, and the choice screen a bench container opens.

Every bench slot is one of:

    unit          a green health bar stands over it (board.occupancy)
    empty         the bare stone tile: matches this slot's empty reference
    interactable  a container (anvil: component, completed item, artifact ...) - it occupies the slot;
                  it is opened by selling it and then offers a choice
    unknown       something is there that is neither (a unit whose bar is not visible, a loot orb,
                  our tactician, an effect): occupied, never a free slot
    obscured      a tooltip or panel covers the tile: nothing can be said about it

Only `empty` is a free slot (a move or a buy can land there).

Empty references are taken in each game from that game's own bench: the arena sets the tiles and it
changes from game to game, so none are stored (learn_empty, called by the player). A slot is empty
when, after a median blur (thin overlays: drag outlines) and a tint correction, under 7% of its
tile differs from the reference; recorded empties score 0.00-0.07, units and containers 0.10-0.82; and nothing
small stands on it (object_on: one Set 19 meep is 1-3% of the tile).
A slot without a reference yet is never 'empty'.
Containers are matched against exemplars cut at several slots (the perspective changes along the
bench: one slot-1 template scored a slot-7 anvil 0.60, the multi-slot exemplars 0.90), kept as
fingerprints (prints.py): each window of the slot where an exemplar can sit is compared with them.
Recorded containers score >= 0.93, everything else <= 0.80 (experiments/README.md section 6).

The choice screen replaces the shop with a row of option cards (brown-olive on the panel's dark
teal); choice_cards() finds them left to right, so the model can answer with an option index and the
executor clicks that card.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tft_player import prints
from tft_player.board import BENCH

OBJECTS = Path(__file__).resolve().parent.parent / 'data' / 'bench-objects'      # exemplar pictures (development)
OBJECT_PRINTS = OBJECTS.parent / 'bench-fingerprints.npz'                         # their fingerprints (the release)
CONTAINER = 0.87        # best window's fingerprint match for a container (recorded: containers >= 0.93, others <= 0.80)
EXEMPLAR = (35, 45)     # exemplar size (w, h) at half scale: 70x90 at 1080p
GRID = (12, 16)         # its sample: columns, rows
EMPTY = 0.07            # share of the tile differing from the empty reference (empties 0.00-0.07)
OBJECT = 0.5            # share of a 17 px square that differs in detail: something stands on the tile (object_on)
SHIFT = 15.0            # and the tile's colour close to the reference's (empties <= 13)
OBSCURED = 0.35         # share of near-black pixels: a tooltip / panel over the tile
_templates = None
_empty = None
_fine = {}              # the empty references with their small detail kept (object_on)
CROP_Y = (690, 805)     # 1080p rows of a bench slot crop; columns are the slot centre -52..+53


def _sample(img):
    return prints.sample(cv2.resize(img, GRID, interpolation=cv2.INTER_AREA))


def templates():
    """(classes, fingerprint matrix) of the container exemplars: the shipped fingerprints and the pictures in
    data/bench-objects ('<class>.png', '<class>__s<slot>.png')."""
    global _templates
    if _templates is None:
        names, fps = [], []
        if OBJECT_PRINTS.exists():
            z = np.load(OBJECT_PRINTS)
            names += [str(n) for n in z['names']]
            fps += list(z['vecs'])
        for p in sorted(OBJECTS.glob('*.png')):
            t = cv2.imread(str(p))
            names.append(p.stem.split('__')[0])
            fps.append(prints.fingerprint(_sample(cv2.resize(t, EXEMPLAR, interpolation=cv2.INTER_AREA))))
        _templates = (names, np.stack(fps).astype(np.float32) if fps else np.zeros((0, 256), np.float32))
    return _templates


def save_fingerprints(path=OBJECT_PRINTS):
    """The exemplar pictures as fingerprints only: the release's data/bench-fingerprints.npz."""
    names, fps = templates()
    np.savez_compressed(path, names=np.array(names), vecs=fps)
    return len(names)


def learn_empty(frame, slots):
    """Each slot's empty picture from this game's own bench (the arena sets the tiles)."""
    fr = _bench_band(frame)
    refs = empty_refs()
    for i in slots:
        crop = slot_crop(fr, i)
        refs[i], _fine[i] = (cv2.medianBlur(crop, n).astype(np.float32) for n in (11, 5))
    _memo.clear()


def fineness(crop):
    """How much fine detail a slot's tile shows (mean absolute Laplacian of its grey picture, per brightness)."""
    grey = cv2.cvtColor(crop[40:], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return 100 * float(np.abs(cv2.Laplacian(grey, cv2.CV_32F)).mean() / max(grey.mean(), 1.0))


def loaded_since(then, crops):
    """The arena's textures have loaded since the pictures `then` were taken. A game opens on blurred ones for some
    seconds; they turn sharp on every free tile at once (1.05-2.3 times the detail). then, crops: {slot: crop} of the
    slots that look free, taken at the two times. One object or unit arriving changes one tile, not all of them."""
    ratio = [fineness(crops[i]) / max(fineness(then[i]), 0.1) for i in crops if i in then]
    return len(ratio) >= 2 and min(ratio) >= 0.97 and max(ratio) <= 3.5 and float(np.median(ratio)) >= 1.12


def forget_empty():
    """A new game: its arena may differ, so the last game's empty pictures go."""
    empty_refs().clear()
    _memo.clear()


def empty_refs():
    global _empty
    if _empty is None:
        _empty = {}
    return _empty


def _at_1080(frame):
    """RGB frame of any size -> BGR at 1080 lines (the templates' scale)."""
    h, w = frame.shape[:2]
    bgr = frame[..., ::-1]
    if h == 1080:
        return np.ascontiguousarray(bgr)
    return cv2.resize(np.ascontiguousarray(bgr), (round(w * 1080 / h), 1080), interpolation=cv2.INTER_AREA)


def slot_crop(fr, i):
    """BGR 1080p frame -> the crop of bench slot i (115 x 105)."""
    w = fr.shape[1]
    cx = round(w / 2 + (BENCH[i][0] - 960))
    return np.ascontiguousarray(fr[CROP_Y[0]:CROP_Y[1], cx - 52:cx + 53])


def occupied_share(crop, i):
    """Share of slot i's tile that differs from its empty reference (None: no reference)."""
    ref = empty_refs().get(i)
    if ref is None or crop.shape[:2] != ref.shape[:2]:
        return None
    a = cv2.medianBlur(crop, 11).astype(np.float32)
    a = a - a[40:].mean(axis=(0, 1)) + ref[40:].mean(axis=(0, 1))       # tint (lighting, effects)
    diff = np.abs(a - ref).mean(axis=2) > 30
    return float(diff[40:, 15:90].mean())


def colour_shift(crop, i):
    """How far the tile's mean colour is from the empty reference's (max over channels). Real
    empty bench tiles: <= 13; a card, panel or another arena's ground over the slot: 17-140 (the
    tint correction alone let a dark augment card over slot 3 at run27 3-2 pass as empty)."""
    ref = empty_refs().get(i)
    if ref is None:
        return None
    return float(np.abs(crop[40:].astype(np.float32).mean(axis=(0, 1)) - ref[40:].mean(axis=(0, 1))).max())


def _detail(crop, i, then=None):
    """(the tile's fine picture, its empty reference's): the middle of the tile (a hex or selection frame lights its
    rim), brightness matched, smooth light (a glow, a lit hex beside it) taken out. None without a reference.
    then: a crop of the bare tile to compare with instead."""
    ref = cv2.medianBlur(then, 5).astype(np.float32) if then is not None else _fine.get(i) if i in empty_refs() else None
    if ref is None or crop.shape != ref.shape:
        return None
    a, r = cv2.medianBlur(crop, 5)[44:].astype(np.float32), ref[44:]
    a = a * float(np.clip(r.mean() / max(a.mean(), 1.0), 0.4, 3.0))
    return tuple((x - cv2.GaussianBlur(x, (0, 0), 8))[16:, 26:80] for x in (a, r))


def object_on(crop, i, then=None):
    """Something with edges of its own stands on the tile, however small: one meep covers 1-3% of it. Recorded: bare
    tiles 0.00-0.25 (0.84 under the debris of a sell), meeps 0.74 and up, anvils and units 0.91 and up. Against a
    blurred picture of the tile (then) it holds too: bare 0.00-0.06, anvils 0.91 and up."""
    d = _detail(crop, i, then)
    if d is None:
        return False
    changed = (np.abs(d[0] - d[1]).max(axis=2) > 18).astype(np.float32)
    return float(cv2.boxFilter(changed, -1, (17, 17)).max()) >= OBJECT


def tile_visible(crop, i, match=0.5):
    """The tile's own texture can be made out: bare, in other light than its reference's (a dimmed arena, a glow), not
    covered by a card or panel, which hides the texture."""
    d = _detail(crop, i)
    if d is None or object_on(crop, i) or occupied_share(crop, i) >= EMPTY:
        return False
    a, r = (x.mean(axis=2).ravel() - x.mean() for x in d)
    return float(a @ r / (np.linalg.norm(a) * np.linalg.norm(r) + 1e-6)) >= match


def refresh_empty(frame, slots, bars):
    """Update a known home tile only where its texture is still visible."""
    if not slots:
        return []
    seen = classify(frame, bars)
    band = _bench_band(frame)
    learned = [i for i in slots if not bars[i] and seen[i]['kind'] in ('empty', 'unknown')
               and tile_visible(slot_crop(band, i), i)]
    if learned:
        learn_empty(frame, learned)
    return learned


def landing_candidates(before, after):
    """Slots positively empty before a buy and occupied after it. Never rank pixel
    changes: an existing unit, anvil or an unreferenced tile cannot be a landing."""
    a, b = _bench_band(before), _bench_band(after)
    out = []
    for i in range(9):
        c0, c1 = slot_crop(a, i), slot_crop(b, i)
        v0, v1 = occupied_share(c0, i), occupied_share(c1, i)
        shift = colour_shift(c0, i)
        if v0 is None or v1 is None or shift is None:
            continue
        if v0 <= EMPTY and shift <= SHIFT and v1 >= 0.20:
            # An arriving container is not the champion we just bought.
            if container_match(c1)[1] < CONTAINER:
                out.append(i)
    return out


def container_match(crop):
    """(class, score) of the best container exemplar: every window of the slot (half size, 2 px apart) where an
    exemplar fits, as fingerprints, against the exemplars' fingerprints (~4 ms). Every offset (5e06ebf) was 3.7x
    the windows and was removed after game 55: 171.8 s of slow ticks in container matching, three anvils seen."""
    names, T = templates()
    c = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA)
    w, h = EXEMPLAR
    if not names or c.shape[0] < h or c.shape[1] < w:
        return None, -1.0
    W = np.stack([_sample(c[y:y + h, x:x + w]) for y in range(0, c.shape[0] - h + 1, 2)
                  for x in range(0, c.shape[1] - w + 1, 2)])
    F = W @ prints.matrix(T.shape[1], W.shape[1]).T
    S = (F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)) @ T.T
    j = int(S.max(axis=0).argmax())
    return names[j], float(S[:, j].max())


_memo: dict = {}


def _sig(crop):
    return cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA).astype(np.int16) // 6


def _bench_band(frame):
    """The bench rows of the frame only, as BGR at 1080p scale, padded to the full 1080p width so
    slot_crop() can use frame coordinates (resizing the whole frame took most of the time)."""
    h, w = frame.shape[:2]
    s = h / 1080
    W = round(w / s)
    y0, y1 = int(CROP_Y[0] * s), int(np.ceil(CROP_Y[1] * s)) + 1
    band = np.ascontiguousarray(frame[y0:y1, :, ::-1])
    band = cv2.resize(band, (W, round((y1 - y0) / s)), interpolation=cv2.INTER_AREA) if s != 1 else band
    off = round(y0 / s)
    fr = np.zeros((CROP_Y[1] + 2, W, 3), np.uint8)
    n = min(band.shape[0], fr.shape[0] - off)
    fr[off:off + n] = band[:n]
    return fr


def classify(frame, bench_bars):
    """-> 9 entries: {'kind': 'unit' | 'empty' | 'interactable' | 'unknown' | 'obscured',
    'cls': container class or None, 'conf': container score, 'occ': occupied share}."""
    fr = _bench_band(frame)
    out = []
    for i in range(len(BENCH)):
        if bench_bars[i]:
            out.append({'kind': 'unit', 'cls': None, 'conf': 1.0, 'occ': None})
            continue
        crop = slot_crop(fr, i)
        sig = _sig(crop)
        old = _memo.get(i)
        if old is not None and old[0].shape == sig.shape and np.abs(old[0] - sig).max() <= 1:
            out.append(dict(old[1]))                 # the same pixels as last time: the same answer
            continue
        occ = occupied_share(crop, i)
        shift = colour_shift(crop, i)
        bare = occ is not None and occ < EMPTY and shift is not None and not object_on(crop, i) \
            and (shift <= SHIFT or tile_visible(crop, i, 0.8))
        dark = float((crop[40:].max(axis=2) < 40).mean())
        cls, conf = (None, 0.0) if bare else container_match(crop)
        if conf >= CONTAINER:
            kind = 'interactable'
        elif dark >= OBSCURED:
            kind = 'obscured'
        elif bare:
            kind = 'empty'
        else:
            kind = 'unknown'
        res = {'kind': kind, 'cls': cls if kind == 'interactable' else None,
               'conf': round(conf, 2), 'occ': None if occ is None else round(occ, 3),
               'best': cls}            # the nearest container exemplar, whatever the kind
        _memo[i] = (sig, res)
        out.append(res)
    return out


def choice_cards(frame, fallback=True):
    """The option cards of an open choice screen: the usual strip first; if that finds nothing, the
    upper part of the cards alone - the MetaTFT companion's stat popups ("Avg Place / Popular With")
    cover the cards' lower half (run 20261006-221257 6-2: a 5-card anvil screen went unseen, the
    model was never asked and the game picked on timeout). The click point stays on the visible part.
    fallback=False when a champion shop is readable: the upper strip alone then took shop card art
    for two cards when the normal card region is empty."""
    cards = _choice_cards(frame, 930, 1050, 990)
    return cards or (_choice_cards(frame, 956, 976, 965) if fallback else [])


CHOICE_MID, CHOICE_PITCH = 960, 241     # 1080p: the row's middle and the step between two cards (Set 19; Set 18: 962, 265)


def choice_row(frame):
    """The centres (1080p x) of an open choice row's cards, left to right, or [] when the shop's place holds no such
    row. The row is always centred: a card or a gap at its middle tells an odd count from an even one, and each pair
    outward counts when either side shows a card (a panel can cover one side). Looked at beside the icon, above the
    name: pop-ups over the cards' lower half do not reach it."""
    h, w = frame.shape[:2]
    s = h / 1080

    def share(x0, x1, test):
        a, b = round(w / 2 + (x0 - 960) * s), round(w / 2 + (x1 - 960) * s)
        part = frame[round(922 * s):round(950 * s), max(0, a):min(w, b)].astype(np.int16)
        return float(test(part[..., 0], part[..., 1], part[..., 2]).mean()) if part.size else 0.0
    brown = lambda r, g, b: (r > 25) & (r > b + 8) & (g > b + 4) & (r < 170)
    dark = lambda r, g, b: (r < 40) & (b >= r)
    card = lambda c: min(share(c - 88, c - 45, brown), share(c + 45, c + 88, brown)) > 0.6
    gap = lambda x: share(x - 8, x + 8, dark) > 0.5
    best = []
    for centres in ([CHOICE_MID], [CHOICE_MID - CHOICE_PITCH / 2, CHOICE_MID + CHOICE_PITCH / 2]):
        if not all(card(c) for c in centres):
            continue
        while len(centres) < 4:                    # (five cards fill the panel)
            left, right = centres[0] - CHOICE_PITCH, centres[-1] + CHOICE_PITCH
            if not ((card(left) and gap(left + CHOICE_PITCH / 2)) or (card(right) and gap(right - CHOICE_PITCH / 2))):
                break
            centres = [left, *centres, right]
        if len(centres) > 1 and not any(gap((a + b) / 2) for a, b in zip(centres, centres[1:])):
            continue
        best = max(best, centres, key=len)
    # (one card is no choice: the inner halves of an even row's middle two look like one when a panel covers the left ones)
    return best if len(best) > 1 else []


def card_lines(frame, c, y0=945, y1=1045, centred=False):
    """The boxes (frame pixels) of the lines of words on the choice card at c (1080p x), top to bottom, by pixels: letters
    are light and never red or gold (a panel's trim). centred: only lines that stand in the middle of the card - between
    two cards the halves of their words run into both edges."""
    h, w = frame.shape[:2]
    s = h / 1080
    x0, top = round(w / 2 + (c - 108 - 960) * s), round(y0 * s)
    part = frame[top:round(y1 * s), max(0, x0):round(w / 2 + (c + 108 - 960) * s)].astype(np.int16)
    x0 = max(0, x0)
    lit = (part[..., 2] > 130) & (part[..., 2] >= part[..., 0] - 50)
    on = np.append(lit.sum(axis=1) >= 2, False)
    out, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        elif not v and start is not None:
            xs = np.flatnonzero(lit[start:y].any(axis=0))
            a, b = xs[0], xs[-1] + 1
            ok = 8 * s <= y - start <= 34 * s and b - a >= 20 * s
            if ok and centred:
                ok = (abs((x0 + (a + b) / 2 - w / 2) / s + 960 - c) < 20 and b - a <= 206 * s
                      and np.diff(xs).max(initial=0) < 30 * s)
            if ok:
                out.append((max(0, round(x0 + a - 8 * s)), max(0, round(top + start - 5 * s)),
                            min(w, round(x0 + b + 8 * s)), min(h, round(top + y + 5 * s))))
            start = None
    return out


def text_row(frame):
    """The centres (1080p x) of a choice row whose cards have no known colour (a trait's own panel), or a card covered: from
    where its words stand on the row's grid. The row is centred: words on the middle, or on half a step, tell an odd count
    from an even one, and the furthest card with words the count (five at most: further out are the XP and reroll buttons)."""
    best = []
    for steps in ((0, 1, 2), (0.5, 1.5)):
        seen = [k for k in steps for side in ({k, -k}) if card_lines(frame, CHOICE_MID + side * CHOICE_PITCH, centred=True)]
        if len(seen) > len(best):
            best = seen
    n = round(2 * max(best)) + 1 if best else 0
    return [CHOICE_MID + (k - (n - 1) / 2) * CHOICE_PITCH for k in range(n)] if n > 1 else []


def choice_title_y(frame):
    """The y (1080p) of the title of a choice panel over the shop: a band of light letters on a dark panel, centred on
    the screen - or None. Its height differs per panel (Set 19: an anvil's at 846, the True Damage cash-out's at 860).
    Pixels only (0.2 ms); the caller reads the words there."""
    h, w = frame.shape[:2]
    s = h / 1080
    y0 = round(805 * s)
    part = frame[y0:round(876 * s), round(w / 2 - 70 * s):round(w / 2 + 70 * s)].max(axis=2)
    lit = (part > 130).mean(axis=1)
    on = (np.percentile(part, 30, axis=1) < 75) & (lit > 0.04) & (lit < 0.7)     # (letters fill up to half a line)
    best, start = None, None
    for y, v in enumerate(on):                    # (a band that runs out of the strip is the shop bar, no title)
        if v and start is None:
            start = y
        elif not v and start is not None:
            if 9 * s <= y - start <= 30 * s and (best is None or y - start > best[1] - best[0]):
                best = (start, y)
            start = None
    return None if best is None else round((y0 + (best[0] + best[1]) / 2) / s)


def _choice_cards(frame, y0, y1, click_y):
    """The option cards of an open choice screen, left to right, as 1080p reference
    points (centre anchor) to click - or [] when no choice screen is showing.
    The outer cards of a wide row (5 options) can be cut by a panel at the window's edge (run27
    3-2 and 7-1: our overlay covered 30-50 px of them, so the row was not recognised): an outer
    card only needs to be partly visible and in step with the others; its click point is where the
    row's spacing puts its centre."""
    h, fw = frame.shape[:2]
    s = h / 1080
    w = round(fw / s)
    strip = np.ascontiguousarray(frame[int(y0 * s):int(np.ceil(y1 * s))])
    band = (cv2.resize(strip, (w, y1 - y0), interpolation=cv2.INTER_AREA) if s != 1 else strip).astype(np.int16)
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    card = (r > 25) & (r > b + 12) & (g > b + 8)             # brown-olive card, not the dark teal panel
    on = card.mean(axis=0) > 0.35
    segs, start = [], None
    for x, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = x
        if not v and start is not None:
            if x - start > w * 0.05:
                segs.append((start, x))
            start = None
    if not 2 <= len(segs) <= 6:
        return []
    # a choice panel: equal, wide cards with narrow gaps of the dark teal panel between them
    widths = [b - a for a, b in segs]
    full = max(widths)
    if full < w * 0.1:
        return []
    whole = [abs(x - full) <= full * 0.12 for x in widths]
    if not all(whole[1:-1]) or sum(whole) < max(1, len(segs) - 2):
        return []
    for k in (0, len(segs) - 1):
        if not whole[k] and widths[k] < full * 0.35:
            return []
    for (a0, b0), (a1, b1) in zip(segs, segs[1:]):
        gap = band[:, b0:a1]
        if a1 - b0 > w * 0.05 or gap.size == 0:
            return []
        teal = (gap[..., 0] < 30) & (gap[..., 2] >= gap[..., 0])
        if teal.mean() < 0.5:
            return []
    centres = [(a + b) / 2 for a, b in segs]
    pitch = full + float(np.median([a1 - b0 for (_, b0), (a1, _) in zip(segs, segs[1:])]))
    # an outer card even a few px narrower is cut at its outer edge: place it by the spacing
    if len(segs) > 1 and widths[0] < full - 4:
        centres[0] = centres[1] - pitch
    if len(segs) > 1 and widths[-1] < full - 4:
        centres[-1] = centres[-2] + pitch
    return [(960 + c - w / 2, click_y) for c in centres]
