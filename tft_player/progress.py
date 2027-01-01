"""Progress the game draws by itself, without a hover (Set 19):

- the UNLOCK CARDS above the shop's right end: a champion still locked, his portrait with a padlock, his name and how far
  his condition is ("Earn 15/25 interest while fielding Xayah", "6/9 non-unique traits active, 9/9 Level"). Up to three,
  one above the other.

Only the numbers are taken from the screen. A card's sentence is the champion's own condition in the game data with the
count put in, and a count is taken only when its goal is a number of that condition: a misread digit fits none, and the
client's language does not matter."""
from __future__ import annotations

import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from tft_player.trait_controls import _box

REF = Path(__file__).resolve().parents[1] / 'data' / 'unlock-card.npz'
# 1080p px, centred like the board and the shop
LOCK, CARD_STEP, CARDS = (1276, 768), 118, 3            # the lowest card's padlock; the next one's is this much higher
NAME = (-66, 45, 28, 70)                                # the champion's name under the portrait, from the padlock
TEXT = (32, -13, 314, 70)                               # the condition's lines, right of it


@lru_cache(maxsize=1)
def _lock():
    return np.load(REF)['padlock']


@lru_cache(maxsize=1)
def unlocks():
    """{champion: (level or None, condition text)} of the set's champions that must be unlocked."""
    from tft_player.catalog import CATALOG
    out = {}
    for name in CATALOG.units:
        need = (CATALOG.champion_raw(name) or {}).get('unlock')
        if need:
            out[name] = (need.get('levelRequired'), need['conditions'].rstrip('.'))
    return out


# ---- unlock cards ------------------------------------------------------------------------------------------------------
def find_cards(frame):
    """The padlocks' places (1080p) of the cards on the frame, lowest first (~0.3 ms: fixed places)."""
    ref, out = _lock(), []
    r = ref.shape[0] // 2
    for i in range(CARDS):
        x, y = LOCK[0], LOCK[1] - i * CARD_STEP
        x0, y0, x1, y1 = _box(frame, (x - r - 3, y - r - 3, x + r + 4, y + r + 4), True)
        g = cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (2 * r + 7, 2 * r + 7), interpolation=cv2.INTER_AREA)
        if cv2.minMaxLoc(cv2.matchTemplate(g, ref, cv2.TM_CCOEFF_NORMED))[1] < 0.7:
            break
        out.append((x, y))
    return out


def _lines(frame, box):
    """The boxes of the bright text lines inside a dark box (frame px)."""
    x0, y0, x1, y1 = box
    s = frame.shape[0] / 1080
    rows = (frame[y0:y1, x0:x1].min(axis=2) > 150).sum(axis=1) > 2
    edge = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    return [(x0, max(0, y0 + int(a) - round(3 * s)), x1, y0 + int(b) + round(3 * s))
            for a, b in zip(edge[::2], edge[1::2]) if 8 * s <= b - a <= 24 * s]


def counts(text):
    """'42,924/60,000' -> [(42924, 60000)]"""
    num = lambda t: int(re.sub(r'\D', '', t))
    return [(num(a), num(b)) for a, b in re.findall(r'(\d[\d,.]*)\s*/\s*(\d[\d,.]*)', text or '')]


LEVEL_WORD = r'\s*(?:Lev|级|級|等)'


def level_count(line, level):
    """'5/7 Level' -> 5. The slash is often read as a 1: '717 Level' is 7/7."""
    m = level and re.search(r'(\d{1,2})\s*[/1]\s*(\d{1,2})' + LEVEL_WORD, line or '')
    return int(m[1]) if m and int(m[2]) == level else None


def progress_text(name, lines):
    """The champion's condition with the counts of the card's lines put in, or None: no count, or one whose goal is no
    number of the condition."""
    level, text = unlocks()[name]
    at_level, found = None, False
    for line in lines:
        if re.search(r'\d' + LEVEL_WORD, line or ''):          # the level is told apart by its word: Smeech needs 9 traits at level 9
            at_level = level_count(line, level)
            continue
        for n, goal in counts(line):
            spot = re.search(rf'(?<![\d/+-]){goal}(?![\d/+-])', text)
            if not spot:
                return None
            text, found = f'{text[:spot.start()]}{n}/{goal}{text[spot.end():]}', True
    if not found and at_level is None:
        return None
    return text + (f'; level {at_level}/{level}' if at_level is not None else f'; level {level}' if level else '')


def read_cards(frame, reader, places=None):
    """{champion: his condition with its counts} of the cards on the frame; a card not read for sure is left out."""
    from tft_player.screen import match_name
    out = {}
    short = {}                                                 # the two Akalis have one name on the card
    for n in unlocks():
        short.setdefault(n.split(' (')[0], []).append(n)
    for x, y in find_cards(frame) if places is None else places:
        at = lambda b: _box(frame, (x + b[0], y + b[1], x + b[2], y + b[3]), True)
        boxes = [at(NAME)] + _lines(frame, at(TEXT))
        for b in boxes:
            reader._cache.pop(b, None)
        name, *lines = reader._texts(frame, boxes, None)
        name = match_name(name or '', list(short), cutoff=0.8)
        fits = [(n, t) for n in short.get(name, ()) if (t := progress_text(n, lines))]
        if len(fits) == 1:
            out.update(fits)
    return out


# ---- the player's side -------------------------------------------------------------------------------------------------
class Progress:
    def __init__(self, player):
        self.p = player
        self._look = 0.0
        self._cards = None           # the cards' picture when they were last read
        self._read = {}              # the last read of the cards on screen
        self._tries = 0
        self._busy = False

    def look(self, frame, scr):
        """Twice a second, with the shop on screen."""
        if time.time() - self._look < 0.5:
            return
        self._look = time.time()
        self.cards(frame, scr)

    def cards(self, frame, scr):
        """New cards are read in a thread with a reader of its own: the loop never waits for the words."""
        places = find_cards(frame)
        if not places:
            self._cards, self._read, self._tries = None, {}, 0
            return
        x0, y0, x1, y1 = _box(frame, (places[0][0] - 66, places[-1][1] - 13, places[0][0] + 314, places[0][1] + 70), True)
        # the bright pixels only (words, portrait): the panel is see-through, the board moves behind it
        look = (len(places), frame[y0:y1:2, x0:x1:2].min(axis=2) > 150)
        old = self._cards
        if old and old[0] == look[0] and old[1].shape == look[1].shape and (old[1] != look[1]).mean() < 0.004:
            return
        if old:
            self._tries = 0                                  # another picture
        if self._busy or getattr(self.p, '_enc_busy', False):
            return
        self._cards, self._busy, self.p._enc_busy = look, True, True
        crop, stage = frame.copy(), scr.stage

        def run():
            try:
                from tft_player.screen import ScreenReader
                if not hasattr(self.p, '_enc_reader'):
                    self.p._enc_reader = ScreenReader()      # its own: OCR runs in this thread
                got = read_cards(crop, self.p._enc_reader, places)
                self.p.log(ev='unlock_cards', stage=stage, cards=len(places), read=got)
                for name, text in got.items():
                    if self._read.get(name) == text:          # two looks at the card gave the same
                        self.p.roster.unlock_progress[name] = (text, stage)
                self._tries += 1
                if self._tries < 4 and (len(got) < len(places) or got != self._read):
                    self._cards = None                       # looked at once more while it is up
                self._read = got
            except Exception as e:
                self.p.log(ev='unlock_cards', stage=stage, error=repr(e))
            finally:
                self._busy = self.p._enc_busy = False
        threading.Thread(target=run, daemon=True).start()
