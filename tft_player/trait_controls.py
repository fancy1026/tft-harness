"""Traits with a control of their own on the screen, worked on the model's order (Set 19):

- the MIXER of a trait whose text says "Open the <...> Mixer to allocate Decibels" (Illbeats): a round button at the right
  end of the trait's row in the trait panel opens a panel with four sliders (Health, Attack Damage, Ability Power, Gold
  chance; 0-10 dB each), a counter "used/budget dB" and four presets (half the budget on each of two sliders);
- the RECORD of a trait whose text has an "A-Side" and a "B-Side" (True Damage): the record player left of the board
  shows its side by colour (A magenta, B blue) and its Bling "n / next reward" above it; the trait's tooltip carries the
  button "Flip to A-Side" / "Flip to B-Side".

Measured on players' videos (2026-12: to75KWppa9w, bfsTul1fy6E, hcp3yiJX-WM; UwIeKQlblSo, Kj0YyJISnzE, n74zLnvHrzE):
all sliders start at 0; the mix stays from round to round; the panel opens and closes on its button; a change needs no
confirming; one made in a fight says "Changes will be applied next round"; a slider is dragged; the flip button is grey in
a fight. While a control is being worked the player's loop does nothing else (tick()), because the panel
hides the left half of the board from every other reader."""
from __future__ import annotations

import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SLIDERS = ('health', 'ad', 'ap', 'gold')
WORDS = {'health': 'Health', 'ad': 'Attack Damage', 'ap': 'Ability Power', 'gold': 'Gold chance on kill'}
# percent by dB as the panel showed it to 2-3 champions in players' recordings of 2026-12-21..25 (at 4 it showed 1.5 times
# as much); Ability Power was never set there
SEEN = {'health': {5: 8, 6: 10, 7: 12, 10: 16}, 'ad': {4: 13, 5: 16, 6: 19, 9: 26}, 'gold': {2: 6, 3: 9, 5: 14, 6: 16, 10: 24}}
PRESETS = (('ad', 'health'), ('ad', 'gold'), ('ap', 'health'), ('ap', 'gold'))
TOP = 10                    # one slider's most (CT_Illbeats19 MaxRemixPerChannel)
REF = Path(__file__).resolve().parents[1] / 'data' / 'trait-controls.npz'

# 1080p px from the top-left corner of the panel's preset row (the anchor: its buttons carry icons, no words)
KNOB_X = (82, 199, 316, 432)
KNOB_Y = (-68, -97, -124, -149, -167, -186, -202, -215, -227, -238, -248)     # the knob's place at 0..10 dB
PCT = [(x - 71, -174, x - 29, -152) for x in KNOB_X]
COUNTER = (506, -41, 566, -15)
PRESET_X, PRESET_Y = (84, 220, 392, 528), 43
MIXER_AREA = (240, 300, 1100, 1078)        # where the preset row can be (it follows the trait's row)
BUTTON_AREA = (185, 250, 345, 790)
DISC, COUNT_TEXT = (513, 495, 30, 15), (440, 410, 575, 456)    # the record's disc (centre, half axes); its Bling count
TIP_BUTTON = (262, 300, 546, 1070)         # the tooltip's flip button spans this width, at some height


@lru_cache(maxsize=1)
def _refs():
    d = np.load(REF)
    return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _kinds():
    """{'mixer': trait, 'side': trait} read off the set's trait texts; empty in a set without them."""
    from tft_player.trait_text import _traits, trait_effects
    out = {}
    for name in _traits():
        text = trait_effects(name) or ''
        if re.search(r'\bMixer\b.*Decibels', text):
            out['mixer'] = name
        elif re.search(r'A-Side: ', text) and re.search(r'B-Side: ', text):
            out['side'] = name
    return out


def steps(trait):
    from tft_player.trait_text import _effects
    return sorted({n for n, _ in _effects(trait) if n > 1})


def budgets(trait):
    """{champions: decibels} from the trait's own level texts."""
    from tft_player.trait_text import _effects
    return {n: int(m[1]) for n, t in _effects(trait) if (m := re.search(r'(\d+) Decibels', t or ''))}


# ---- order -----------------------------------------------------------------------------------------------------------
def mixer_order(v):
    """The reply's "mixer" -> ({slider: dB}, None) or (None, why not)."""
    if not isinstance(v, dict):
        return None, '"mixer" must be {"health": n, "ad": n, "ap": n, "gold": n}'
    out = dict.fromkeys(SLIDERS, 0)
    for k, n in v.items():
        key = str(k).strip().lower()
        if key not in out:
            return None, f'"mixer" has no slider {k!r} (health, ad, ap, gold)'
        if isinstance(n, bool) or not isinstance(n, (int, float)) or n != int(n) or not 0 <= n <= TOP:
            return None, f'"mixer" {key}: {n!r} is not a whole number from 0 to {TOP}'
        out[key] = int(n)
    return out, None


def side_order(v):
    s = str(v).strip().upper()[:1]
    return (s, None) if s in ('A', 'B') else (None, '"side" must be "A" or "B"')


# ---- reading ---------------------------------------------------------------------------------------------------------
def _box(frame, b, centred=False):
    """A 1080p box -> its pixels on this frame. Left-anchored like the trait panel, or centred like the board."""
    h, w = frame.shape[:2]
    s = h / 1080
    dx = w / 2 - 960 * s if centred else 0
    return (max(0, round(b[0] * s + dx)), max(0, round(b[1] * s)), min(w, round(b[2] * s + dx)), min(h, round(b[3] * s)))


def _match(frame, area, ref, scale):
    """Best place of a gray reference (kept at `scale` of 1080p) in an area: (score, x, y in 1080p px)."""
    x0, y0, x1, y1 = _box(frame, area)
    s = frame.shape[0] / 1080
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (max(1, round((x1 - x0) / s * scale)), max(1, round((y1 - y0) / s * scale))),
                   interpolation=cv2.INTER_AREA)
    if g.shape[0] < ref.shape[0] or g.shape[1] < ref.shape[1]:
        return 0.0, 0, 0
    _, c, _, p = cv2.minMaxLoc(cv2.matchTemplate(g, ref, cv2.TM_CCOEFF_NORMED))
    return float(c), area[0] + p[0] / scale, area[1] + p[1] / scale


def find_button(frame):
    """The mixer's round button in the trait panel: its centre (1080p, left-anchored) or None. It is there only while the
    trait is active."""
    ref = _refs()['button']
    c, x, y = _match(frame, BUTTON_AREA, ref, 1.0)
    return (round(x + ref.shape[1] / 2), round(y + ref.shape[0] / 2), 'L') if c >= 0.6 else None


def find_mixer(frame):
    """The open mixer panel: its anchor (1080p) or None."""
    c, x, y = _match(frame, MIXER_AREA, _refs()['presets'], 0.5)
    return (round(x), round(y)) if c >= 0.8 else None


def read_knobs(frame):
    """The open panel by its pictures alone (no OCR: ~10 ms): {'at', 'db': [4]}, or None when it is not open. A knob on the
    move or under the cursor: None in its place."""
    at = find_mixer(frame)
    if at is None:
        return None
    knob = _refs()['knob']
    db = []
    for kx in KNOB_X:
        c, _, y = _match(frame, (at[0] + kx - 27, at[1] - 275, at[0] + kx + 27, at[1] - 38), knob, 1.0)
        y = y + knob.shape[0] / 2 - at[1]
        n = min(range(TOP + 1), key=lambda i: abs(KNOB_Y[i] - y))
        db.append(n if c >= 0.6 and abs(KNOB_Y[n] - y) <= 9 else None)
    return {'at': at, 'db': db}


def read_mixer(frame, reader):
    """The open panel with its words (OCR of 5 boxes: 1-1.5 s in the live game 20261231-061736, so never on the loop):
    read_knobs + 'used', 'budget', 'pct': [4], 'sure' (the panel's own counter agrees with the knobs)."""
    got = read_knobs(frame)
    if got is None:
        return None
    at, db = got['at'], got['db']
    boxes = [_box(frame, (at[0] + b[0], at[1] + b[1], at[0] + b[2], at[1] + b[3])) for b in PCT + [COUNTER]]
    for b in boxes:
        reader._cache.pop(b, None)          # a cached text of the panel's last look would confirm nothing
    *pct, count = reader._texts(frame, boxes, None)
    m = re.search(r'(\d{1,2})\s*/\s*(\d{1,2})', count or '')
    used, budget = (int(m[1]), int(m[2])) if m else (None, None)
    pct = [int(p[1]) if (p := re.search(r'(\d{1,3})\s*%', t or '')) else None for t in pct]
    return {**got, 'used': used, 'budget': budget, 'pct': pct,
            'sure': None not in db and used is not None and sum(db) == used}


def read_record(frame, reader):
    """The record player by the board: {'side': 'A'/'B', 'bling': n, 'next': m} or None. Read only with its count above it
    ("88 / 100"): the disc's colours alone also occur in arenas."""
    text, = reader._texts(frame, [_box(frame, COUNT_TEXT, True)], None)
    m = re.search(r'(\d{1,4})\s*/\s*(\d{2,4})(?!\d)', text or '')
    if not m or int(m[1]) >= int(m[2]):          # (a digit under a unit's bar: "64 / 10")
        return None
    x0, y0, x1, y1 = _box(frame, (DISC[0] - DISC[2], DISC[1] - DISC[3], DISC[0] + DISC[2], DISC[1] + DISC[3]), True)
    d = frame[y0:y1, x0:x1].astype(np.int16)
    yy, xx = np.mgrid[-1:1:d.shape[0] * 1j, -1:1:d.shape[1] * 1j]
    d = d[(xx ** 2 + yy ** 2) <= 1]
    r, g, b = d[:, 0], d[:, 1], d[:, 2]
    bright = d.max(axis=1) > 60
    red = float((bright & (r > g + 40) & (r > 0.75 * b)).mean())
    blue = float((bright & (b > r + 50)).mean())
    side = 'A' if red > 0.25 and blue < 0.4 * red else 'B' if blue > 0.25 and red < 0.4 * blue else None
    return {'side': side, 'bling': int(m[1]), 'next': int(m[2])} if side else None


def trait_row(frame, reader, trait):
    """The trait's icon in the trait panel (1080p, left-anchored), or None when its row is not shown as active."""
    from tft_player.screen import match_name
    dx = reader.trait_shift(frame)
    ys = reader.TRAIT_ROWS
    counts = reader._texts(frame, [_box(frame, (108 + dx, y - 13, 132 + dx, y + 12)) for y in ys], None)
    names = reader._texts(frame, [_box(frame, (136 + dx, y - 13, 230 + dx, y + 11)) for y in ys], None)
    for y, c, n in zip(ys, counts, names):
        if re.fullmatch(r'\D?\d{1,2}\D?', (c or '').strip()) and match_name(n, [trait], cutoff=0.7):
            return 82 + dx, y + 8, 'L'
    return None


def flip_button(frame, reader):
    """The trait tooltip's flip button: (its centre, the side it flips to), or None. A grey one (in a fight) is not
    returned: it does nothing."""
    x0, y0, x1, y1 = _box(frame, TIP_BUTTON)
    a = frame[y0:y1:2, x0:x1:4].astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    brown = ((r > g + 8) & (g > b + 8) & (r > 55) & (r < 190)).mean(axis=1) > 0.6
    edge = np.flatnonzero(np.diff(np.concatenate(([0], brown.astype(np.int8), [0]))))
    s = frame.shape[0] / 1080
    for top, end in zip(edge[::2], edge[1::2]):
        if not 28 <= (end - top) * 2 / s <= 70:
            continue
        cy = (y0 + (top + end)) / s
        box = _box(frame, (300, cy - 18, 508, cy + 18))
        reader._cache.pop(box, None)
        text, = reader._texts(frame, [box], None)
        m = re.search(r'(?<![A-Za-z])([AB])(?![A-Za-z])', text or '')
        if m:
            return (405, round(cy), 'L'), m[1]
    return None


# ---- the executor ------------------------------------------------------------------------------------------------------
class TraitControls:
    START_S = 6          # planning seconds left from which a control is not started any more
    STOP_S = 3           # ... and from which one under way only closes
    WAIT_MOVES_S = 12    # ... down to which a control waits for the plan's own steps that change its trait's level
    RUN_S = 2.0          # a tick works its control this long before the loop reads the HUD again
    TRIES = 2            # an input that changed nothing is sent this often
    JOB_S = 10.0         # a job longer than this closes and is told as failed

    def __init__(self, player):
        self.p = player
        self.want = {}               # kind -> the model's order (kept: the game keeps the setting too)
        self.mix = None              # the last read of the open panel, with its stage
        self.pct = {}                # slider -> {dB: percent}, as the panel showed them at the present multiplier
        self.record = None           # the last read of the record player, with its stage
        self.job = None
        self.given_up = {}           # kind -> (order, stage) that did not work: not tried again this round
        self.told = None
        self._seen = None
        self._look = 0.0
        self._stuck_at = 0.0
        self._opened = 0.0           # when we last clicked the mixer's panel open; 0 once it was seen closed

    # -- which control is in this game now
    def count(self, kind, owned=False):
        """Champions the trait counts on the board (owned: with the bench too), or 0."""
        from tft_player.state import board_traits
        trait = _kinds().get(kind)
        if not trait:
            return 0
        units = [u for u in self.p.roster.units if not u.missing and (owned or u.on_board)]
        return board_traits(units).get(trait, 0)

    def budget(self, n=None):
        """The decibels of the trait's level with n champions (the board's now), 0 below its first level."""
        b, n = budgets(_kinds()['mixer']), self.count('mixer') if n is None else n
        return b[max(k for k in b if k <= n)] if any(k <= n for k in b) else 0

    def level_coming(self, kind):
        """The running plan still brings the board to another level of the trait (units to field, buy or take off)."""
        from tft_player.planner import board_after
        from tft_player.state import board_traits
        rp = getattr(self.p, 'round_plan', None)
        if rp is None or getattr(rp, 'steps_done', False):
            return False
        trait = _kinds()[kind]
        level = lambda n: max((k for k in steps(trait) if k <= n), default=0)
        now, after = board_after(rp.p, self.p.roster)
        return level(board_traits(now).get(trait, 0)) != level(board_traits(after).get(trait, 0))

    def on(self, kind, owned=False):
        trait = _kinds().get(kind)
        return bool(trait) and self.count(kind, owned) >= min(steps(trait) or [99])

    def look(self, frame, scr):
        """The record's side and Bling, off the screen in planning (twice a second)."""
        if self.mix and not self.on('mixer'):
            self.mix['off'] = True
        if time.time() - self._look < 0.5 or not self.on('side'):
            return
        self._look = time.time()
        got, before = read_record(frame, self.p.reader), self._seen
        self._seen = got
        if got and got == before:                # the same twice: a unit walking through hides a digit
            if not self.record or any(got[k] != self.record[k] for k in got):
                self.p.log(ev='record_player', stage=scr.stage, **got)
            self.record = {**got, 'stage': scr.stage}

    # -- the model's side
    def take(self, plan, stage):
        """The orders of a plan that starts to run."""
        for kind, parse in (('mixer', mixer_order), ('side', side_order)):
            if plan.get(kind) is None:
                continue
            order, why = parse(plan[kind])
            if why is None and not self.on(kind, owned=True):
                trait = _kinds().get(kind)
                why = f'"{kind}" needs {trait} active on the board' if trait else f'this set has no "{kind}" order'
            if why is None and kind == 'mixer' and sum(order.values()) > max(budgets(_kinds()[kind]).values(), default=0):
                why = f'"mixer": {sum(order.values())} dB in all is more than any budget of the trait'
            if why:
                self.p.news_event('plan_entry_dropped', stage, f'{why}: not done')
                continue
            self.want[kind] = order
            self.given_up.pop(kind, None)
            self.p.log(ev='control_order', stage=stage, control=kind, order=order)

    def lines(self, stage):
        """State lines, only while the trait is on the board or the owned champions can make it active."""
        out = []
        if self.on('mixer', owned=True):
            out.append(self.mixer_line())
        if self.on('side', owned=True):
            out.append(self.side_line())
        return out

    def mixer_line(self):
        from tft_player.trait_text import _traits, trait_effects
        trait = _kinds()['mixer']
        b = budgets(trait)
        n = self.count('mixer')
        now = max((k for k in b if k <= n), default=None)
        words = trait_effects(trait).split(' | levels: ')[-1].replace(' | ', ', ')
        if self.mix:
            m = self.mix
            sets = ', '.join(f'{k} {d} dB' + (f' ({p}%)' if p is not None else '')
                             for k, d, p in zip(SLIDERS, m['db'], m['pct']))
            free = (b.get(now) or m['budget'] or 0) - sum(d or 0 for d in m['db'])
            is_set = f"Set now: {sets} (read off its panel at {m['stage']})" + (f'; {free} dB not used.' if free > 0 else '.')
        else:
            is_set = ('Its panel was not opened yet. At the first look in two games of 31 December 2026 (19.2b, budget 10) health '
                      'stood at 10 dB and the others at 0; in recordings of early December all stood at 0.')
        table = lambda t: '; '.join(f'{k} ' + ', '.join(f'{d} dB = {p}%' for d, p in sorted(v.items()))
                                    for k, v in t.items() if v)
        seen = table(self.pct)
        return (f"{trait} Mixer (the controller sets it on your order). {_traits()[trait]['desc'].strip()} Budget: {words}"
                + (f' {trait} {n} on the board now.' if now else f' Not active on the board now ({trait} {n}).')
                + f' {is_set}' + (f' Seen on the panel this game: {seen}.' if seen else '')
                + f' What the panel showed in recordings of December 2026 with 2-3 {trait} champions: {table(SEEN)}; ap not '
                  f'recorded.'
                + ' Order, in execution_plan: "mixer": {"health": n, "ad": n, "ap": n, "gold": n} - whole dB, 0-10 a '
                  'slider, in all at most the budget; a slider left out is 0. ' + ', '.join(f'{k} = {WORDS[k]}' for k in SLIDERS)
                + '. The mix stays from round to round until you order another; it takes a few seconds. An order over the budget waits until the board has the level for it. Set in planning it counts '
                  'for the next fight; with too little planning time left it is set in the fight and the game applies it '
                  'the round after.')

    def side_line(self):
        from tft_player.trait_text import _effects
        trait = _kinds()['side']
        texts = [' '.join((t or '').split()) for _, t in _effects(trait)]
        side = lambda s: next((t for t in texts if f'{s}-Side: ' in t), '')
        r = self.record
        now = (f"{r['side']}-Side up, Bling {r['bling']} / {r['next']} (read at {r['stage']})" if r
               else 'side and Bling not read yet')
        return (f'{trait} record: {now}. {side("A")} | {side("B")} | Order, in execution_plan: "side": "A" or "B" - the '
                f'controller flips the record to that side in the planning phase (~1.5 s; the game does not flip it in a '
                f'fight). It stays until you order the other side.')

    # -- starting
    def due(self, scr, planning):
        """The Action that starts a control whose order is not on the screen yet, or None."""
        from tft_player.brain import Action
        if self.job or not scr.shop_visible or getattr(self.p, 'choice', None) or scr.augments:
            return None
        for kind, want in self.want.items():
            if self.given_up.get(kind) == (want, scr.stage) or not self.on(kind) or self.done(kind, want):
                continue
            late = planning and (scr.timer is None or scr.timer < self.START_S)
            if late and scr.timer is not None and not self._shown(kind) and self.told != (kind, scr.stage):
                # the records have the trait, the game's panel does not (yet): nothing to click, the order waits
                self.told = (kind, scr.stage)
                self.p.news_event('control', scr.stage, f'{_kinds()[kind]}: your "{kind}" order waits - the game\'s trait '
                                                        f'panel does not show the trait as active')
            if late:
                continue
            if not planning and (kind != 'mixer' or self.p.phase.countdown
                                 or time.time() - (getattr(self.p, 'combat_t0', None) or time.time()) < 3.0):
                continue
            if planning and scr.timer > self.WAIT_MOVES_S and self.level_coming(kind):
                continue                         # its units go on the board first: the budget is theirs
            if kind == 'mixer' and sum(want.values()) > self.budget():
                # nothing is opened: the order waits for the units it counts on (game 20261231-061736 4-1, 4-5: 16 dB
                # ordered for a Draven still on the bench - the panel was opened to refuse it, 8.1, 5.7 and 4.5 s)
                if self.told != (kind, scr.stage, str(want)):
                    self.told = (kind, scr.stage, str(want))
                    self.p.news_event('control', scr.stage, f'{_kinds()[kind]}: your {sum(want.values())} dB need a higher '
                                      f'level than the {self.count(kind)} on the board (budget {self.budget()} dB): '
                                      f'nothing changed. The order runs once the budget is there, or send another')
                continue
            if not self._shown(kind):
                continue
            what = ('mixer ' + ', '.join(f'{k} {v}' for k, v in want.items() if v) if kind == 'mixer'
                    else f'flip the record to the {want}-Side')
            return Action('control', kind, f'order: {what}')
        return None

    def _shown(self, kind):
        """The game's trait panel shows the control's trait as active on the last frame."""
        frame = getattr(self.p, 'last_frame', None)
        if frame is None:
            return False
        return (find_button(frame) if kind == 'mixer' else trait_row(frame, self.p.reader, _kinds()[kind])) is not None

    def done(self, kind, want):
        if kind == 'side':
            return bool(self.record) and self.record['side'] == want
        # another number of champions since the panel was read, or the trait was off: the panel is looked at again (what
        # the game does to a mix over a smaller budget is not known)
        return bool(self.mix) and not self.mix.get('off') and self.mix['count'] == self.count('mixer') \
            and dict(zip(SLIDERS, self.mix['db'])) == want

    def start(self, kind, scr):
        self.job = {'kind': kind, 'want': self.want.get(kind), 't0': time.time(), 'step': 'open', 'tries': {}, 'at': 0.0,
                    'fail': None, 'stage': scr.stage}
        self.p.log(ev='control_start', stage=scr.stage, control=kind, order=self.want.get(kind), timer=scr.timer)

    # -- working it
    def tick(self, frame, scr):
        """Works the control under way. True: this tick was its (nothing else may run)."""
        if self.job is None:
            # a panel nobody is working hides the board: closed (looked for once a second)
            # (also after the order was dropped, or the records lost the trait: a panel we opened is ours to close)
            if not (self._opened or self.want.get('mixer') and self.on('mixer')) or time.time() - self._stuck_at < 1.0:
                return False
            self._stuck_at = time.time()
            if find_mixer(frame):
                self.start('mixer', scr)
                self.job.update(step='close', quiet=True)
            else:
                if time.time() - self._opened > 2.0:
                    self._opened = 0.0       # (sooner, a late panel could still come up)
                return False
        cap, t0 = getattr(self.p, 'cap', None), time.time()
        if cap is None:
            if t0 - self.job['at'] >= 0.12:      # (sooner the last input is not drawn yet)
                self._step(frame, scr, 0)
            return True
        # The steps back to back, each on the newest frame, taken after the last input. The loop's own frame is as old as the
        # tick's reads (live: up to 1.5 s - the panel was "still open" on it and a second click went out at every close)
        while self.job and time.time() - t0 < self.RUN_S:
            got = cap.read()
            if got is None or got[1] < self.job['at'] + 0.1:
                time.sleep(0.02)
                continue
            self._step(got[0], scr, time.time() - t0)
        return True

    def _step(self, frame, scr, passed):
        """Look once, send at most one input. passed: seconds since scr was read."""
        j = self.job
        late = self.p.phase.planning and scr.timer is not None and scr.timer - passed <= self.STOP_S
        # (a new round does not end the work: the panel stays open over it, and dropping the job there cost the order this
        # round and the next one - game 20261231-083900 4-5: health was set, ap not, nothing tried at 4-6)
        if j['step'] != 'close' and (time.time() - j['t0'] > self.JOB_S or late):
            j['fail'] = j['fail'] or ('no planning time left' if late else 'it took too long')
            j['step'] = 'close'
        try:
            (self._mixer if j['kind'] == 'mixer' else self._side)(j, frame, scr)
        except Exception as e:
            if type(e).__name__ != 'NotForeground':
                self.job = None              # F7, F8 and faults go their own way; an open panel is closed by the next tick
                raise
            time.sleep(0.3)                  # not sent: the same step again

    def _send(self, j, step, send, *args):
        """Send one input of a step, at most TRIES times. False: used up."""
        j['tries'][step] = j['tries'].get(step, 0) + 1
        if j['tries'][step] > self.TRIES:
            return False
        send(*args)
        j['at'] = time.time()
        self.p.log(ev='control_input', stage=self.p.phase.stage, control=j['kind'], step=str(step), args=args)
        return True

    def _waiting(self, j, seconds):
        return time.time() - j['at'] < seconds

    def _mixer(self, j, frame, scr):
        got = read_knobs(frame)
        if j['step'] == 'open':
            if got is None:
                if self._waiting(j, 0.8):
                    return
                button = find_button(frame)
                if button is None:
                    if time.time() - j['t0'] > 1.5:
                        j['fail'] = 'its button is not in the trait panel'
                        self._end(j, scr)
                    return
                if not self._send(j, 'open', self.p.inp.click, button):
                    j['fail'] = 'its panel did not open'
                    self._end(j, scr)
                else:
                    self._opened = time.time()
                return
            j['step'] = 'set'
        if j['step'] == 'set':
            if got is None:
                j['fail'] = 'its panel closed by itself'
                self._end(j, scr)
                return
            before, j['db'] = j.get('db'), (got['at'], got['db'])
            if None in got['db'] or j['db'] != before:           # moving: the same twice counts
                if time.time() - max(j['at'], j.setdefault('unsure', time.time())) > 1.5:
                    j['fail'], j['step'] = 'its sliders could not be read', 'close'
                else:
                    return
            else:
                j.pop('unsure', None)
                self._note(got, scr)
                want = [j['want'][k] for k in SLIDERS]
                if got['db'] == want:
                    j['step'], j['frame'] = 'close', frame
                elif got['db'] == j.get('sent_at') and self._waiting(j, 0.7):
                    return                       # the last input shows no effect yet
                else:
                    j['sent_at'] = got['db']
                    self._adjust(j, got, want)
                    if j['step'] != 'close':
                        return
        if j['step'] == 'close':
            if got is None:
                self._end(j, scr)
                return
            n = j['tries'].get('close', 0)
            if n and self._waiting(j, 0.7):
                return
            button = find_button(frame)
            # the button closes it too; else a click on the ground beside it (both seen in the videos)
            point = button if button and n % 2 == 0 else (1165, 560)
            j['tries']['close'] = n + 1
            self.p.inp.click(point)
            j['at'] = time.time()
            self.p.log(ev='control_input', stage=scr.stage, control='mixer', step='close', args=(point,))
            if n + 1 >= 4:
                j['fail'] = j['fail'] or 'its panel did not close'
                self._end(j, scr)            # tick() finds it and closes it again

    def _adjust(self, j, got, want):
        """One input towards the ordered mix: a preset when it is exactly that, else the next slider - first the ones to
        lower (they free the decibels the others need)."""
        ax, ay = got['at']
        half = self.budget() / 2
        for i, pair in enumerate(PRESETS):
            if want == [half if k in pair else 0 for k in SLIDERS] and j['tries'].get('preset', 0) < 1:
                self._send(j, 'preset', self.p.inp.click, (ax + PRESET_X[i], ay + PRESET_Y, 'L'))
                return
        k = min((i for i in range(4) if got['db'][i] != want[i]), key=lambda i: (want[i] > got['db'][i], i))
        aim = KNOB_Y[want[k]]
        last = j.get('last')
        if last and last[0] == k and last[1] == want[k]:
            aim += (KNOB_Y[want[k]] - KNOB_Y[got['db'][k]]) // 2        # it landed beside: aim past it by half the miss
        x = ax + KNOB_X[k]
        j['last'] = (k, want[k])
        if not self._send(j, (SLIDERS[k], want[k]), self.p.inp.drag, (x, ay + KNOB_Y[got['db'][k]], 'L'),
                          (x, ay + aim, 'L')):
            j['fail'], j['step'] = f"the {SLIDERS[k]} slider stays at {got['db'][k]} dB", 'close'
            return
        self.p.inp.hover((x + 40, ay - 15, 'L'), steps=1, duration=0.01)         # the cursor off the knob: it is read next

    def _note(self, got, scr):
        budget = self.budget()
        if self.mix and self.mix['budget'] != budget:
            self.pct = {}                    # the percentages are shown with the trait level's multiplier
        same = self.mix and self.mix['db'] == got['db'] and self.mix['budget'] == budget
        self.mix = {**got, 'budget': budget, 'pct': self.mix['pct'] if same else [None] * 4, 'stage': scr.stage,
                    'count': self.count('mixer')}

    def _words(self, frame, mix):
        """The percentages and the counter of the set panel, off its last frame, in a thread with a reader of its own (the
        encounter's): for the next question, nothing waits for them."""
        reader = getattr(self.p, '_enc_reader', None)
        if reader is None or getattr(self.p, '_enc_busy', False):
            return

        def run():
            try:
                got = read_mixer(frame, reader)
                self.p.log(ev='mixer_read', **{k: got[k] for k in ('db', 'used', 'budget', 'pct', 'sure')} if got else {})
                if got and got['sure'] and got['db'] == mix['db']:
                    mix['pct'] = got['pct']
                    for k, d, p in zip(SLIDERS, got['db'], got['pct']):
                        if d and p and p >= d:
                            self.pct.setdefault(k, {})[d] = p
            except Exception as e:
                self.p.log(ev='mixer_read', error=repr(e))
            finally:
                self.p._enc_busy = False
        self.p._enc_busy = True
        threading.Thread(target=run, daemon=True).start()

    def _side(self, j, frame, scr):
        """Hover the trait's icon -> its tooltip -> its flip button -> click -> the tooltip names the new side."""
        b = flip_button(frame, self.p.reader)
        if b and j['step'] != 'close':
            up = 'B' if b[1] == 'A' else 'A'
            if up == j['want']:
                self.record = {**(self.record or {'bling': '?', 'next': '?'}), 'side': up, 'stage': scr.stage}
                j['step'] = 'close'
            elif j['step'] == 'open':
                # into the tooltip straight to the right, then down inside it: no other trait's row is crossed
                self.p.inp.hover((300, j['row'][1], 'L') if 'row' in j else (300, b[0][1], 'L'), steps=3, duration=0.05)
                j['step'], j['at'] = 'flip', time.time() - 0.12
                return
            elif not self._waiting(j, 0.6 if 'flip' in j['tries'] else 0.2):
                if not self._send(j, 'flip', self.p.inp.click, b[0]):
                    j['fail'], j['step'] = f'its button was clicked, the {up}-Side stays up', 'close'
                return
            else:
                return
        if j['step'] in ('open', 'flip') and not self._waiting(j, 0.7):
            row = trait_row(frame, self.p.reader, _kinds()['side'])
            if row:
                j['row'], j['step'] = row, 'open'
            if row is None and time.time() - j['t0'] > 1.5:
                j['fail'], j['step'] = 'the trait is not among the active rows of the trait panel', 'close'
            elif row and not self._send(j, 'open', self.p.inp.hover, row):
                j['fail'], j['step'] = 'its tooltip showed no flip button that can be pressed', 'close'
            else:
                return
        if j['step'] == 'close':
            self.p.inp.hover((960, 330), steps=2, duration=0.03)     # off the row: the tooltip closes by itself
            self._end(j, scr)

    def _end(self, j, scr):
        self.job = None
        if j.get('quiet'):
            return
        kind, ok = j['kind'], j['fail'] is None
        took = round(time.time() - j['t0'], 1)
        self.p.log(ev='control_done', stage=scr.stage, control=kind, ok=ok, why=j['fail'], seconds=took,
                   now=(self.mix or {}).get('db') if kind == 'mixer' else (self.record or {}).get('side'))
        if ok:
            if j.get('frame') is not None and None in self.mix['pct']:
                self._words(j['frame'].copy(), self.mix)
            self.p.news_event('control', scr.stage, f'{_kinds()[kind]}: ' + (
                'the mixer is set as you ordered' + ('' if self.p.phase.planning else ' (during the fight: the game '
                                                     'applies it next round)')
                if kind == 'mixer' else f"the {j['want']}-Side is up"))
            return
        self.given_up[kind] = (j['want'], j['stage'])       # the round it was started in: the next one tries again
        self.p.news_event('control', scr.stage, f'{_kinds()[kind]}: your "{kind}" order was not carried out - {j["fail"]}'
                                                ' (it is tried again next round)')
