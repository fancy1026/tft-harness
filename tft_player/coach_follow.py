"""Coach Mode (executor off): the model advises, the person plays. Nothing here sends input.

HandWatch notes what the person does in the TFT window - left drags/clicks, right clicks, and the E (sell) and W (place)
keys, with the cursor's place - and keeps the frame from just before and just after. It listens only while TFT is the
window in front, to no other key, and nothing it sees leaves the PC: the run's log gets the game step it stood for.
Follow turns each into a game step once the screen confirms it (gold, the shop slot, the bench lights, the health bars), so
the roster keeps exact identities as in Autoplay, where they come from our own actions."""
import ctypes
import math
import re
import threading
import time
from collections import deque

from tft_player import board as B
from tft_player.catalog import CATALOG

SETTLE_S = 0.5          # s after an input until the screen shows its result
AGAIN_S = 1.1           # ... and the second look when it did not
GRAB_R = 75             # px (1080p) from a unit's body point the person can grab it at
QUIET_S = 3.0           # s without a new step before the model is asked about a change of plan
MAX_ASKS = 2            # questions about the person's own moves in one planning phase
VK = {'left': 0x01, 'right': 0x02, 'e': 0x45, 'w': 0x57}


class HandWatch(threading.Thread):
    def __init__(self, client, cap):
        super().__init__(daemon=True)
        self.client, self.cap, self.events, self.running = client, cap, deque(), True
        self.busy = False                                 # an input whose result is not seen yet

    def grab(self):
        got = self.cap.read()
        return got[0] if got else None

    def run(self):
        import win32gui
        user32 = ctypes.windll.user32
        was, start, open_, held, held_at = {k: True for k in VK}, None, [], None, 0.0
        while self.running:
            time.sleep(0.005)
            now = time.time()
            for ev in [e for e in open_ if now - e['t'] >= SETTLE_S]:
                open_.remove(ev)
                ev['after'] = self.grab()
                self.events.append(ev)
            if win32gui.GetForegroundWindow() != self.client.hwnd:
                was, start = {k: True for k in VK}, None        # a key held while switching windows is not a new press
                continue
            for k, code in VK.items():
                down = bool(user32.GetAsyncKeyState(code) & 0x8000)
                if down and not was[k]:
                    at = self.client.from_screen(win32gui.GetCursorPos())
                    if k == 'left':
                        start, held = (at, self.grab()), None
                    else:
                        open_.append({'kind': k, 'a': at, 'b': at, 't': now, 'before': self.grab()})
                elif was[k] and not down and k == 'left' and start:
                    at = self.client.from_screen(win32gui.GetCursorPos())
                    kind = 'drag' if math.dist(at, start[0]) > 35 else 'click'
                    open_.append({'kind': kind, 'a': start[0], 'b': at, 't': now, 'before': start[1], 'held': held})
                    start = None
                elif down and k == 'left' and start and now - held_at > 0.06:
                    held, held_at = self.grab(), now      # what the screen shows while something is carried
                was[k] = down
            self.busy = bool(open_) or start is not None


def shop_slot(p):
    k = min(range(5), key=lambda i: abs(p[0] - B.SHOP_CLICK[i][0]))
    return k if abs(p[0] - B.SHOP_CLICK[k][0]) <= 98 and 925 <= p[1] <= 1072 else None


def place_at(p):
    """The bench slot or hex a unit dropped at p lands on, or None (the shop, the item bench, off the board)."""
    spots = [(math.dist(p, b), ('bench', i)) for i, b in enumerate(B.BENCH)]
    spots += [(math.dist(p, B.hex_xy(*h)), ('board', *h)) for h in B.ALL_HEXES]
    d, loc = min(spots)
    return loc if d <= 75 else None


class Follow:
    def __init__(self, player):
        self.p, self.events = player, deque()
        self.off_plan, self.last_step, self.asks = [], 0.0, (None, 0)
        self.shop, self.unknown_at, self.again, self.card = None, 0.0, [], None
        self.hand_at, self.hand_seen = 0.0, None          # the augment cards, read again while they are up
        self.shops = deque(maxlen=20)                     # the shops seen: (time, stage, names, gold)

    # -- what the person did ------------------------------------------------
    def unit_at(self, point, frame):
        """The tracked unit the person grabbed at `point`."""
        bars = B.green_bars(frame) if frame is not None else None
        best = None
        for u in self.p.roster.units:
            if u.missing:
                continue
            xy = self.p.unit_point(u.loc, bars)
            if xy is None:
                continue
            foot = B.BENCH[u.loc[1]] if u.loc[0] == 'bench' else B.hex_xy(*u.loc[1:])
            d = min(math.dist(point, xy[:2]), math.dist(point, foot))
            if d <= GRAB_R and (best is None or d < best[0]):
                best = (d, u)
        return best and best[1]

    def done(self, kind, why, scr, planned):
        """One confirmed step of the person's: in the execution list, the log, and - off the plan - for the model."""
        self.last_step = time.time()
        self.p.__dict__.setdefault('round_acts', []).append((kind, why, True, None))
        self.p.log(ev='person', stage=scr.stage, timer=scr.timer, kind=kind, what=why, planned=planned,
                   roster=repr(self.p.roster))
        rp = self.p.round_plan
        if rp is not None and planned:
            rp.done.append(f'{kind}({why})')
        elif rp is not None and not rp.carry:
            self.off_plan.append(why)

    def step(self, ev, scr):
        if ev['kind'] == 'click':
            return self.click(ev, scr)
        if ev['kind'] == 'right':
            return self.look(ev, scr)
        if ev['kind'] == 'e':
            return self.sell(ev, scr)
        if ev['kind'] == 'drag' and ev['a'][1] > 900:     # a press on a shop card that slid a little
            return self.click(ev, scr)
        if ev['kind'] == 'drag' and ev['b'][1] > 900:
            return self.sell(ev, scr)
        return self.move(ev, scr)

    def click(self, ev, scr):
        k = shop_slot(ev['a'])
        if k is None or ev['before'] is None or ev['after'] is None or scr.augments:
            return
        p = self.p
        gold, names, _ = p.reader.read_shop(ev['before'])
        if not any(names):                                # covered as they clicked: the last shop seen before it
            names, gold = next(((list(n), g) for t, st, n, g in reversed(self.shops) if t < ev['t'] and st == scr.stage and n[k]),
                               (names, gold))
        gold2, names2, raw2 = p.reader.read_shop(ev['after'])
        name = names[k]
        info = CATALOG.unit(name) if name else None
        if info is None:
            return
        paid = gold is not None and gold2 is not None and gold - gold2 >= info.cost
        if not (names2[k] is None and not raw2[k]) and not paid:
            return                                        # still on sale and no gold gone: the game did not take it
        was, now = p.bench_lights(ev['before']) or [None] * 9, p.bench_lights(ev['after']) or [None] * 9
        lit = [i for i in range(9) if was[i] is False and now[i]]
        slot = lit[0] if len(lit) == 1 else None
        u = p.roster.bought(name, slot=slot)
        rp, planned = p.round_plan, False
        if rp is not None:
            i = next((i for i, n in enumerate(rp.to_buy) if n == name and i not in rp.bought), None)
            if i is not None:
                rp.bought.add(i)
            planned = i is not None or name in self.wanted()
        self.done('buy', f'buy {name}', scr, planned)
        return True

    def sell(self, ev, scr):
        p, u = self.p, self.unit_at(ev['a'], ev['before'])
        if u is None or ev['after'] is None or ev['before'] is None:
            return
        gold = p.reader.read_shop(ev['before'])[0]
        gold2 = p.reader.read_shop(ev['after'])[0]
        if not (gold is not None and gold2 is not None and gold2 > gold):
            return                                        # no gold came: not sold (a sell always pays)
        if p.phase.planning and self.stands(ev['after'], u.loc):
            return                                        # still there: the gold came from something else
        rp, planned = p.round_plan, False
        if rp is not None:
            ids = [i for i in rp.p.get('sell') or [] if i not in rp.sold]
            hit = next((i for i in ids if getattr(rp._sell_unit(p.roster, i), 'id', None) == u.id), None)
            if hit is not None:
                rp.sold.add(hit)
            planned = hit is not None
        why = f'sell {u}'
        p.roster.sold(u)
        self.done('sell', why, scr, planned)
        return True

    def move(self, ev, scr):
        p = self.p
        u = self.unit_at(ev['a'], ev['before'])
        if u is None or ev['after'] is None:
            return
        src = u.loc
        _, board, _ = B.bar_places(ev['after'], exclude=p.watcher.tac[1])
        lights = p.bench_lights(ev['after']) or [None] * 9
        full = lambda loc: lights[loc[1]] if loc[0] == 'bench' else any(h == loc[1:] for h in board)
        if ev['kind'] == 'w':                             # the game chooses the place: the one that filled up
            if src[0] != 'bench' or lights[src[1]] is not False:
                return
            taken = {x.loc[1:] for x in p.roster.board()}
            new = [h for h in board if h not in taken]
            if len(new) != 1:
                return
            dst = ('board', *new[0])
        else:
            dst = place_at(ev['b'])
        if dst is None or dst == src or (not p.phase.planning and 'board' in (src[0], dst[0])):
            return
        other = p.roster.at(dst)
        if other is not None and not other.name and not full(src):
            p.roster.units.remove(other)                  # the '?' seen there is this unit, just dropped
            other = None
        if other is None and full(src) and not full(dst):
            return                                        # it went back to its place (the board is full)
        if (other is not None or full(src)) and not self.carried(ev):
            return                                        # nothing was picked up (a drop on a unit always swaps the two)
        why = f'{u} -> ' + (f'bench {dst[1]}' if dst[0] == 'bench' else str(tuple(dst[1:])))
        rp = p.round_plan
        planned = rp is None or dst[0] == 'bench' or any(x.id == u.id for x, _ in rp._lineup(p.roster))
        p.roster.moved(u, dst)
        self.done('move', why, scr, True)                 # where a unit stands is no change of plan
        return True

    def stands(self, frame, loc):
        """A unit's health bar at `loc`."""
        bench, board, _ = B.bar_places(frame, exclude=self.p.watcher.tac[1])
        return bench[loc[1]] if loc[0] == 'bench' else loc[1:] in board

    def carried(self, ev):
        """A unit was in the hand: the game shows its sell panel in place of the shop while one is carried. (Pictures of the
        two units could not tell a swap: experiments/coach-mode.) No shop to compare with: taken as carried."""
        if ev['kind'] == 'w':
            return True
        names = lambda frame: sum(n is not None for n in self.p.reader.read_shop(frame)[1]) if frame is not None else 0
        return names(ev['before']) == 0 or (ev.get('held') is not None and names(ev['held']) == 0)

    def look(self, ev, scr):
        """The person opened a unit's info panel: its name and stars, as text."""
        u = self.unit_at(ev['a'], ev['before'])
        if u is None or ev['after'] is None or (u.name and not u.unverified) or not p_open(self.p, ev['after']):
            return
        name, star = self.p.reader.read_panel(ev['after'])
        if name:
            self.name(u, name, star or 1, scr, 'info panel')

    def name(self, u, name, star, scr, how):
        p = self.p
        lost = next((x for x in p.roster.units if x is not u and x.missing and x.name == name), None)
        if lost is not None and not u.name:               # the unit we lost sight of, at its new place
            p.roster.units.remove(u)
            lost.loc, lost.missing, u = u.loc, None, lost
        else:
            u.name, u.star = name, star
        u.unverified = None
        p.log(ev='person_unit', stage=scr.stage, unit=repr(u), how=how)

    def meant(self, ev):
        """An input on a unit or a shop card (not on the arena, a panel or a menu): one that should have done something."""
        return shop_slot(ev['a']) is not None or (ev['kind'] != 'click' and place_at(ev['a']) is not None)

    def doubt(self, ev):
        """A drag between two units that was not confirmed: they may have swapped, so neither name is certain now (their
        info panel settles it, see look)."""
        if ev['kind'] != 'drag' or place_at(ev['b']) is None:
            return
        u, other = self.unit_at(ev['a'], ev['before']), self.p.roster.at(place_at(ev['b']))
        if u is not None and other is not None and other is not u:
            for x in (u, other):
                x.unverified = x.unverified or 'a move of the player was not seen clearly'

    def try_step(self, ev, scr):
        try:
            return self.step(ev, scr)
        except Exception as e:
            self.p.log(ev='follow_error', kind=ev['kind'], error=repr(e))

    # -- every tick -----------------------------------------------------------
    def tick(self, frame, scr, places):
        now = time.time()
        while self.events:
            ev = self.events.popleft()
            if not self.try_step(ev, scr) and ev['kind'] != 'right':
                self.again.append(ev)                     # a slow frame: looked at once more
        for ev in [e for e in self.again if now - e['t'] >= AGAIN_S]:
            self.again.remove(ev)
            if now - ev['t'] < 3:
                if not self.try_step(dict(ev, after=frame), scr) and self.meant(ev):
                    self.doubt(ev)
                    self.p.log(ev='person_unclear', stage=scr.stage, kind=ev['kind'], a=ev['a'], b=ev['b'],
                               roster=repr(self.p.roster))
        if any(scr.shop or ()) and scr.gold is not None:
            self.shops.append((now, scr.stage, tuple(scr.shop), scr.gold))
        if self.p.phase.planning:
            self.rolls_and_levels(scr)
            self.name_unknown(frame, places, scr)

    def rolls_and_levels(self, scr):
        """Rolls and XP need no click to be seen: the shop changes at once, the level counter goes up."""
        rp, now = self.p.round_plan, (scr.stage, scr.level, tuple(scr.shop or ()), scr.gold)
        old, self.shop = self.shop, now
        if old is None or old[0] != now[0] or scr.gold is None or old[3] is None:
            return
        if now[1] and old[1] and now[1] > old[1]:
            planned = rp is not None and int(rp.p.get('level_ups') or 0) > rp.levels_done
            if planned:
                rp.levels_done = int(rp.p.get('level_ups') or 0)
            self.done('level', f'level {now[1]}', scr, planned)
        changed = sum(a != b for a, b in zip(old[2], now[2]))
        if changed >= 3 and old[3] - now[3] >= 2 and sum(n is not None for n in now[2]) >= 4:
            planned = rp is not None and rp.roll_pending()
            if planned:
                rn = rp.p.get('roll_n')
                if isinstance(rn, dict) and not rp.rolln_done:
                    left = rp.rolls_left if rp.rolls_left is not None else int(rn.get('times') or 0)
                    rp.rolls_left = max(0, left - 1)
                    rp.rolln_done = rp.rolls_left == 0
                rp.rolled += 1
            self.done('roll', 'roll', scr, planned)
        if rp is not None and rp.roll_pending() and (rp.rolln_done or not isinstance(rp.p.get('roll_n'), dict)):
            floor = (rp.p.get('fast_rr') or {}).get('gold_floor', (rp.p.get('roll') or {}).get('down_to')) or 0
            if rp.rolled and scr.gold < floor + 2:
                rp.fast_done = True

    def name_unknown(self, frame, places, scr):
        """A unit that came without a buy: matched with the champion pictures, else the overlay asks for its info panel."""
        blank = [u for u in self.p.roster.units if not u.name and not u.missing]
        if not blank or time.time() - self.unknown_at < 1.5:
            return
        self.unknown_at = time.time()
        from tft_player import champs
        for u in blank:
            bar = next((b for b, loc in places if loc == u.loc), None)
            crop = champs.unit_crop(frame, bar) if bar else None
            if crop is None:
                continue
            name, sim, lead = champs.name_unit(champs.embed([crop])[0])
            votes = u.__dict__.setdefault('_votes', [])
            votes.append(name)
            if name and votes[-2:] == [name, name]:
                self.name(u, name, u.star or 1, scr, f'picture {sim:.2f} (+{lead:.2f})')
        if any(not u.name and len(u.__dict__.get('_votes', ())) >= 3 for u in blank):
            n = sum(not u.name for u in blank)
            self.p.status_extra['identify'] = f'{n} unit(s) not recognised: right-click them once'

    # -- questions ---------------------------------------------------------------
    def ask(self, frame, scr):
        """The round's first plan, then an update when the person left the plan or the model asked to look again."""
        p = self.p
        if p.plan_asked != scr.stage and not p.plan_pending:
            if not p.start_next_plan(scr):
                p.request_plan(scr, frame, 'plan')
            return
        rp = p.round_plan
        if rp is None or p.plan_pending:
            return
        change = self.change(scr)
        if change:
            return p.request_plan(scr, frame, 'update', change, interrupt=False)
        p.review_due(rp, scr, plan_done=not rp.queued(p.roster))

    def augment(self, scr):
        """The cards are up: the model is asked about each hand; the overlay marks its choice on the cards."""
        p, plan = self.p, self.p.brain.plan
        stage = scr.stage or p.phase.stage
        if p.reroll_stage != stage:
            p.reroll_stage, p.rerolled, p.aug_left, self.card = stage, type(p.rerolled)(), None, None
        while self.events:
            ev = self.events.popleft()
            if ev['kind'] != 'click':
                continue
            from tft_player.player import AUGMENT_CARDS, AUGMENT_REROLL
            i = min(range(3), key=lambda k: abs(ev['a'][0] - AUGMENT_CARDS[k][0]))
            if abs(ev['a'][0] - AUGMENT_CARDS[i][0]) > 190:
                continue
            if abs(ev['a'][1] - AUGMENT_REROLL[i][1]) < 40:
                p.rerolled[i] += 1
            elif 180 < ev['a'][1] < 800:
                self.card = i
        if p.augment_seen and p.augment_seen[0] == stage and p.augment_open and self.card is None \
                and time.time() - self.hand_at > 1.0:
            self.hand_at = time.time()                    # rerolled cards show new names, whether or not we saw the click
            got, old = p.cap.read(), p.augment_open['names']
            seen = p.reader.read_augments(got[0])[0] if got else []
            new = [i for i, (a, b) in enumerate(zip(old, seen)) if b and a != b] if len(old) == len(seen) else []
            if new and seen == self.hand_seen:            # (read the same twice: not a card in mid-flip)
                if p.augment_seen[1] == tuple(sorted(p.rerolled.items())):            # (else its click was seen)
                    p.rerolled.update(new)
            self.hand_seen = seen
        hand = (stage, tuple(sorted(p.rerolled.items())))
        if p.augment_seen == hand or p.coach.busy or getattr(p, 'augment_done_stage', None) == stage or self.card is not None:
            return
        names = p.read_augment_hand(stage)
        self.hand_at = time.time()
        cards = p.rerollable_cards(len(names))
        p.augment_seen, p.augment_open = hand, {'stage': stage, 'names': list(names)}
        plan.augment_pick = plan.augment_reroll = None
        p.log(ev='augment_options', stage=stage, options=names, coach=True)
        from tft_player.coach import local_augment
        p.augment_default, _ = local_augment(names, p.roster, stage, cards, plan)
        p.coach.ask(scr, p.roster, augments=names, rerollable=cards, image=p.screen_jpeg(), default=p.augment_default,
                    note=None, held=list(p.augments_taken), raw=p.augment_raw, left=p.aug_left, first=not p.rerolled)

    def augment_closed(self, scr):
        """The cards are gone: the card the person clicked is the one taken (unseen: the model is told it is one of three)."""
        p, o, i = self.p, self.p.augment_open, getattr(self, 'card', None)
        if i is None:                                    # its click is confirmed half a second later
            for ev in list(self.events):
                if ev['kind'] == 'click' and 180 < ev['a'][1] < 800:
                    i = min(range(3), key=lambda k: abs(ev['a'][0] - (555, 960, 1365)[k]))
        name = o['names'][i] if i is not None and i < len(o['names']) else None
        if name is None:
            if p.augment_gone is None:
                p.augment_gone = time.time()
            if time.time() - p.augment_gone < 1.5:
                return
        p.augment_open = p.augment_gone = self.card = None
        p.augment_done_stage = o['stage']
        if name:
            p.unit_change(name, o['stage'])
            p.expect_gifts(name, o['stage'])
        p.augments_taken.append(name or f"one of {' / '.join(n or '?' for n in o['names'])} (not seen which)")
        p.log(ev='augment', stage=o['stage'], options=o['names'], pick=i, name=name, source='person')
        p.news_event('augment_taken', o['stage'], f'the player took {p.augments_taken[-1]}')

    # -- advice ------------------------------------------------------------------
    def wanted(self):
        """The champions the model wants from a shop now: its buys, its roll's targets, its standing auto_buy list."""
        p, rp, out = self.p, self.p.round_plan, []
        if rp is not None:
            out += [n for i, n in enumerate(rp.to_buy) if i not in rp.bought]
            for key in ('roll_n', 'fast_rr'):
                got = rp.p.get(key)
                if isinstance(got, dict) and rp.roll_pending():
                    out += list(got.get('buy') or [])
        out += [n for n in (getattr(p, 'auto_buy', None) or {}) if p.auto_need(n) > 0]
        return list(dict.fromkeys(out))

    def hints(self, scr):
        """[(kind, text)] for the execution panel: what the shop on screen has that the model wants."""
        if not scr.shop_visible or scr.gold is None:
            return []
        want = self.wanted()
        return [('buy', f'buy {n} now - shop card {i + 1}') for i, n in enumerate(scr.shop or ())
                if n in want and CATALOG.unit(n) and CATALOG.unit(n).cost <= scr.gold]

    def change(self, scr):
        """The person left the plan and has stopped for a moment: what the model is told, else None."""
        if self.asks[0] != scr.stage:
            self.asks, self.off_plan = (scr.stage, 0), []
        if (not self.off_plan or self.p.plan_pending or self.asks[1] >= MAX_ASKS or time.time() - self.last_step < QUIET_S
                or (scr.timer is not None and scr.timer <= 8)):
            return None
        said, self.off_plan = '; '.join(dict.fromkeys(self.off_plan)), []
        self.asks = (scr.stage, self.asks[1] + 1)
        return f'the player did this, which your plan did not have: {said}. Plan on from the state as it is now'


def p_open(player, frame):
    return player.reader.unit_panel_open(frame)


PROMPT = """COACH MODE - WHO PLAYS NOW
The player has taken over and plays by hand (they can hand the game back to you at any time; you are told). Nothing you write is carried out: your plan is shown to them on the screen as advice, and
they may follow all, part or none of it. Wherever these instructions say the controller does something (sells, buys, XP, moves,
gives, rolls, opening containers, picking augments and choices, the carousel, auto_buy, auto_sell, after_fight), read: it is
shown to the player, who does it or not.
- The state is what the player's game is now, after their own moves. "Not done" lists advice they did not follow or had no time for.
- When they do something your plan did not have, you are told and asked again: plan from the state as it is.
- A person needs a few seconds for each step.
- "why" and the strategy text are read by the player: write them for a person, in plain words.
The reply format stays the same."""
