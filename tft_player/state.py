"""What we own and where it is.

Identity comes from events, never from pictures: a champion we bought (its
name read off the shop card) or a name read off the info panel stays with that
unit through moves and merges until we sell it. Health-bar occupancy (read each
planning frame) only corrects positions; it never deletes or renames a named
unit. Units that appear without an action (loot, carousel) are unknown until
the info panel reads them.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from tft_player.catalog import CATALOG

_ids = itertools.count(1)

Loc = tuple  # ('bench', i) | ('board', row, col)
UNPLACED_BOARD = ('board', -1, -1)


BFF = 'BFF'      # the Sprykin trait's Big Furry Friend: a unit on the board, not a champion, no team slot

def board_objects():
    """Descriptions of game objects that take no team slots."""
    global _OBJECTS
    if _OBJECTS is None:
        from tft_player.gamedata import load

        _OBJECTS = {c['name']: c['ability']['desc'] for c in load().champions
                    if not c['shopUnit'] and not c['traits'] and c['name'] and CATALOG.unit(c['name']) is None}
        # Ownership comes from a confirmed shop purchase or an object panel read.
        data = load()
        _OBJECTS.update(data.shop_cards)
        _OBJECTS.update((name, desc) for name, (_, desc) in data.xp_objects.items())
    return _OBJECTS


_OBJECTS = None


def clone_hosts():
    """{champion: its trait's text} for champions the game puts copies beside ("Rakan is accompanied by 2/2/9/9
    placeable clones that ... copy his completed, Radiant, and Emblem items", Boy Band)."""
    global _HOSTS
    if _HOSTS is None:
        import re
        from tft_player.gamedata import load
        _HOSTS = {m[1]: t['desc'] for t in load().traits
                  if (m := re.search(r"([A-Z][\w' ]*?) is accompanied by [\d/]+ placeable clones", t['desc']))}
    return _HOSTS


_HOSTS = None


def item_give_error(unit, item, coming=()):
    """Physical capacity from the recipient's known items. An unrecognised icon ('unknown') is not counted: it may be
    the component the item combines with (game 56 5-2: Brambleback's Recurve Bow read 'unknown' and the Rod for
    Rageblade was refused as 'slots full'). coming: the plan's other gives to this unit."""
    from tft_player.items import COMPONENTS, MAKES, fills_row, is_consumable, is_reusable, reusable_trait, target_limits
    base = lambda n: str(n or '').split(' (')[0]
    item = base(item)
    from tft_player.items import exclusive_holder
    holder = exclusive_holder(item)
    if holder and unit.name and unit.name != holder:
        return f'{item} can only be held by {holder}'
    if getattr(unit, 'clone', False):
        return f'a clone copies the items of {unit.name}: give it to {unit.name}'
    if is_reusable(item):
        trait = reusable_trait(item)
        return f'{item} requires a {trait} champion' if trait and not board_traits([unit])[trait] else None
    if unit.info:                               # an unread or non-champion unit: the game decides
        limits, traits = target_limits(item), board_traits([unit])
        # an item not read yet can be the emblem that gives the trait; so can one given earlier in the same plan
        unsure = not unit.items_read or 'unknown' in (unit.items or [])
        from tft_player.emblems import trait_of
        if (limits.get('trait') and not traits[limits['trait']] and not unsure
                and limits['trait'] not in {trait_of(base(i)) for i in coming}):
            return f"{item} goes only on {limits['trait']} champions"
        has = next((t for t in limits.get('not', ()) if traits[t]), None)
        if has:
            return f'{item} cannot go on a champion that already has the {has} trait'
        cost, exact = limits.get('cost', (None, False))
        if cost and (unit.cost != cost if exact else unit.cost > cost):
            return f"{item} works on a {cost}-cost champion{'' if exact else ' or less'}; {unit.name} costs {unit.cost}"
        if limits.get('unique') and item in {base(n) for n in unit.items or []}:
            return f'{unit.name} already holds {item}: only 1 per champion'
    if is_consumable(item):
        return None
    held = [base(n) for n in unit.items or [] if n != 'unknown']
    combines = item in COMPONENTS and any(c in COMPONENTS and tuple(sorted((c, item))) in MAKES for c in held)
    full = next((n for n in held if fills_row(n)), None)
    if full:
        return f'holds {full}: the game refuses any other item on it - pick another unit'
    if len(held) >= 3 and not combines:
        return f'item slots full: three item slots occupied ({", ".join(held)})'
    return None


@dataclass
class Owned:
    name: str | None          # None = unknown unit
    star: int = 1
    loc: Loc = ('bench', 0)
    id: int = field(default_factory=lambda: next(_ids))
    items: list = field(default_factory=list)     # item names READ over the unit ('unknown' = an
                                                  # item is there, not recognised)
    ours: bool = False        # created by our own buy (not a reward/loot/carousel unit)
    missing: str | None = None    # not seen where tracked: why (kept, never silently deleted)
    unverified: str | None = None  # identity or place inferred, not read: why
    items_read: bool = False   # items come from a read of its icon row (False: none read yet)
    evolved: list = field(default_factory=list)   # traits it gained for good by a choice (Kha'Zix's evolution)
    marks: set[str] = field(default_factory=set)
    clone: bool = False        # a copy the game stands beside its champion (clone_hosts), not a unit we own
    _shop_traits: dict = field(default_factory=dict, init=False, compare=False)

    def __post_init__(self):
        self.first_place = self.loc[0]

    @property
    def slotless(self):
        """Uses no team slot: the BFF, and board objects such as the Training Dummy (not champions)."""
        return self.clone or self.name == BFF or (self.name is not None and self.name in board_objects())

    @property
    def bench_only(self):
        from tft_player.gamedata import load
        return self.slotless and (self.name in load().shop_cards or self.name in load().xp_objects)

    @property
    def slots(self):
        """Team slots used by a fielded champion or object."""
        if self.slotless:
            return 0
        from tft_player.trait_text import unit_slots
        return unit_slots(self.name) if self.name else 1

    @property
    def traits(self):
        """Its traits: the champion's own, plus the ones it evolved into."""
        if self.clone:
            return ()
        own = self._shop_traits.get(self.name, self.info.traits if self.info else ())
        out = own + tuple(t for t in self.evolved if t not in own)
        if self.evolved:                               # (Seraphine: Rising Star takes the place of Indie)
            from tft_player.trait_text import trait_chain
            out = tuple(t for t in out if not set(trait_chain(t)[trait_chain(t).index(t) + 1:] if t in trait_chain(t) else ())
                        & set(out))
        return out

    @property
    def info(self):
        return CATALOG.unit(self.name) if self.name else None

    @property
    def cost(self):
        return self.info.cost if self.info else 1

    @property
    def on_board(self):
        return self.loc[0] == 'board' and not self.missing

    def field_ready(self, stage):
        """Two unread source panels yield until a positive read, a move, or the next round."""
        return (getattr(self, 'field_read_hold', None) != (stage, self.loc)
                or getattr(self, 'sure', False) and not self.unverified)

    def __repr__(self):
        where = ('h?' if self.loc == UNPLACED_BOARD else
                 f'b{self.loc[1]}' if self.loc[0] == 'bench' else 'collection' if self.loc[0] == 'bench_collection'
                 else f'h{self.loc[1]}{self.loc[2]}')
        it = f"[{','.join(i.split()[0] for i in self.items)}]" if self.items else ''
        flag = '(missing)' if self.missing else '(unverified)' if self.unverified else ''
        return f"{self.name or '?'}{'*' * self.star}@{where}{it}{flag}"


def _hex_near(a, b):
    if UNPLACED_BOARD[1:] in (a, b):
        return False
    from tft_player.board import hex_xy
    (x1, y1), (x2, y2) = hex_xy(*a), hex_xy(*b)
    return abs(x1 - x2) < 140 and abs(y1 - y2) < 90


class Roster:
    def __init__(self):
        self.units: list[Owned] = []
        self.bench_collection: dict[str, Owned] = {}
        self.shop_traits: dict[str, tuple[str, ...]] = {}
        self.unlock_progress: dict[str, tuple[str, str]] = {}    # locked champion -> (his condition with its counts, stage read)
        self._missing: dict[int, int] = {}   # unit id -> consecutive planning reads unseen
        self.board_seen = 0                  # units fielded according to the screen
        self._board_diff: list = []          # recent (observed - tracked) board counts
        self.pending_buys: list = []         # (name, time) buys not yet confirmed on screen
        self.unlocated_buys: list = []       # confirmed shop buys (Owned at ('purchase',)) whose landing was unseen
        self._gone_since: dict[int, float] = {}   # unit id -> when it was first missed from the bench
        self.lost: list = []                 # units newly marked missing (last reconcile, reported)
        self.blocked: dict[int, str] = {}    # bench slot -> what occupies it that is not a unit
                                             # (a container, an unrecognised object): never free
        self.alias: dict[int, int] = {}      # unit id merged away -> the id of the unit it became
        self.merge_history: list = []       # immutable inputs: carousel labels distinguish buys from returns
        self.stage = None                    # for messages

    # -- queries -----------------------------------------------------------
    def traits_for(self, name):
        info = CATALOG.unit(name)
        return self.shop_traits.get(name, info.traits if info else ())

    def add(self, unit):
        unit._shop_traits = self.shop_traits
        self.units.append(unit)

    def at(self, loc):
        return next((u for u in self.units if u.loc == loc and not u.missing), None)

    def bench(self):
        return sorted((u for u in self.units if u.loc[0] == 'bench' and not u.missing), key=lambda u: u.loc[1])

    def board(self):
        return [u for u in self.units if u.on_board]

    def mark_clones(self):
        """A champion whose trait gives it clones: another one of it that was first seen on the board, never bought
        and never on the bench, is a clone - no team slot, no copy for a merge, no items of its own."""
        for name in clone_hosts():
            same = [u for u in self.units if u.name == name and not u.missing]
            if len(same) < 2:
                continue
            real = next((u for u in same if u.first_place != 'board' or hasattr(u, 'bought_at')), None) \
                or next((u for u in same if not u.clone), same[0])
            for u in same:
                u.clone = (u is not real and u.first_place == 'board' and not hasattr(u, 'bought_at')
                           and u.loc[0] == 'board')

    def settle_autofill(self, board_seen):
        """The game fills from the bottom left. Wait for a planning bar on each expected hex."""
        for u in self.board():
            if u.loc == UNPLACED_BOARD and u.auto_fill_home[1:] in board_seen and self.at(u.auto_fill_home) is None:
                u.loc = u.auto_fill_home

    def fielded(self):
        """Board units that use a team slot (team size = level): all but a BFF (the Sprykin trait's Big Furry
        Friend stands on the board with a health bar and its own panel, but the game does not count it - the
        user, 2026-10-10: 'it is still 7 units, not 8')."""
        return [u for u in self.units if u.on_board and not u.slotless]

    def slots_used(self):
        """Team slots the fielded units use (Elder Dragon 2, the BFF and board objects 0)."""
        return sum(u.slots for u in self.fielded())

    def mark_used(self, item, unit, stage):
        """Each selector identifies its current target. Moves and merges preserve that assignment."""
        for other in self.units:
            other.marks.discard(item)
        unit.marks.add(item)
        if item == 'Alpha Mark':
            # Omega Riftbeast also uses the previous Alpha, so keep the Alpha history.
            self.marks = [(item, unit.id, stage)] + [m for m in getattr(self, 'marks', []) if m[1] != unit.id][:3]
            self.mark_names = {**(getattr(self, 'mark_names', None) or {}),
                               unit.id: f'{unit.name or "?"}{"*" * unit.star}'}

    def evolve(self, name, trait):
        """A champion gained a trait for good (Kha'Zix's evolution): every copy we hold carries it, so the
        merged or fielded one does too."""
        for u in self.units:
            if u.name == name and trait not in u.evolved:
                u.evolved.append(trait)

    def missing(self):
        return [u for u in self.units if u.missing]

    def free_bench(self):
        """Bench slots a unit can be put in or land in: no unit we track there and nothing else
        (a container occupies its slot - run27: Elise to slot 1, Alune to slot 6 refused 6x)."""
        taken = {u.loc[1] for u in self.bench()}
        return [i for i in range(9) if i not in taken and i not in self.blocked]

    def copies(self, name, star=1):
        return [u for u in self.units if u.name == name and u.star == star and not u.missing and not u.clone]

    def buy_has_room(self, name):
        """A full bench accepts only a third verified copy that can merge immediately."""
        copies = [u for u in self.copies(name, 1) if not u.unverified]
        return (bool(self.free_bench()) and not getattr(self, 'bench_full_seen', False)) or (len(copies) >= 2 and not (
            getattr(self, 'in_combat', False) and any(u.on_board for u in copies)))

    def proven_copies(self, name):
        """Copy count for declaring a search complete, excluding inferred identities."""
        located = sum(3 ** (u.star - 1) for u in self.units
                      if u.name == name and not u.missing and not u.unverified and not u.clone)
        unlocated = sum(3 ** (r.star - 1) for r in self.unlocated_copies(name, star=None, stage=self.stage))
        return located + unlocated

    def resolve(self, uid):
        """A unit id as the model knows it -> the unit now (an id merged away -> the merged unit)."""
        seen = set()
        while uid in self.alias and uid not in seen:
            seen.add(uid)
            uid = self.alias[uid]
        return next((u for u in self.units if u.id == uid), None)

    def same_unit_read(self, here, name, stars, items):
        """A panel read at here's own place names here's champion at another star level: it is here itself (its
        id, its items, the plan's references stay), its star level was wrong - a merge we assumed that did not
        happen, or one we did not see. Not here only when another record of that name and star holds what the
        panel shows and here does not (the two swapped places). Run 20261029-031456 4-3: a board check read
        Krug* at Krug**'s hex (unit 7); the bench Krug* (38) took the hex, unit 7 became missing, and 16 plan
        steps on unit 7 failed until it was dropped at 4-5."""
        if here is None or not name or here.name != name:
            return False
        if stars is None or here.star == stars:
            return True
        read = {i for i in items if i != 'unknown'}
        fits = lambda u: len(read & set(u.items)) - len(set(u.items) - read)
        other = [u for u in self.units if u is not here and u.name == name and u.star == stars]
        return not any(fits(u) > fits(here) for u in other)

    # -- our own actions -----------------------------------------------------
    def collect_shop_card(self, name):
        # Collection cards leave the shop without occupying a physical bench tile.
        if name not in self.bench_collection:
            self.bench_collection[name] = Owned(name, loc=('bench_collection',), ours=True)
        return self.bench_collection[name]

    def bought(self, name, ours=True, slot=None, merge=True):
        """slot: where the unit was seen landing (the slot that lit up). Else predicted: the game
        puts it in the leftmost free bench slot (a container's slot is not free), then merges.
        Also a Duplicator's copy (ours=True, it is our action)."""
        import time as _t
        seen = slot is not None
        if slot is None:
            free = self.free_bench()
            slot = free[0] if free else 8
        else:
            other = self.at(('bench', slot))
            if other is not None and other.name is None:
                # a '?' record where our unit landed: nothing stood there (run 20261103-233832: a '?' from 5-6 on
                # slot 8, which 5-7 showed empty, stayed until the 6-1 buy landed there)
                self.units.remove(other)
            elif other is not None:
                # its slot was dark before the buy: it is not there (reconcile finds it again)
                other.missing = f'tracked at bench slot {slot}, but that slot was empty before a buy'
        new = Owned(name, 1, ('bench', slot), ours=ours)
        new.bought_at, new.bought_loc = _t.time(), ('bench', slot)
        new.sure = seen                 # landing seen: name and place certain (gallery crops)
        self.add(new)
        if merge and not new.bench_only:
            self._merge(name, 1)
        return new

    def _merge(self, name, star):
        group = [u for u in self.copies(name, star) if not u.unverified]
        if len(group) < 3 or star >= 3:
            return
        group = group[:3]
        if getattr(self, 'in_combat', False) and any(u.on_board for u in group):
            # a copy fighting on the board merges only when the fight ends (run 033507 4-3: merges assumed
            # in combat made 1-star Nidalee, Diana and Sentinel "2-star", and auto-sell sold the copies the
            # game would have merged). set_star records the merge once the badge shows it.
            return
        keep = next((u for u in group if u.on_board), None) or min(group, key=lambda u: u.loc[1])
        self.combine(keep, group, star + 1, observed=False)
        self._merge(name, star + 1)

    def combine(self, keep, group, result_star, *, observed):
        # Retain the survivor's ID and redirect actions for each consumed copy.
        name = keep.name
        self.merge_history.append({'unit': keep.id, 'name': name, 'star': result_star,
                                   'inputs': [{'id': u.id, 'name': u.name, 'star': min(u.star, result_star - 1),
                                               'ours': u.ours, 'bought_at': getattr(u, 'bought_at', None),
                                               'missing': u.missing, 'unverified': u.unverified}
                                              for u in group]})
        # the merged unit's place is an assumption until the screen confirms it (player.confirm_merge)
        self.last_merge = {'unit': keep, 'locs': [u.loc for u in group]}
        for u in group:
            if u is not keep:
                # the game moves the copies' items to the merged unit; what it holds is read
                # from its icon row afterwards (items here are only what was last read)
                keep.items = (keep.items + u.items)[:3]
                keep.items_read = False
                keep.marks.update(u.marks)
                keep.evolved += [t for t in u.evolved if t not in keep.evolved]
                self.alias[u.id] = keep.id
                if u in self.units:        # an observed purchase may go straight into the merge
                    self.units.remove(u)
                if u in self.unlocated_buys:
                    self.unlocated_buys.remove(u)
                if u.loc[0] == 'bench':
                    self.bench_full_seen = False
        keep.star = result_star
        keep.star_assumed = not observed
        keep.look = None                     # a merged unit is bigger: its look is taken again
        keep.badge_star = None

    def settle_merges(self):
        """Simulate merging complete groups. Live purchases use the observed survivor."""
        merged = []
        for name in sorted({u.name for u in self.units if u.name}):
            for star in (1, 2):
                if len(self.copies(name, star)) >= 3 and not self.copies(name, star)[0].bench_only:
                    n = len(self.copies(name, star))
                    self._merge(name, star)
                    # only a merge made is told: _merge leaves unverified copies alone (game 80 5-5/5-6: "three copies
                    # of Brambleback are one unit of the next star level now" sent 8 times, no merge made, the state
                    # still 1-star)
                    if len(self.copies(name, star)) < n:
                        merged.append(name)
        return merged

    def set_star(self, u, star, visible):
        """The screen's star badge says u is `star`. visible: the places with a health bar now. A rise is a merge
        that happened (maybe one we did not make: three Wisp/augment/monster-round copies, a copy bought in
        combat that merged when it ended): the copies it used are gone from the screen and leave the roster
        (their items move to u). A fall is a merge we assumed that did not happen: the copies it removed
        come back as units that arrived without a buy. -> (old star, [removed copies])."""
        old, gone = u.star, []
        if star > old and u.name:
            same = [x for x in self.units if x is not u and x.name == u.name and x.star == old
                    and (x.missing or x.loc not in visible)]
            for x in same[:2]:
                u.items = (u.items + x.items)[:3]
                u.items_read = False
                u.marks.update(x.marks)
                self.alias[x.id] = u.id
                self.units.remove(x)
                gone.append(x)
                if x.loc[0] == 'bench':
                    self.bench_full_seen = False
            if len(gone) < 2:
                self.claim_unlocated(u.name, 2 - len(gone), star=old)
        u.star = star
        u.star_assumed = False               # the screen's badge says so
        u.look = None                        # its size changed: its look is taken again
        return old, gone

    def buy_unconfirmed(self, name):
        """Suppress immediate retries while a purchase or its location is unresolved."""
        import time as _t
        now = _t.time()
        self.pending_buys = [(n, t) for n, t in self.pending_buys if now - t < self.PENDING_FOR]
        receipt = (name, now)
        self.pending_buys.append(receipt)
        return receipt

    PENDING_FOR = 15                         # seconds an unconfirmed buy may still show up on the bench
    UNLOCATED_FOR = 120                      # seconds fallback TTL for confirmed buys whose landing was unseen

    @staticmethod
    def _stage_index(stage):
        if not stage or '-' not in str(stage):
            return None
        try:
            a, b = str(stage).split('-', 1)
            a, b = int(a), int(b)
        except ValueError:
            return None
        return b if a == 1 else 4 + (a - 2) * 7 + b

    def prune_unlocated(self, stage=None):
        """Drop confirmed-unlocated purchase receipts older than two round transitions or UNLOCATED_FOR."""
        import time as _t
        now = _t.time()
        cur = self._stage_index(stage or self.stage)
        kept = []
        for r in self.unlocated_buys:
            if now - getattr(r, 'bought_at', now) > self.UNLOCATED_FOR:
                continue
            src = self._stage_index(getattr(r, 'buy_stage', None))
            if cur is not None and src is not None and cur - src > 2:
                continue
            kept.append(r)
        self.unlocated_buys = kept

    def add_unlocated(self, receipt):
        """Keep a confirmed shop purchase whose landing slot was unseen for copy counts and merges."""
        self.prune_unlocated(getattr(receipt, 'buy_stage', None) or self.stage)
        if receipt not in self.unlocated_buys:
            self.unlocated_buys.append(receipt)
        return receipt

    def unlocated_copies(self, name, star=1, stage=None):
        self.prune_unlocated(stage)
        return [r for r in self.unlocated_buys
                if r.name == name and (star is None or r.star == star)]

    def claim_unlocated(self, name, count=1, star=1):
        """Consume confirmed-unlocated receipts once a panel read, landing or merge accounts for them."""
        if not name or count <= 0:
            return 0
        self.prune_unlocated()
        claimed = 0
        kept = []
        for r in self.unlocated_buys:
            if claimed < count and r.name == name and (star is None or r.star == star):
                claimed += 1
                continue
            kept.append(r)
        self.unlocated_buys = kept
        return claimed

    def pending(self, name):
        """Unconfirmed buys of `name` still young enough to show up. One older than that did not happen: game 48
        (run 20261030-143543) 3-5's auto-buy of Mama Beak failed on a full bench, was never claimed, and counted as an
        owned copy, so the 3-5 and 4-1 roll-downs passed her in their first shops ('missed: []')."""
        import time as _t
        now = _t.time()
        return sum(1 for n, t in self.pending_buys if n == name and now - t < self.PENDING_FOR)

    def sold(self, unit):
        if unit in self.units:
            self.units.remove(unit)
            self.vacate(unit.loc)

    def vacate(self, loc):
        """A bench slot our own action just emptied (its unit fades out for a moment): {slot: time}."""
        import time as _t
        if loc and loc[0] == 'bench':
            self.bench_full_seen = False
            self.vacated = {**getattr(self, 'vacated', {}), loc[1]: _t.time()}

    def moved(self, unit, dst):
        """Dragging onto an occupied spot swaps the two units."""
        other = self.at(dst)
        if other is not None and other is not unit:
            other.loc = unit.loc
        else:
            self.vacate(unit.loc)
        unit.loc = dst

    # -- reconcile with what the screen shows (planning phase only) ------------
    def reconcile(self, bench_seen, board_seen, board_count=None, bench_kinds=None):
        """Correct our records from the screen (planning only).

        Bench: health bars sit at a fixed height, so per-slot occupancy is reliable. A tracked
        unit counts as gone from its slot only when the slot reads EMPTY three times (not when it
        is covered or holds something unrecognised: bench_kinds from bench.classify). A unit gone
        is never deleted (run27: the 4 s rule deleted Diana and Kog'Maw that were still there):
        a unit showing up in an unexplained slot takes over its identity UNVERIFIED (the player
        reads it once), else it is kept as MISSING and reported. Only our sell, a merge or a
        consumed unit removes one.
        Board: bars map to hexes only roughly (tall models, units walking back
        after combat), so positions come from our own moves. Only the COUNT is
        checked - the game's 'n/level' counter when readable, else the bar count
        - and units are added/removed only after the mismatch persists."""
        self.settle_autofill(board_seen)
        # -- bench ----------------------------------------------------------------
        import time as _t
        now = _t.time()
        seen = {('bench', i) for i, b in enumerate(bench_seen) if b}
        bench_units = self.bench()
        empty_read = bool(bench_kinds) and all(bench_kinds[u.loc[1]] == 'empty' for u in bench_units)
        if len(bench_units) >= 3 and not seen and not empty_read:
            seen = None             # every bar gone at once: covered (panel, choice screen,
                                    # transition), not evidence (run26 4-5: "[0..5] != []") - unless
                                    # every tracked slot reads as the empty tile (all units taken at once)
        self.lost = []              # units newly marked missing (reported to the model)
        self.taken = []             # units the game took off the board (removed; reported to the model)
        if seen is not None:
            kinds = list(bench_kinds) if bench_kinds else [None] * 9
            tracked = {u.loc for u in bench_units}
            orphans = sorted(loc for loc in seen if loc not in tracked)
            pending = False
            for u in bench_units:
                if u.loc in seen:
                    self._missing.pop(u.id, None)
                    self._gone_since.pop(u.id, None)
                    continue
                if kinds[u.loc[1]] in ('unknown', 'obscured'):
                    pending = True      # covered or not readable: no evidence either way
                    continue
                n = self._missing.get(u.id, 0) + 1
                self._missing[u.id] = n
                self._gone_since.setdefault(u.id, now)
                if n < 3:
                    pending = True      # missed reads are common (animations, tooltips, combat start)
                    continue
                self._missing.pop(u.id, None)
                self._gone_since.pop(u.id, None)
                if not u.name:
                    self.units.remove(u)            # an unknown unit no longer there: nothing to keep
                else:
                    # a named unit gone from the bench: the game may have fielded it (combat-start
                    # auto-fill, see the board part); otherwise it is missing - kept and reported
                    u.missing = f'not seen at bench slot {u.loc[1]} since {self.stage or "?"}'
                    self.lost.append(u)
            if not pending:             # don't invent units while a tracked one is unaccounted for
                for loc in orphans:
                    self.add(Owned(None, 1, loc))

        # -- board ----------------------------------------------------------------
        import time as _t
        bars = len(board_seen)
        if board_count is None or abs(board_count - bars) > 1:
            return                  # only the game's 'n/level' text changes the board count:
                                    # bars alone pick up the tactician and loot orbs
        observed = board_count
        self.board_seen = observed
        board = self.board()
        # a missing unit comes back only by a read that names it: a bar at its old hex can be any unit
        # (run 010416 2-1: a missing Rek'Sai came back where Varus stood)
        # the game's count is of team slots: no BFF or board object, 2 for an Elder Dragon
        diff = observed - sum(u.slots for u in board)
        now = _t.time()
        if not diff or (self._board_diff and self._board_diff[0] != diff):
            self._board_diff = [diff, now] if diff else []
            return
        if not self._board_diff:
            self._board_diff = [diff, now]
            return
        if now - self._board_diff[1] < 1.5:
            return                  # a mismatch must last 1.5s: quick reads aren't independent
        if diff < 0:
            # drop ONE unit we think is fielded but has no bar nearby (else the weakest-evidence one)
            no_bar = [u for u in board if not any(_hex_near(u.loc[1:], h) for h in board_seen)]
            unnamed = [u for u in board if not u.name]
            victim = next((u for u in no_bar if not u.name), None) or (unnamed or [None])[0]
            if victim is None and no_bar and len(no_bar) == -diff:
                # the game's count is lower by exactly the named units that have no bar: the game took them off
                # the board without our action (an augment, a sacrifice) - removed, like a sell (the user: units
                # leave by our sell, a merge, or a game effect such as an augment), and reported
                for u in no_bar:
                    self.units.remove(u)
                    self.taken.append(u)
                self._board_diff = []
                return
            if victim is None:
                return              # every fielded unit is named: an event beats a count
            self.units.remove(victim)
        else:
            taken = {u.loc[1:] for u in board}
            free = [h for h in board_seen if h not in taken and not any(_hex_near(t, h) for t in taken)]
            free += [h for h in board_seen if h not in taken and h not in free]
            if free:
                # An extra bar locates a unit. Only a verified move can carry a bench ID onto it.
                self.add(Owned(None, 1, ('board', *free[0])))
        self._board_diff = []

    def __repr__(self):
        return f'board={self.board()} bench={self.bench()}'


def board_traits(units):
    """Trait counts the game's panel shows for these fielded units: each champion once (copies don't add), with
    the traits it evolved into, an emblem's trait (if it lacks it), and the extra count the game data gives some
    champions (Elder Dragon: +2 Riftbeast). A trait that counts star levels (K/DA) gets each champion's highest."""
    from collections import Counter
    from tft_player.emblems import trait_of
    from tft_player.trait_text import counts_stars, trait_bonus
    per, stars = {}, {}
    for u in units:
        if not u.name:
            continue
        traits = set(u.traits)
        traits |= {trait_of(i) for i in u.items if isinstance(i, str) and i.endswith(' Emblem')}
        per.setdefault(u.name, set()).update(traits)
        stars[u.name] = max(stars.get(u.name, 1), getattr(u, 'star', None) or 1)
    out = Counter()
    for name, traits in per.items():
        out.update({t: stars[name] if counts_stars(t) else 1 for t in traits})
        out.update(trait_bonus(name))
    return out
