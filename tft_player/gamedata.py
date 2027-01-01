"""Local MetaTFT game lookup and plain-text views of its records."""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from datetime import date
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[1] / 'data'
SOURCES = DATA / 'sources'
GAME_DATA = 'https://data.metatft.com/lookups/{tft_set}_latest_en_us.json'
LATEST_SET = 'https://api-hc.metatft.com/tft-comps-api/latest_cluster_id'
HEADERS = {'User-Agent': 'Mozilla/5.0', 'Origin': 'https://www.metatft.com',
           'Referer': 'https://www.metatft.com/'}
CDN = 'https://cdn.metatft.com/file/metatft'
SNAPSHOT = re.compile(r'metatft-(\d+)-(\d{4}-\d{2}-\d{2})\.json')
SET_ID = re.compile(r'TFTSet(\d+)')
TOOLTIP_VALUE = re.compile(r'<(TFTCurveTable|TFTAttribute)\b([^>]*?)/?>', re.I)
ATTRIBUTE = re.compile(r'''([\w.]+)\s*=\s*(?:"([^"]*)"|'([^']*)')''')
ICONS = {'ad': 'AD', 'ap': 'AP', 'as': 'Attack Speed', 'health': 'Health', 'armor': 'Armor', 'mr': 'MR',
         'mana': 'Mana', 'damageamp': 'Damage Amp', 'durability': 'Durability', 'omnivamp': 'Omnivamp'}


def get(url, timeout=60):
    with urlopen(Request(url, headers=HEADERS), timeout=timeout) as response:
        return response.read()


def icon_url(kind, icon):
    return f'{CDN}/{kind}/{icon.lower()}.png'


def set_number(lookup):
    match = SET_ID.fullmatch(lookup['_metadata']['set'])
    if not match:
        raise ValueError(f"Invalid MetaTFT set ID: {lookup['_metadata']['set']!r}")
    return int(match[1])


def fetch_lookup(timeout=180):
    """The live set's lookup from MetaTFT -> (the file's bytes, its contents)."""
    cluster = json.loads(get(LATEST_SET))['tft_set']
    if not SET_ID.fullmatch(cluster):
        raise ValueError(f'Invalid MetaTFT set ID: {cluster!r}')
    content = get(GAME_DATA.format(tft_set=cluster), timeout=timeout)
    lookup = json.loads(content)
    if lookup['_metadata']['set'] != cluster or not all(lookup[key] for key in ('units', 'traits', 'items')):
        raise ValueError(f'Incomplete MetaTFT lookup for {cluster}')
    return content, lookup


def refused(new, ours):
    """Why a downloaded lookup must not take the place of ours, or None. A new set needs a new version of the harness;
    within a set a patch adds or removes a few entries, so a count that moved by more than a tenth is a broken file."""
    if set_number(new) != set_number(ours):
        return f'MetaTFT is on Set {set_number(new)}, this version of the harness on Set {set_number(ours)}'
    count = {'shop champions': lambda d: sum(bool(u.get('shopUnit')) for u in d['units'])}
    count.update({key: lambda d, key=key: len(d.get(key) or []) for key in ('traits', 'items', 'augments')})
    for what, n in count.items():
        if abs(n(new) - n(ours)) > 0.1 * n(ours):
            return f'it has {n(new)} {what}, ours {n(ours)}'
    return None


def newer_lookup(sources=SOURCES):
    """(bytes of MetaTFT's lookup or None, what the check found): the bytes when it is newer than the local snapshot,
    differs from it in the game's data and looks whole. A file built again with the same data is not newer: the
    patch-note corrections belong to one snapshot (patch_data)."""
    ours = json.loads(latest_path(sources).read_text(encoding='utf-8'))
    made = lambda d: str(d['_metadata'].get('generated') or '')
    try:
        content, new = fetch_lookup(timeout=30)
        why = refused(new, ours)
    except Exception as e:                  # no connection, or not the file we know: the game goes on with ours
        return None, f'game data kept ({made(ours)[:10]}): no usable download ({e.__class__.__name__}: {e})'
    if why:
        return None, f'game data kept ({made(ours)[:10]}): {why}'
    if made(new) <= made(ours) or all(new.get(k) == ours.get(k) for k in ours if k != '_metadata'):
        return None, f'game data is the current one ({made(ours)[:10]})'
    return content, f'game data of {made(new)[:10]} replaces that of {made(ours)[:10]}'


def download(sources=SOURCES):
    content, lookup = fetch_lookup()
    return save_lookup(content, lookup, sources)


def save_lookup(content, lookup, sources=SOURCES):
    sources.mkdir(parents=True, exist_ok=True)
    path = sources / f'metatft-{set_number(lookup)}-{date.today().isoformat()}.json'
    with NamedTemporaryFile(dir=sources, suffix='.tmp', delete=False) as temp:
        temporary = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def latest_path(sources=SOURCES):
    snapshots = [(match[2], int(match[1]), path) for path in sources.glob('metatft-*.json')
                 if (match := SNAPSHOT.fullmatch(path.name))]
    return max(snapshots)[2] if snapshots else download(sources)


def catalogue_path(number, data=DATA):
    return data / f'factual-catalogue-{number}.json'


def _attributes(text):
    return {key.lower(): double or single for key, double, single in ATTRIBUTE.findall(text)}


def _number(value, fmt):
    if fmt in {'percentminusone', 'minus1'}:
        return f'{(value - 1) * 100:.6g}%'
    if fmt == 'invertedpercent':
        return f'{(1 - value) * 100:.6g}%'
    if fmt in {'percent', 'p'}:
        return f'{value * 100:.6g}%'
    return f'{value:.6g}'


def _icon(value):
    return '/'.join(label for icon in value.split(',')
                    if (label := ICONS.get(icon.strip().lower().removeprefix('icon.'))))


def curve_at(series, column):
    """Read a level from a curve whose endpoints may omit intermediate levels."""
    for (left, start), (right, end) in zip(series, series[1:]):
        if column <= left:
            return start
        if column <= right:
            return start + (end - start) * (column - left) / (right - left)
    return series[-1][1]


def plain(text, *entries):
    """Resolve numbers and display-stat icons before removing game markup."""
    curves, attributes = {}, {}
    for entry in entries:
        curves.update(entry.get('curveTable') or {})
        curves.update(entry.get('curveValues') or {})
        attributes.update(entry.get('attributeValues') or {})
    attributes = {key.casefold(): values for key, values in attributes.items()}

    def value(match):
        props = _attributes(match[2])
        if match[1].lower() == 'tftcurvetable':
            series = curves.get(props.get('row')) or []
            column = props.get('column')
            values = ([curve_at(series, int(column))] if series and column and column.isdigit()
                      else [number for _, number in series])
        else:
            values = attributes.get(props.get('attributeid', '').casefold()) or []
        values = [v for v in values if isinstance(v, (int, float))]
        if values and len(set(values)) == 1:
            values = values[:1]
        numbers = '/'.join(_number(v, props.get('format', '').lower()) for v in values) or '?'
        label = _icon(props.get('icon', ''))
        return f'{numbers} {label}' if label else numbers

    text = TOOLTIP_VALUE.sub(value, text or '')
    text = re.sub(r'<img\b([^>]*)>', lambda m: _icon(_attributes(m[1]).get('id', '')), text, flags=re.I)
    text = re.sub(r'<br\s*/?>', ' ', text, flags=re.I)
    # live counters the game fills in ({ItemTags.Deathblade.DeadlierBladeStacks}, {Set19.Unit...}) have no value here
    text = re.sub(r'\{[A-Za-z][\w.]*\}', '', re.sub(r'<[^>]*>', '', text))
    return ' '.join(html.unescape(text).split())


PRISMATIC = ' [only with this trait\'s Prismatic quest augment]'      # the top level's badge style in the data is 5
TRAIT_ICONS = {'star': 'stars', 'critchance': 'Crit Chance', 'critdmg': 'Crit Damage', 'dura': 'Durability',
               'manaregen': 'Mana Regen'}


def trait_plain(text, entry, *more, sep=' ', level=None):
    """A trait text as plain(), without the game's live counters ("Current Score: ", "(?/7)"), which have no value here,
    and with the names of the stat icons plain() leaves out. level: which breakpoint the text belongs to (1 = the
    first): a number without a column of its own is that level's."""
    values = {key.casefold() for e in (entry, *more) for key in e.get('attributeValues') or {}}
    live = lambda part: any(m[1].lower() == 'tftattribute' and _attributes(m[2]).get('attributeid', '').casefold() not in values
                            for m in TOOLTIP_VALUE.finditer(part))
    text = re.sub(r'\([^()]*\)', lambda m: '' if live(m[0]) else m[0], text or '')
    text = sep.join(line for line in re.split(r'\r?\n|<br\s*/?>', text) if line.strip() and not live(line))
    if level:
        text = re.sub(r'<TFTCurveTable\b(?![^>]*\bcolumn=)', f'<TFTCurveTable column="{level}"', text)
    name = lambda tag: TRAIT_ICONS.get((re.search(r'icon\.(\w+)', tag, re.I) or ['', ''])[1].lower())
    text = re.sub(r'<(?:TFTCurveTable|img)\b[^>]*>', lambda m: (
        m[0] if not name(m[0]) else ('' if m[0].startswith('<img') else m[0]) + ' ' + name(m[0])), text)
    return plain(text, entry, *more).replace('.; ', '. ')


def item_category(item):
    tags = item.get('tags') or []
    for kind in ('Component', 'Emblem', 'Radiant', 'Artifact', 'Support', 'Consumable'):
        if kind in tags or f'Item.Equippable.Item.{kind}' in tags or f'Item.Equippable.{kind}' in tags:
            return kind.lower()
    return 'completed' if item.get('composition') else 'special'


def item_name(name):
    """Canonical spelling used by existing item planning and recognition."""
    return name.replace('Tear Of The Goddess', 'Tear of the Goddess')


def asset_name(name):
    return ''.join(ch for ch in name if ch.isalnum())


class GameData:
    def __init__(self, path):
        self.path = path
        self.raw = json.loads(path.read_text(encoding='utf-8'))
        self.set = set_number(self.raw)
        metadata = self.raw['_metadata']
        release = re.match(r'rls-(\d+\.\d+)(?:[.-]|$)', metadata.get('release') or '')
        self.patch = release[1] if release else metadata.get('patch')

    @cached_property
    def champions(self):
        units = self.raw['units']
        duplicate = Counter(u['name'] for u in units if u.get('shopUnit'))
        rows = []
        for unit in units:
            ability = unit.get('ability') or {}
            unlock = unit.get('unlock')
            if unlock:
                conditions = [plain(c.get('text') or c.get('description'), unit, c)
                              for c in unlock.get('conditions') or []]
                unlock = {'levelRequired': unlock.get('levelRequired'),
                          'conditions': '; and '.join(c.rstrip('.') for c in conditions if c) or plain(unlock.get('manual_conditions'))}
            name = unit['name']
            if unit.get('shopUnit') and duplicate[name] > 1:
                name = f"{name} ({unit['traits'][0]})"
            rows.append(dict(unit, name=name, source_name=unit['name'], unlock=unlock,
                             role=self.raw.get('roles', {}).get(unit.get('role'), unit.get('role')),
                             ability={'name': plain(ability.get('name')), 'desc': plain(ability.get('desc'), unit, ability)}))
        return rows

    @cached_property
    def traits(self):
        from tft_player.patch_data import current_overrides

        corrections = current_overrides(self.path).get('trait_curves', {})
        views = []
        for trait in self.raw['traits']:
            overrides = corrections.get(trait['apiName'], {})
            entry = dict(trait, curveValues=(trait.get('curveValues') or {}) | overrides)
            known = self.trait_facts.get(trait['apiName'], {})
            # a breakpoint of 0 is the data's placeholder: the levels come from trait_facts, or there are none
            levels = [e for e in entry.get('effects') or [] if e['minUnits'] > 0] or known.get('levels') or []
            label = known.get('level_labels') or []
            label = label if len(label) == len(levels) else [''] * len(levels)
            steps = sorted({e['minUnits'] for e in levels})
            note = trait_plain(entry.get('postTierDesc'), entry, sep='; ')
            views.append(dict(entry, desc=trait_plain(entry.get('desc'), entry), note=note,
                              effects=[(e['minUnits'], (
                                  head + trait_plain(e.get('desc'), entry, e, level=steps.index(e['minUnits']) + 1)
                                  + (PRISMATIC if e.get('style') == 5 else '')).strip())
                                       for head, e in zip(label, levels)]))
        return views

    @cached_property
    def trait_facts(self):
        """What the game shows and the lookup leaves out or ships as a placeholder, by trait (data/trait-facts-<set>.json).
        Not tied to one snapshot: a newer lookup with real breakpoints is used as it is."""
        path = DATA / f'trait-facts-{self.set}.json'
        return json.loads(path.read_text(encoding='utf-8'))['traits'] if path.exists() else {}

    @cached_property
    def items(self):
        rows = self.raw['items'] + self.raw.get('armory_items', [])
        names = {i['apiName']: plain(i['name']) for i in rows}
        return [dict(i, name=names[i['apiName']], desc=plain(i.get('desc'), i), statLine=plain(i.get('statLine'), i),
                     composition=[names.get(api, api) for api in i.get('composition') or []]) for i in rows]

    def _cards(self, field):
        return [dict(row, name=plain(row.get('name')), desc=plain(row.get('desc'), row)) for row in self.raw[field]]

    @cached_property
    def augments(self):
        return self._cards('augments')

    @cached_property
    def encounters(self):
        return self._cards('encounters')

    @cached_property
    def charms(self):
        return self._cards('charms')

    @cached_property
    def shop_cards(self):
        """Data descriptions keyed by their displayed name. Variants can share one card title."""
        return {card['name']: card['desc'] for card in self.charms if card['name']}

    @cached_property
    def shop_card_collection(self):
        # A collection exists when the trait describes collecting the set's special cards.
        return next((trait for trait in self.traits if 'collect all' in trait['desc'].lower()
                     and 'cannot be fielded' in trait['desc'].lower()), None)

    @cached_property
    def xp_object_sources(self):
        sources = {}
        for name in self.xp_objects:
            noun = re.match(r'[A-Za-z]+', name)
            if noun is None:
                continue
            for item in self.items:
                if re.search(rf'\bsummons? {noun[0]}s?\b[^.]*\bsell for XP\b', item['desc'], re.I):
                    sources[item['name']] = name
        return sources

    @cached_property
    def xp_objects(self):
        """Bench objects with their sale payout stated in the ability data."""
        objects = {}
        for unit in self.champions:
            if unit['shopUnit'] or not unit['name']:
                continue
            match = re.search(r'can be sold for (\d+) XP\b', unit['ability']['desc'])
            if match:
                objects[unit['name']] = (int(match[1]), f'Sell for {match[1]} XP.')
        return objects


@lru_cache(maxsize=2)
def _load(path, modified, size):
    return GameData(path)


def load(path=None, *, sources=SOURCES):
    """Read the newest local lookup, fetching it only when absent."""
    path = Path(path) if path is not None else latest_path(sources)
    stat = path.stat()
    return _load(path, stat.st_mtime_ns, stat.st_size)
