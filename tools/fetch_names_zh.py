"""Chinese -> English names for the current set: units, traits, items and augments, paired by their game ID in
MetaTFT's English and Chinese lookups. The game client in Chinese shows these names; tft_player/lang.py turns what
the screen reads back into the English names everything else uses.

    python tools/fetch_names_zh.py            -> data/sources/names-zh.json
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'data' / 'sources' / 'names-zh.json'
EXTRA = ROOT / 'data' / 'sources' / 'names-zh-extra.json'      # spellings our games showed that no source lists
URL = 'https://data.metatft.com/lookups/{tft_set}_latest_{locale}.json'
CDRAGON = 'https://raw.communitydragon.org/latest/cdragon/tft/zh_my.json'
KINDS = ('units', 'traits', 'items', 'augments', 'armory_items')


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def simplified(text):
    """Traditional -> simplified characters with Windows' own conversion (LCMapStringEx, LCMAP_SIMPLIFIED_CHINESE)."""
    import ctypes
    f = ctypes.windll.kernel32.LCMapStringEx
    out = ctypes.create_unicode_buffer(len(text) * 2 + 1)
    n = f('zh-CN', 0x02000000, text, len(text), out, len(out), None, None, 0)
    return out.value[:n] if n else text


def build(tft_set):
    """The client's Simplified Chinese (zh_MY on the Oceania servers) mixes both translations: champion names as in
    mainland Chinese (zh_cn), augment and trait names as in Taiwan's (zh_tw), in simplified characters (2026-12-12:
    the client showed 生日团聚 and 超流行; zh_cn has 生日聚会 and 高能流行). All spellings go in."""
    en, cn, tw = (get(URL.format(tft_set=tft_set, locale=loc)) for loc in ('en_us', 'zh_cn', 'zh_tw'))
    names, shown = {}, {}
    # What our overlay shows: the Chinese server's own names (MetaTFT zh_cn) for every unit, trait, item and augment -
    # the owner, 2026-12-13: the client's zh_MY wording differs from the Chinese (CN) version players know. The
    # client's spellings below are still read (names), and fill only what zh_cn lacks.
    english = {x['apiName']: x['name'] for kind in KINDS for x in en.get(kind) or [] if x.get('name')}
    for kind in KINDS:
        for x in cn.get(kind) or []:
            name, api = (x.get('name') or '').strip(), x.get('apiName')
            if name and api in english and name != english[api]:
                shown.setdefault(english[api], name)
    # The client's own translation first: Community Dragon's zh_my has no sets past 18, but its item list (items and
    # augments, by game ID) still names what carried over (2026-12-12: 塔楼 The Tower, 木偶化 Dummify, in neither lookup)
    english = {x['apiName']: x['name'] for kind in KINDS for x in en.get(kind) or [] if x.get('name')}
    for x in get(CDRAGON).get('items') or []:
        name, api = (x.get('name') or '').strip(), x.get('apiName')
        if name and api in english and name != english[api]:
            names.setdefault(name, english[api])
            shown.setdefault(english[api], name)
    for zh in (cn, tw):
        for kind in KINDS:
            english = {x['apiName']: x['name'] for x in en.get(kind) or [] if x.get('name')}
            for x in zh.get(kind) or []:
                name, api = (x.get('name') or '').strip(), x.get('apiName')
                if not name or api not in english or name == english[api]:
                    continue
                for spelling in dict.fromkeys([name, simplified(name)]):
                    names.setdefault(spelling, english[api])   # the first wins: a unit before its trait
                shown.setdefault(english[api], simplified(name))       # only names zh_cn lacks
    return names, shown


def merged(old, names, shown):
    """The names file we have plus the new download: a spelling the sources no longer list stays readable (Community
    Dragon dropped 180 of them within Set 19). Where both have a spelling ours stays, unless its English name is no
    longer in the game (renamed by a patch)."""
    live = set(names.values())
    kept = {zh: en for zh, en in (old.get('names') or {}).items() if zh not in names or en in live}
    return kept | {zh: en for zh, en in names.items() if zh not in kept}, (old.get('shown') or {}) | shown


def main():
    from tft_player.gamedata import load
    tft_set = f'TFTSet{load().set}'
    names, shown = build(tft_set)
    old = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    if old.get('set') == tft_set:
        names, shown = merged(old, names, shown)
    extra = json.loads(EXTRA.read_text(encoding='utf-8')) if EXTRA.exists() else {}
    if extra.get('set') == tft_set:
        names |= extra['names']
    OUT.write_text(json.dumps(dict(set=tft_set, names=names, shown=shown), ensure_ascii=False, indent=1) + '\n',
                   encoding='utf-8')
    print(f'Chinese names: {len(names)} for {tft_set} -> {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
