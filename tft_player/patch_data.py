"""Objective patch-note corrections for fields the local game snapshot has not caught up with."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from tft_player.gamedata import latest_path

DATA = Path(__file__).resolve().parents[1] / 'data'


@lru_cache(maxsize=1)
def current_overrides(snapshot=None):
    path = DATA / 'current-patch.json'
    if not path.exists():
        return {}
    patch = json.loads(path.read_text(encoding='utf-8'))
    # A new snapshot requires another audit; do not silently apply these corrections to it.
    snapshot = snapshot or latest_path()
    checksum = patch.get('snapshot_sha256')
    if checksum:
        return patch if hashlib.sha256(snapshot.read_bytes()).hexdigest() == checksum else {}
    return patch if snapshot.name == patch['snapshot'] else {}


def data_source():
    """Which patch and day the game data is from, and what it lacks: one or two sentences for the model. The live
    patch is the one MetaTFT named when its comps were downloaded (tools/fetch_meta.py)."""
    from tft_player.gamedata import load
    from tft_player.meta import META
    data, notes = load(), current_overrides()
    out = (f"Champion, trait, item, augment and encounter data: game files of patch {data.patch}, "
           f"made on {str(data.raw['_metadata'].get('generated') or '?')[:10]}")
    known = data.patch or ''
    if notes:
        out += f"; Riot's changes up to patch {notes['patch']} ({notes.get('date', 'no date')}) are added as notes"
        known = notes['patch']
    out += '.'
    order = lambda p: ([int(n) for n in re.findall(r'\d+', p)], re.sub(r'[^a-z]', '', p))
    live = str(META.patch or '')
    if live and order(live) > order(known):
        out += f' The game is on patch {live}: what changed after {known} is not in this data.'
    if live:
        out += f' MetaTFT comps, builds and tiers: patch {live}, downloaded on {str(META.fetched_at or "?")[:10]}.'
    return out


def with_note(kind, name, text):
    patch = current_overrides()
    note = patch.get(kind, {}).get(name, '')
    return text + (f" Patch {patch['patch']}: {note}" if note else '')
