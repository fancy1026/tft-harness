"""Objective patch-note corrections for fields the local game snapshot has not caught up with."""
import hashlib
import json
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


def with_note(kind, name, text):
    patch = current_overrides()
    note = patch.get(kind, {}).get(name, '')
    return text + (f" Patch {patch['patch']}: {note}" if note else '')
