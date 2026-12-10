"""Install the current MetaTFT lookup, factual catalogue and icon banks."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tft_player.gamedata import get, icon_url, item_category, load


def fetch_png(path, url, *, refresh=False):
    if refresh or not path.exists():
        raw = get(url, timeout=45)
        if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError(f'Expected a PNG from {url}')
        path.write_bytes(raw)
    return path


def item_icons(data):
    """Write a manifest and cache each distinct icon, including the armory items."""
    folder = ROOT / 'data' / 'item-assets'
    folder.mkdir(parents=True, exist_ok=True)
    jobs = {it['icon'].lower(): icon_url('items', it['icon']) for it in data.items}
    with ThreadPoolExecutor(max_workers=10) as pool:
        paths = dict(zip(jobs, pool.map(lambda key: fetch_png(folder / f'{key}.png', jobs[key]), jobs)))
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    rows = []
    for it in sorted(data.items, key=lambda item: (item['name'].casefold(), item['apiName'])):
        icon = it['icon'].lower()
        rows.append(dict(name=it['name'], api_name=it['apiName'], category=item_category(it),
                         components=it['composition'], tags=it['tags'], path=paths[icon].name,
                         url=jobs[icon], sha256=hashes[icon]))
    (folder / 'catalogue.json').write_text(json.dumps(dict(set=data.set, source=data.path.name, items=rows),
                                                      ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'item icons: {len(rows)} catalogue entries, {len(paths)} distinct PNGs')
    return paths


def main():
    from tools import build_factual_catalogue, build_radiant_icons, fetch_champ_icons

    data = load()
    build_factual_catalogue.main(data.path)
    icons = item_icons(data)
    build_radiant_icons.build(data, icons)
    fetch_champ_icons.main(data, icons)


if __name__ == '__main__':
    main()
