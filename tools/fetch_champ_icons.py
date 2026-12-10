"""Cache MetaTFT champion portraits and trait and item icons for the overlay."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tft_player.gamedata import asset_name, icon_url, load
from tools.fetch_assets import fetch_png, item_icons


def save_icons(folder, rows):
    out = ROOT / 'data' / folder
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / '.metatft.json'
    try:
        previous = json.loads(manifest.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        previous = {}

    def fetch(row):
        name, url = row
        return fetch_png(out / f'{name}.png', url, refresh=previous.get(name) != url)

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, rows))
    manifest.write_text(json.dumps(dict(rows), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{folder}: {len(rows)} PNGs')


def main(data=None, icons=None):
    data = data or load()
    icons = icons or item_icons(data)
    portraits = [(c['name'].replace('/', ''), icon_url('champions', c['apiName']))
                 for c in data.champions if c['shopUnit']]
    save_icons('champ-icons', portraits)
    save_icons('trait-icons', [(asset_name(t['name']), icon_url('traits', t['icon']))
                               for t in data.traits if t.get('icon')])

    out = ROOT / 'data' / 'item-icons-overlay'
    out.mkdir(parents=True, exist_ok=True)
    for item in data.items:
        with Image.open(icons[item['icon'].lower()]) as image:
            image.thumbnail((40, 40))
            image.save(out / f"{asset_name(item['name'])}.png")
    print(f'item-icons-overlay: {len(data.items)} entries')


if __name__ == '__main__':
    main()
