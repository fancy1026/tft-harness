"""Build the Radiant reference bank from MetaTFT's current game lookup."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.fetch_assets import item_icons
from tft_player.gamedata import icon_url, item_category, load


def build(data=None, icons=None):
    data = data or load()
    icons = icons or item_icons(data)
    out = ROOT / 'tft_player/assets/radiant-items'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in sorted(data.items, key=lambda it: it['name']):
        if item_category(item) != 'radiant':
            continue
        name, icon = item['name'], item['icon'].lower()
        source = icons[icon]
        path = out / source.name
        shutil.copyfile(source, path)
        same = sorted({it['name'] for it in data.items if it['icon'].lower() == icon and it['name'] != name})
        rows.append(dict(name=name, api_name=item['apiName'], file=path.name, url=icon_url('items', item['icon']),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(), shared_with=same))
    (out / 'catalogue.json').write_text(json.dumps(dict(source=data.path.name, items=rows), ensure_ascii=False,
                                                   indent=2) + '\n', encoding='utf-8')
    print(f'{len(rows)} Radiant names; {sum(bool(r["shared_with"]) for r in rows)} share icon art')


if __name__ == '__main__':
    build()
