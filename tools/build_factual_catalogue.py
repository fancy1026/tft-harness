"""Build the factual catalogue from the newest local MetaTFT lookup or a supplied snapshot."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tft_player.gamedata import SNAPSHOT, catalogue_path, load


def main(source=None):
    data = load(source)
    champions = {}
    for unit in data.champions:
        if unit['shopUnit']:
            ability = unit['ability']
            champions[unit['name']] = dict(
                source_name=unit['source_name'], api_name=unit['apiName'], base_cost=unit['cost'],
                shopUnit=True, shop_tier=unit.get('shopTier') or unit['cost'], pool_count=unit.get('poolCount'),
                traits=unit['traits'], role=unit['role'], stats=unit['stats'], unlock=unit['unlock'],
                ability=dict(name=ability['name'], description=ability['desc']))
    traits = {t['name']: dict(description=t['desc'], thresholds=[n for n, _ in t['effects']],
                             effects=t['effects'], type=t.get('type'), api_name=t['apiName'])
              for t in data.traits}
    augments = {}
    for augment in data.augments:
        augments.setdefault(augment['name'], []).append(dict(
            api_name=augment['apiName'], description=augment['desc'],
            rarity=augment.get('rarity'), tags=augment.get('tags') or []))
    snapshot = SNAPSHOT.fullmatch(data.path.name)
    result = dict(
        set=data.set, source_file=(data.path.relative_to(ROOT).as_posix() if data.path.is_relative_to(ROOT) else str(data.path)), source_sha256=hashlib.sha256(data.path.read_bytes()).hexdigest(),
        source_date=snapshot[2] if snapshot else None, source_generated=data.raw['_metadata'].get('generated'),
        live_patch_verified=False, champions=champions, traits=traits, augments=augments)
    path = catalogue_path(data.set)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(champions=len(champions), traits=len(traits),
                          non_unique_traits=sum(t['type'] != 'unique' for t in traits.values()),
                          augments=len(augments), path=str(path))))
    return path


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
