"""Build plain-text model references from the local MetaTFT lookup and Riot patch notes."""

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tft_player.gamedata import SOURCES, item_category, item_name, load
from tft_player.patch_data import data_source, with_note

OUT = ROOT / 'data' / 'reference'


def patch_version(path):
    return tuple(int(n) for n in re.findall(r'\d+', path.stem))


def patch_lines(patches, data_date, data_patch=''):
    """Mark the latest patch current independently of snapshot dates; date older patch history separately. Game data
    of a later patch than our newest notes leaves no notes current."""
    out = ''
    current = max(patches, key=patch_version) if patches else None
    if current and tuple(int(n) for n in re.findall(r'\d+', data_patch or '')) > patch_version(current):
        out += f'- No change list for patch {data_patch}: the files below already hold its numbers.\n'
        current = None
    for p in patches:
        head = p.read_text(encoding='utf-8').split('\n', 1)[0]
        newer = max(re.findall(r'\d{4}-\d{2}-\d{2}', head) or ['']) > data_date
        status = ('newer than the files below where they differ' if newer
                  else 'already in the game data below')
        if p == current:
            status = ('current patch; authoritative where the files below differ'
                      if not newer else status + '; current patch')
        elif current and patch_version(p)[0] != patch_version(current)[0]:
            status = 'previous set (history)'
        elif not newer:
            status += ' (history)'
        out += f'- {p.name} - patch {p.stem[6:]} changes; {status}\n'
    return out


MECHANICS = """# Game mechanics (Set {set_number})

"Seen" means read on screen in our own Set 19 games. Pool sizes are from the game data.

## Rounds
- Stage 1 is against monsters (PvE) and pays loot. From stage 2 each stage is rounds x-1 to x-7:
  player fights, one carousel (x-4) and a monster round (x-7) that drops loot.
- Opening encounter at 1-1. Carousels start at 2-4, then x-4 each stage. Lowest HP picks first.
- Carousels with only 2-costs (Stage 2) or only 3-costs (Stage 3) are not in this set. One with more
  5-costs can come from Stage 4 on (Riot, 19.1).
- Stage 1 minions no longer give one-component openers. Training Dummy starts at 650 HP.
- Augment choices at 2-1 and 3-2 (seen) and 4-2. Three options, each rerollable once (seen).
- Planning phase: 30 seconds; 50 on the augment rounds; 20 on 1-4 and the monster rounds x-7; 15 on
  1-3 (seen). A carousel round has none.
- Losing a player fight costs HP: 2 in stage 2, 6 in stage 3, 7 in stage 4, 10 in stage 5, 12 in stage 6,
  17 in stage 7, plus 1 for each surviving enemy unit (littlebuddybot.com, patch 19.2b). Winning
  costs nothing. Out at 0 HP.

## Gold
- Round income: 1-2: 2, 1-3: 2, 1-4: 3, 2-1: 4, then 5 gold every round.
- Interest: +1 per 10 gold held (counted before the round income), up to +5 at 50 gold.
- PvP win: +1 gold. PvP loss: 0.
- Streak bonus (wins or losses in a row): 2 to 4 in a row +1, 5 in a row +2, 6 or more +3 (seen).
  The streak number is on screen next to the gold (a blue flame = loss streak, orange = win).

## Level and XP
- Buying XP: 4 gold for 4 XP. Each planning phase starts with 2 free XP from 1-4 on (seen); a carousel round
  gives none.
- XP needed to reach each level: 3: 2, 4: 6, 5: 10, 6: 20, 7: 36, 8: 60, 9: 68, 10: 68.
  (Seen in our games.) The Cheaper Levels encounter takes 2 off each.
- Level = the number of units you can field.

## Shop
- 5 cards. Rerolling costs 2 gold. A new shop comes each round unless locked.
- Odds by level (1/2/3/4/5-cost %): L1 100/0/0/0/0, L2 100/0/0/0/0 (seen), L3 75/25/0/0/0,
  L4 55/30/15/0/0, L5 45/33/20/2/0 (also seen on screen), L6 30/40/25/5/0, L7 16/30/43/10/1,
  L8 15/20/32/30/3, L9 10/17/25/33/15, L10 5/10/20/40/25.
- Copies of each champion in the shared pool: 1-cost 30, 2-cost 25, 3-cost 18, 4-cost 10,
  Legendary 9 (including 7-costs). Copies other players hold are not in your shops.
- An unlockable appears in the rightmost slot on the next reroll after meeting its condition.
  Unlocked players share its pool. Leaving it unbought without owning one reduces its appearance
  rate to as little as 20% of normal. Buying one restores its rate.
- For 4- and 5-cost unlockables, after you hold three copies, odds are reduced when fewer
  than four players have unlocked that unit. See champions.md for unlock conditions.

## Units
- Three copies at the same star level merge into the next star; a buy that completes a set
  merges at once, even with a full bench.
- Selling: a 1-star returns its cost. A 2- or 3-star returns the gold of all its copies minus 1
  (e.g. a 3-cost 2-star sells for 8), except 1-cost units, which return the full amount.
- Bench: 9 slots. Board: rows 0-3 (row 0 is the back row next to the bench, row 3 the front row
  facing the enemy), columns 0-6 left to right. Bench units don't fight or count for traits.

## Traits
- Most traits count unique champions. K/DA, for example, counts their total star levels.
- Prismatic Trait Quest augments unlock the top breakpoints of Heartsteel, Ionic Spark,
  K/DA, Pentakill and True Damage.
- Breakpoints and effects: traits.md. Emblems add a trait to the unit holding them.

## Items
- Components come from loot and carousels. A second component on a unit holding one combines
  them (recipes: items.md). A unit holds at most three items. Selling a unit returns its items.

"""


def cells(*values):
    return '| ' + ' | '.join(str(v).replace('|', '&#124;') if v is not None else '-' for v in values) + ' |'


def champions_text(data):
    lines = ['# Champions', '', 'Ability values are shown by star level. ? marks values unavailable in the lookup.', '',
             cells('Champion', 'Cost', 'Traits', 'Range', 'HP', 'Armor', 'Ability', 'Unlock'),
             '|---|---|---|---|---|---|---|---|']
    roster = (unit for unit in data.champions if unit['shopUnit'])
    for unit in sorted(roster, key=lambda c: (c['cost'], c['name'])):
        stats, ability = unit['stats'], unit['ability']
        unlock = unit['unlock']
        requirement = ''
        if unlock:
            level = f"Level {unlock['levelRequired']}. " if unlock['levelRequired'] else ''
            requirement = level + unlock['conditions']
        desc = with_note('champions', unit['name'], ability['desc'])
        lines.append(cells(unit['name'], unit['cost'], ', '.join(unit['traits']), stats.get('range'),
                           stats.get('hp'), stats.get('armor'), f"{ability['name']}. {desc}", requirement))
    return '\n'.join(lines)


def traits_text(data):
    from tft_player.trait_text import trait_effects

    lines = ['# Traits', '']
    for trait in sorted(data.traits, key=lambda t: (t.get('type') == 'unique', t['name'])):
        name = trait['name']
        lines += [f'## {name}', trait_effects(name), '']
    return '\n'.join(lines)


def items_text(data):
    lines = ['# Items']
    for category in ('component', 'completed', 'emblem', 'radiant', 'artifact', 'support', 'consumable', 'special'):
        lines += ['', f'## {category.title()} items', '',
                  cells('Item', 'Recipe', 'Stats', 'Effect'), '|---|---|---|---|']
        for item in sorted(data.items, key=lambda i: i['name']):
            if item_category(item) == category:
                lines.append(cells(item['name'], ' + '.join(item['composition']), item['statLine'],
                                   with_note('items', item['name'], item['desc'])))
    return '\n'.join(lines)


def emblems_data(data):
    """Recipes and recipe-less emblems used in planning prompts."""
    return {it['name']: [item_name(part) for part in it['composition']] or None
            for it in data.items if item_category(it) == 'emblem'}


def cards_text(title, cards):
    lines = [f'# {title}', '', cells('Name', 'Description'), '|---|---|']
    lines.extend(cells(c['name'], c['desc']) for c in sorted(cards, key=lambda row: row['name']))
    return '\n'.join(lines)


def augments_text(data, meta=None):
    lines = ['# Augments', '', cells('Augment', 'Tier', 'Rarity', 'Description'), '|---|---|---|---|']
    for row in sorted(data.augments, key=lambda a: (a['name'], a['apiName'])):
        rating = meta.augments.get(row['name'], {}) if meta else {}
        lines.append(cells(row['name'], rating.get('tier'), row.get('rarity'),
                           with_note('augments', row['name'], row['desc'])))
    return '\n'.join(lines)


def clear_generated_reference(out):
    # Preserve the audited capability table across factual reference rebuilds.
    for path in out.glob('*.md'):
        if path.name in {'README.md', 'game-mechanics.md', 'wisps.md', 'champions.md', 'traits.md',
                         'items.md', 'augments.md', 'encounters.md', 'charms.md'} or path.name.startswith('patch-'):
            path.unlink()
    for path in (out / 'metatft' / 'comps').glob('*.md'):
        path.unlink()
    (out / 'metatft' / 'comps.md').unlink(missing_ok=True)


def tooltip(name):
    from tft_player.catalog import CATALOG

    return not CATALOG.unit(name) and (len(name.split()) > 4 or name.rstrip()[-1:] in '!.?')


def comp_pages(META, w):
    from tft_player.catalog import CATALOG

    lines = ['# MetaTFT comps', '', 'Average placement is over ranked Platinum+ games in the last 3 days (lower is better).',
             '', '| Id | Comp | Avg place | Games | Levelling | Units | Carries |', '|---|---|---|---|---|---|---|']
    for c in sorted(META.comps.values(), key=lambda c: c.avg or 9):
        lines.append(f"| {c.id} | {c.name} | {c.avg} | {c.games} | {c.levelling} | {', '.join(c.units)} | {', '.join(c.carries)} |")
        g = c.guide or {}
        page = [f'# {c.name} ({c.id})', '', f'Avg place {c.avg} over {c.games} games; levelling: {c.levelling}',
                f"Units: {', '.join(c.units)}; carries: {', '.join(c.carries)}", '']
        if g.get('levels'):
            page += ['## Levelling (stage -> level)', ', '.join(f'{st}: {lv}' for st, lv in g['levels']), '']
        if g.get('final'):
            page += ['## Final boards']
            for lv, boards in sorted(g['final'].items(), key=lambda x: int(x[0])):
                for b in boards:
                    page.append(f"- level {lv}: {', '.join(b['units'])} (avg {b['avg']}, {b['games']} games)")
            page.append('')
        # MetaTFT's board also lists a tooltip ("Drag a Sprykin over BFF and hold to set them as the rider!") as a
        # unit: dropped; other names the game data has no champion for are board objects (The Tower, Lifebloom)
        if g.get('positions'):
            page += ['## Positions (most played hexes; row 0 = back row)',
                     *[f'- {u}{"" if CATALOG.unit(u) else " (not a champion: a board object)"}: '
                       + ', '.join(f'({r},{col})' for r, col in h) for u, h in g['positions'].items() if not tooltip(u)], '']
        if g.get('stars'):
            page += ['## Star levels most played', *[f'- {u}: {s}-star' for u, s in g['stars'].items() if not tooltip(u)], '']
        if c.builds:
            page += ['## Item builds (best average placement)']
            for u, bs in c.builds.items():
                for b in bs:
                    page.append(f"- {u}: {' + '.join(b['items'])} (avg {b['avg']:.2f}, {b['games']} games)")
            page.append('')
        if g.get('items'):
            page += ['## Most played items', ', '.join(g['items']), '']
        if g.get('traits'):
            page += ['## Trait level -> avg place', *[f'- {t}' for t in g['traits']], '']
        if c.augments:
            page += ['## Augment tiers for this comp', ', '.join(f'{a}: {t}' for a, t in c.augments.items()), '']
        if g.get('pro_notes'):
            page += ['## Pro notes', *[f'- {n}' for n in g['pro_notes']], '']
        (OUT / 'metatft' / 'comps' / f'{c.id}.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    w('metatft/comps.md', '\n'.join(lines))


def main():
    from tools import build_factual_catalogue

    data = load()
    build_factual_catalogue.main(data.path)
    from tft_player.meta import META

    generated = data.raw['_metadata'].get('generated') or ''
    patches = sorted(SOURCES.glob('patch-*.md'), key=patch_version)
    meta_current = str(META.patch or '').split('.', 1)[0].strip() == str(data.set)
    clear_generated_reference(OUT)
    (OUT / 'metatft' / 'comps').mkdir(parents=True, exist_ok=True)

    def write(name, text):
        (OUT / name).write_text(text.strip() + '\n', encoding='utf-8')

    for patch in patches:
        shutil.copyfile(patch, OUT / patch.name)
    meta_summary = ('See metatft/comps.md for the current ranked comp snapshot.' if meta_current
                    else 'The local MetaTFT ranked comp snapshot belongs to an earlier set.')
    write('README.md', f"""# Reference files - TFT Set {data.set}

{data_source()}

{patch_lines(patches, generated[:10], data.patch)}
MetaTFT game lookup {data.path.name}, generated {generated}.
- game-mechanics.md covers rounds, economy, shop, unlocks, units and items.
- champions.md covers shop champions, traits, stats, abilities and unlock conditions.
- traits.md covers all trait effects and breakpoints.
- items.md covers all item categories, recipes, stats and effects.
- augments.md lists augment effects and rarities.
- encounters.md and charms.md list encounter and charm effects.

{meta_summary}
""")
    write('game-mechanics.md', MECHANICS.format(set_number=data.set))
    write('champions.md', champions_text(data))
    write('traits.md', traits_text(data))
    write('items.md', items_text(data))
    write('augments.md', augments_text(data, META if meta_current else None))
    write('encounters.md', cards_text('Encounters', data.encounters))
    write('charms.md', cards_text('Charms', data.charms))
    (ROOT / 'data' / f'emblems-{data.set}.json').write_text(
        json.dumps({'source': data.path.name, 'emblems': emblems_data(data)}, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')
    if meta_current:
        comp_pages(META, write)
    print(f'Set {data.set} reference: {len(list(OUT.rglob("*.md")))} Markdown files')


if __name__ == '__main__':
    main()
