# Changelog

## v0.3.0 - Set 19 (patch 19.1, "Prismatic Tour") - 2026-12-10

Tested in Set 19 Normal games; the last one (Illbeats Draven, Gemini 4 Neon) finished 1st.

### Game data
- Community Dragon has no TFT data past Set 18. Champions, traits, items, augments and the reference files now come
  from MetaTFT's lookup data (`tft_player/gamedata.py`), and so does the patch check.
- XP from level 7 to 8 costs 60 again.
- The default comp is a Set 19 comp (Illbeats Draven).

### Added for Set 19
- **Reusable items.** Items the game tags as reusable (the Heartsteel Bias Selectors) are used by a drop and stay
  on the item bench. "Already your ..." counts as done. Items that share one picture are named only by their tooltip.
- **Special shop cards.** Shop cards that are not champions (Composer's Mystical Instruments) are read by name,
  shown to the model with their cost and text, and bought with `buy`. The collection count is in the state.
- **XP objects.** Objects that sell for XP (Bard's meeps) are recorded as what they are, not as champions.
- **Team slots** come from the trait text (Baron Nashor takes two).
- **Fielded at combat start.** Units the game fields for us when a fight starts are recorded, home and away.
- Collab traits and the two Akalis are told apart by the shop card.

### Removed (Set 18 only)
- Wisps: the Wisp shop roll and the "reroll for a Wisp" step. Both spent gold every game in Set 19 for nothing.
- Wisp, BFF rider, Alpha Mark, Elder Dragon and Riftbeast rules, and their prompt text. The system prompt has no
  Set 18 terms left.
- Set 18 trait choice texts (Primal Blessings, Coven) and board-hex notes (Blackthorn, Greenfather).
- Kept in a general form: drag-and-hold links between units, choice screens, units that take two team slots.

### Fixes from Set 19 Normal games
- A bought unit gets a bench slot only when its landing is seen. A merge is recorded once the star badge and the
  freed copies agree. Before, unseen landings could put a bought unit's name on another unit.
- After a give fails and the item stays on the bench, its slot's tooltip is read before the next drop.
- Bench reads are skipped on an away arena. Inactive "n / m" trait rows are read. Loot beams need a bright core,
  so arena props are not taken for loot.
- Bench arrivals need our health bar. Gives are checked on the target unit. Front-row drops use the hex's x.
- An emblem is given under the catalogue's spelling of its trait.

### Not handled yet
- No dedicated handling yet for the Manager spotlight hex, the True Damage side and Bling choices, the Illbeats
  Mixer, Beach Pop placeables or Boy Band clones. The model sees their trait text. Generic choice screens are
  answered by the model.
