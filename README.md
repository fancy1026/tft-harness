# TFT Harness

English | [简体中文](README.zh-CN.md)

An agent harness for language models to play full games of Teamfight Tactics.

**Updated for Set 19** (patch 19.1). Plays with the game client in English or Simplified Chinese. What changed:
[CHANGELOG.md](CHANGELOG.md).

**Two ways to play**

1. **Flex — let the AI decide.** The AI evaluates which MetaTFT comps best fit its units, items and augments. Watch it
   update its probabilities on screen as the game unfolds. Once it commits to a comp, it can still pivot if
   circumstances change.
2. **Learn a comp of your choice.** Pick any comp from [MetaTFT](https://www.metatft.com/comps). The AI plays it throughout
   the game, explaining its decisions on screen so you can follow what it does and why.

- **Bring your own model.** Claude, ChatGPT, or any model with an API key: plug it in and see how well it plays.
- **Patch-agnostic.** No strategy is hard-coded. The latest game data and meta stats load before every game, so a new
  patch needs no code change.
- **Interpretable.** Every decision comes with its reason, shown live over the game, and every prompt and answer is
  saved.

<p align="center">
  <a href="https://youtu.be/9nVxyYfocRA"><img src="media/video-en.jpg" alt="Watch the AI agent win a full TFT game" width="720"></a><br>
  <b>Watch it play:</b> a full game, 1st place, with Claude Opus 5.5
</p>

<p align="center">
  <img src="media/overlay.jpg" alt="A Set 19 game at 6-2 (Illbeats Draven, finished 1st) with the harness's four panels: the model's decision for the round, its target comp, each step as it is carried out, and its strategy for the game" width="100%">
</p>

## How it works

<p align="center">
  <img src="media/pipeline.svg" alt="Figure 1: (a) the pipeline: the harness reads the game from pixels, tracks units and carries out steps, confirming each one; the model gets state text plus a screenshot and returns a plan, and looks up game and meta knowledge on demand. (b) One round: the executor's fixed order in the planning phase, and the next round's plan written during the fight" width="100%">
</p>

**Figure 1.** **(a)** The framework around the model under test: game state from pixels, the model interface, the
executor and the knowledge base. **(b)** One round: the planning phase runs in a fixed order (sells, board, items,
bench, roll-down), and during the fight the model writes the next round's plan.

- **State.** The game is read from the screen. Every unit is tracked from the framework's own buys, moves and sells
  and checked against the screen (health bars, the trait panel); a unit's name comes from text, never from guessing a
  picture.
- **Questions.** The model is asked at each planning phase, at combat start, and at once when a timed choice appears
  (an augment, a choice screen, an anvil, the carousel). Each question carries the state, a screenshot and what the last plan
  failed to do.
- **Plans.** The model answers in a structured format: what to sell, buy, level and roll, where each unit stands,
  which items go where. It can write the next round's plan ahead and set standing orders (buy these champions whenever
  they show up). Nothing fills in for a missing answer.
- **Execution.** One action at a time: check that it still fits the game, act, confirm the effect on screen (a sell:
  the gold went up, the slot is empty). A step that does not take is retried, or reported back to the model.
- **Strategy and memory.** Before the game the model reads its comp and writes a strategy for the game, revised at
  every fight. Each stage starts a new conversation with a digest of the earlier ones.
- **Knowledge.** Game rules and data, patch notes and MetaTFT stats, refreshed before every game and looked up on
  demand.

<p align="center">
  <img src="media/panels.svg" alt="Figure 2: the four overlay panels: AI decision, Strategy, Target comp and Execution" width="100%">
</p>

**Figure 2.** The overlay: **(1)** the model's reasoning and decisions, **(2)** its strategy for the game, **(3)** the
comp it is building, **(4)** every step and whether it worked. Also at `localhost:8765`.

**How flex mode chooses a comp.** The LLM's own odds in one Set 18 game. It started out leaning towards Azir and
committed to Teemo at 3-1. The rest of each row is its share for other comps.

| Round | Invoker Teemo | Riftbeast Pebbles | Flora Fatalis Azir |
|---|---|---|---|
| 1-4 | not listed | 28% | **30%** |
| 2-2 | **30%** | 20% | 25% |
| 2-6 | **38%** | 24% | 13% |
| 3-1 | **55%, commits** | 35% | 5% |

## Benchmark

**Set 19 (patch 19.1).** 15 Normal games, five per model.

| Model (effort) | Places | Avg place |
|---|---|---|
| Gemini 4 Neon (medium) | 2, 2, 3, 3, 1 | **2.20** |
| Claude Opus 5.5 (medium) | 5, 4, 2, 3, 2 | **3.20** |
| GPT-6-Luna (medium) | 3, 8, 6, 5, 4 | **5.20** |

**Set 18.** 30 Ranked games: six models, each at its vendor's default effort, played the same five comps in the same order. Games
stopped by a harness or system fault are left out. Rounds 4-5 ran on TFT patch 16.21.

| Model (effort) | Lunar Aphelios | Flora Fatalis Azir | Riftbeast Pebbles | Invoker Teemo Alistar | Vanguard Morgana | Avg place | Plan answer, median | Cost / game |
|---|---|---|---|---|---|---|---|---|
| GPT-6.1-Sol (low) | 6 | 4 | 8 | 5 | 4 | **5.40** | 16.1 s | ~$1.46 |
| GPT-6-Astra (medium) | 7 | 7 | 3 | 6 | 5 | **5.60** | 16.7 s | ~$7.70 |
| Claude Opus 5.5 (medium) | 6 | 5 | 7 | 7 | 3 | **5.60** | 7.1 s | $4.48 |
| Claude Sonnet 5.5 (medium) | 7 | 4 | 8 | 6 | 5 | **6.00** | 4.7 s | $2.16 |
| Claude Haiku 5.5 (medium) | 8 | 6 | 8 | 5 | 7 | **6.80** | 6.1 s | $0.82 |
| GPT-6-Luna (medium) | 8 | 7 | 6 | 7 | 7 | **7.00** | 16.6 s | ~$0.10 |

## Running it

Windows 10 or 11, TFT in English or Simplified Chinese, Python 3.11, Chrome or Edge, and
for a subscription Claude Code, Codex or Antigravity installed and logged in. Before each match the harness sets TFT to borderless
fullscreen (your settings are backed up).

```powershell
git clone https://github.com/fancy1026/tft-harness C:\tft-harness
cd C:\tft-harness
.\install.bat
.venv\Scripts\python tools\play.py
```

`play.py` asks for the model and the mode: type `flex`, or the name of a comp from
[metatft.com/comps](https://www.metatft.com/comps) (`random` picks one for you). To name them directly:

```powershell
.venv\Scripts\python tools\play.py flex --model claude:claude-opus-5-5                # flex: the LLM chooses the comp
.venv\Scripts\python tools\play.py "Illbeats Draven" --model claude:claude-opus-5-5   # Claude subscription
.venv\Scripts\python tools\play.py "Illbeats Draven" --model codex:gpt-6.1-sol        # ChatGPT subscription
.venv\Scripts\python tools\play.py "Illbeats Draven" --model agy:gemini-4-neon        # Antigravity (Gemini)
.venv\Scripts\python tools\play.py "Illbeats Draven" --model openrouter:<model id>    # API key: claude-key:, openai:, openrouter:
```

Then queue and accept in the TFT client yourself, in any mode: the harness takes over when the game starts
(`--auto-queue` queues a Normal game by itself, `--ranked` a Ranked one). This also works on the Chinese server's
client; `--lang zh` or `--lang en` sets the language when it is not read from the Riot Client.

An API key is asked for once. `--effort
low|medium|high` sets how much the model reasons; `--games 3`, `--no-screenshots` are optional. **F7**
switches who plays at any time - you, with the AI advising on screen, or the AI - and **F8** turns everything off. Each game is saved in `runs/` with every prompt, answer and screenshot.

## License

The code is under the [MIT license](LICENSE). Game data and icons are downloaded from MetaTFT at install;
reference pictures cut from the game ship only as numeric fingerprints, except the four loot orb images in
`data/loot`. Those, the downloaded files and the screenshots in `media/` belong to Riot Games and are not covered by
the license.
