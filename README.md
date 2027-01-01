# TFT Harness

English | [简体中文](README.zh-CN.md) · [Setup](#running-it) · [Changelog](CHANGELOG.md)

**Let your AI play TFT while you get some work done.**

Connect a large language model (LLM) with a **subscription or API key**. In **Autoplay**, it plays a full game of Teamfight Tactics. The overlay explains each decision. [Watch a full game](https://youtu.be/9nVxyYfocRA)

- **Fixed comp (recommended).** Pick a [MetaTFT](https://www.metatft.com/comps) comp before the game. Start with one marked **S** in the launcher. The AI builds toward it from round one.
- **Flex (improving).** The AI picks a comp during the game. Until it commits, the overlay shows how likely it thinks each lineup is to be your final board.

Press <kbd>F7</kbd> to pause automatic actions. Play your way and use the AI’s decisions on screen as a guide.

## Benchmark

[![Average placement across five games each, lower is better. GPT-6.3 Astra 1.6, Claude Sonnet 5.6 3.4, Claude Opus 5.6 3.6, GPT-6.2 Sol 4.8, GPT-6.1 Terra 5.0 and Claude Haiku 5.5 6.6. The chart also shows individual finishes, HP by round, response times and estimated costs.](media/set19-results.png)](media/set19-results.png)

## In-game overlay

<p align="center">
  <img src="media/overlay.jpg" alt="A Set 19 game at 6-2 (Illbeats Draven, finished 1st) with the harness's four panels: the model's decision for the round, its target comp, each step as it is carried out, and its strategy for the game" width="100%">
</p>

## How it works

<p align="center">
  <img src="media/pipeline.svg" alt="Figure 1: (a) the pipeline: the harness reads the game from pixels, tracks units and carries out steps, confirming each one; the model gets structured game state as text and returns a plan, and looks up game and meta knowledge on demand. (b) One round: the executor's fixed order in the planning phase, and the next round's plan written during the fight" width="100%">
</p>

**Figure 1.** **(a)** The framework around the model under test: game state from pixels, the model interface, the
executor and the knowledge base. **(b)** One round: the planning phase runs in a fixed order (sells, board, items,
bench, roll-down), and during the fight the model writes the next round's plan.

- **State.** The harness tracks purchases, moves and sales, then checks the board against health bars and the trait panel. It reads unit names from text, except on the carousel, where it recognises champions by their appearance.
- **Questions.** The model is asked at each planning phase, at combat start, and at once when a timed choice appears
  (an augment, a choice screen, an anvil, the carousel). Each question includes the game state and any failed actions as text.
  Screenshots stay on your computer.
- **Plans.** The model answers in a structured format: what to sell, buy, level and roll, where each unit stands,
  which items go where. It can write the next round's plan ahead and set standing orders (buy these champions whenever
  they show up). Nothing fills in for a missing answer.
- **Execution.** In Autoplay, the harness checks each action on screen. After a sale, for example, it checks that gold increased and the slot is empty. It retries failed actions or reports them to the model.
- **Strategy and memory.** The model updates its strategy during each fight. At 4-3, a second conversation starts with a summary of the game so far.
- **Knowledge.** Game rules and data, patch notes and MetaTFT stats, refreshed before every game and looked up on
  demand.

<p align="center">
  <img src="media/panels.svg" alt="Figure 2: the four overlay panels: AI decision, Strategy, Target comp and Execution" width="100%">
</p>

**Figure 2.** The overlay: **(1)** the model's reasoning and decisions, **(2)** its strategy for the game, **(3)** the
comp it is building, **(4)** every step and whether it worked. Also at `localhost:8765`.

## Running it

Use Windows 10 or 11, Python 3.11, Git, Chrome or Edge, and the TFT client in English or Simplified Chinese.

```powershell
git clone https://github.com/fancy1026/tft-harness C:\tft-harness
cd C:\tft-harness
.\install.bat
```

**Claude, ChatGPT or API key.** For a subscription, sign in to Claude Code or Codex first. Run this command to start the launcher.

```powershell
.\.venv\Scripts\python tools\play.py
```

**Gemini via Antigravity.** Install the [Antigravity CLI](https://antigravity.google/cli) and run `agy` once to sign in. Gemini isn’t in the menu. Use this command instead.

```powershell
.\.venv\Scripts\python tools\play.py --model agy:gemini-4-neon
```

1. **Start Autoplay.** At the “Who plays?” prompt, enter `2`. The harness uses the game PC’s mouse and keyboard.
2. **Select a model if prompted.** The Antigravity command skips this step.
3. **Pick a fixed comp.** Type `list`, enter the number of an S-tier comp, then press Enter to confirm. You can also type a comp name, `random` for an S- or A-tier comp, or `flex` to let the AI choose.
4. **Queue and accept a game in the TFT client.** The harness backs up your display settings and switches TFT to borderless fullscreen.

Press <kbd>F7</kbd> again to resume Autoplay. Press <kbd>F8</kbd> to stop the harness and keep playing on your own.

<details>
<summary>Command-line examples and options</summary>

Use `--mode autoplay` to skip the “Who plays?” prompt and `--model` to skip the model menu.

```powershell
.\.venv\Scripts\python tools\play.py "Renegade Qiyana" --mode autoplay
.\.venv\Scripts\python tools\play.py flex --mode autoplay
```

- `--lang en` or `--lang zh` overrides the language detected from the Riot Client.
- `--effort low|medium|high` sets the model's reasoning effort.
- `--games 3` runs three games. Use `--auto-queue` for a Normal game or `--ranked` for a Ranked game.
- `--no-screenshots` disables screenshot recording. Prompts and replies are still saved in `runs/`.

</details>

## What’s next

- **Scouting.** Check opponents’ boards to see who’s contesting your comp and where their carries are standing.
- **Combat prediction.** Estimate your chances of winning a fight before it starts.

## License

The code is under the [MIT license](LICENSE). Game data and icons are downloaded from MetaTFT at install;
reference pictures cut from the game ship only as numeric fingerprints, except the four loot orb images in
`data/loot`. Those, the downloaded files and the screenshots in `media/` belong to Riot Games and are not covered by
the license.
