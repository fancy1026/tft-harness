# TFT Harness（云顶之弈 AI 代理框架）

[English](README.md) | 简体中文

让大语言模型完整地玩一整局云顶之弈的代理框架。

**已更新至 S19（19.1 版本）。** 支持英文和简体中文游戏客户端，包括国服客户端。更新内容见 [CHANGELOG.md](CHANGELOG.md)（英文）。

**两种玩法**

1. **灵活变阵（Flex）——让 AI 自己决定。** AI 根据手上的棋子、装备和海克斯，判断当前哪些 MetaTFT 阵容最适合这一局。你可以在屏幕上实时看到它选择各套阵容的概率如何变化。即使已经确定了阵容，AI 仍然可以根据局势转阵。
2. **选一套你想学的阵容。** 从 [MetaTFT](https://www.metatft.com/comps) 选择一套阵容，AI 整局围绕这套阵容来打，并在屏幕上解释每一步的思路。你可以边看边学，了解它为什么这样玩。

- **自带模型。** Claude、ChatGPT，或任何有 API key 的模型：接上就能看它打得怎么样。
- **不绑版本。** 不写死任何策略。每局开始前都会加载最新的游戏数据和 MetaTFT 阵容数据，新版本无需改代码。
- **可解释。** 每个决策都附带理由，实时显示在游戏画面上；每次提问和回答都会保存。
- **中文界面。** 客户端是中文时，画面上的面板和 AI 的思路都用国服的叫法显示（心之钢、护卫、D牌……）。

<p align="center">
  <a href="https://youtu.be/vYaE6fcZ_3w"><img src="media/video-zh.jpg" alt="观看 AI 智能体打赢一整局云顶之弈" width="720"></a><br>
  <b>观看实战：</b>Claude Opus 5.5 打完一整局，拿下第 1 名（<a href="https://www.bilibili.com/video/BV16KS3zrE48">B站</a> · <a href="https://youtu.be/vYaE6fcZ_3w">YouTube</a> · <a href="https://youtu.be/9nVxyYfocRA">英文版</a>）
</p>

<p align="center">
  <img src="media/overlay.jpg" alt="S19 一局 6-2 的画面（Illbeats 德莱文，最终第 1 名）及框架的四个面板" width="100%">
</p>

**flex 模式怎么选阵容。** 下表是 S18 一局里 AI 自己给出的概率（阵容名同 MetaTFT）：一开始偏向 Azir，到 3-1 确定玩
Teemo。每行剩下的概率是它留给其他阵容的。

| 回合 | Invoker Teemo | Riftbeast Pebbles | Flora Fatalis Azir |
|---|---|---|---|
| 1-4 | 未列出 | 28% | **30%** |
| 2-2 | **30%** | 20% | 25% |
| 2-6 | **38%** | 24% | 13% |
| 3-1 | **55%，确定** | 35% | 5% |

## 怎么运行

需要 Windows 10 或 11、云顶之弈客户端（中文或英文均可）、Python 3.11、Chrome 或 Edge。用订阅的话，需要安装并登录
Claude Code、Codex 或 Antigravity。每局开始前框架会把游戏设为无边框全屏（原设置会备份）。

```powershell
git clone https://github.com/fancy1026/tft-harness C:\tft-harness
cd C:\tft-harness
.\install.bat
.venv\Scripts\python tools\play.py
```

`play.py` 会问你用哪个模型、哪种模式：输入 `flex`，或 [metatft.com/comps](https://www.metatft.com/comps) 上的阵容名
（`random` 会随机选一套）。也可以直接指定：

```powershell
.venv\Scripts\python tools\play.py flex --model claude:claude-opus-5-5 --lang zh                # flex：AI 自己选阵容
.venv\Scripts\python tools\play.py "Illbeats Draven" --model claude:claude-opus-5-5 --lang zh   # Claude 订阅
.venv\Scripts\python tools\play.py "Illbeats Draven" --model codex:gpt-6.1-sol --lang zh        # ChatGPT 订阅
.venv\Scripts\python tools\play.py "Illbeats Draven" --model agy:gemini-4-neon --lang zh        # Antigravity（Gemini）
```

然后**自己在客户端里排队、接受对局**（任何模式都行），对局开始后框架自动接管。

- `--lang zh`：中文客户端。用 Riot 客户端时会自动识别语言；国服客户端请加上这个参数。
- **F7** 随时切换由谁操作（你操作、AI 在屏幕上给建议，或由 AI 操作），**F8** 关闭全部。
- 每局都保存在 `runs/` 里，包括每次提问、回答和截图。

**国服说明：** 游戏内的识别（商店、羁绊、装备、海克斯、回合）已用国服的中文名称和国服对局录像验证过。
国服的反作弊是否允许框架操作鼠标还没有在国服实测过，欢迎试用并反馈。

## 许可证

MIT
