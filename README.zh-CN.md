# TFT Harness（云顶之弈 AI 代理框架）

[English](README.md) | 简体中文

让大语言模型完整地玩一整局云顶之弈的代理框架。

**已更新至 S19（19.1 版本）。** 支持英文和简体中文游戏客户端，包括国服客户端。更新内容见 [CHANGELOG.md](CHANGELOG.md)（英文）。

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

## 怎么运行

需要 Windows 10 或 11、云顶之弈客户端（中文或英文均可）、Python 3.11、Chrome 或 Edge。用订阅的话，需要安装并登录
Claude Code、Codex 或 Antigravity。每局开始前框架会把游戏设为无边框全屏（原设置会备份）。

```powershell
git clone https://github.com/fancy1026/tft-harness C:\tft-harness
cd C:\tft-harness
.\install.bat
.venv\Scripts\python tools\play.py
```

`play.py` 会问你用哪个模型、玩哪套阵容（[metatft.com/comps](https://www.metatft.com/comps) 上的阵容名，或
`random`）。也可以直接指定：

```powershell
.venv\Scripts\python tools\play.py "Illbeats Draven" --model claude:claude-opus-5-5 --lang zh   # Claude 订阅
.venv\Scripts\python tools\play.py "Illbeats Draven" --model codex:gpt-6.1-sol --lang zh        # ChatGPT 订阅
.venv\Scripts\python tools\play.py "Illbeats Draven" --model agy:gemini-4-neon --lang zh        # Antigravity（Gemini）
```

然后**自己在客户端里排队、接受对局**（任何模式都行），对局开始后框架自动接管。

- `--lang zh`：中文客户端。用 Riot 客户端时会自动识别语言；国服客户端请加上这个参数。
- **F7** 暂停，**F8** 停止所有操作。
- 每局都保存在 `runs/` 里，包括每次提问、回答和截图。

**国服说明：** 游戏内的识别（商店、羁绊、装备、海克斯、回合）已用国服的中文名称和国服对局录像验证过。
国服的反作弊是否允许框架操作鼠标还没有在国服实测过，欢迎试用并反馈。

## 许可证

MIT
