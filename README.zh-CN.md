# TFT Harness（云顶之弈 AI 代理框架）

[English](README.md) | 简体中文 · [怎么运行](#怎么运行) · [更新日志](CHANGELOG.md)

**你忙你的，让 AI 替你下棋。**

用 **订阅服务或 API 密钥** 接入大语言模型（LLM）。在 **自动模式（Autoplay）** 下，AI 会替你打完整局云顶之弈。悬浮窗会实时显示它在做什么、为什么这么做。[观看完整对局](https://www.bilibili.com/video/BV16KS3zrE48)

- **固定阵容（推荐）。** 开局前选一套 [MetaTFT](https://www.metatft.com/comps) 阵容，建议优先选启动器里标有 **S** 的阵容。AI 从第一回合起就以它为目标。
- **Flex（改进中）。** AI 会估算最终采用每套候选阵容的概率。你可以在屏幕上看到这些概率的变化，直到 AI 选定目标阵容。

按 <kbd>F7</kbd> 暂停自动操作。你可以按自己的思路玩，屏幕上仍会显示 AI 的决策供你参考。

## 模型对比

[![每个模型打 5 局，平均名次越低越好。GPT-6.3 Astra 1.6，Claude Sonnet 5.6 3.4，Claude Opus 5.6 3.6，GPT-6.2 Sol 4.8，GPT-6.1 Terra 5.0，Claude Haiku 5.5 6.6。图中还列出每局名次、逐回合血量、响应时间和每局费用估算。](media/set19-results.png)](media/set19-results.png)

## 游戏悬浮窗

<p align="center">
  <img src="media/overlay.jpg" alt="S19 一局 6-2 的画面（Illbeats 德莱文，最终第 1 名）及框架的四个面板" width="100%">
</p>

## 怎么运行

需要 Windows 10 或 11、Python 3.11、Git、Chrome 或 Edge，以及中文或英文的云顶之弈客户端。支持国服客户端。

```powershell
git clone https://github.com/fancy1026/tft-harness C:\tft-harness
cd C:\tft-harness
.\install.bat
```

**Claude、ChatGPT 或 API 密钥。** 使用订阅时，先登录 Claude Code 或 Codex。运行以下命令打开启动器。

```powershell
.\.venv\Scripts\python tools\play.py
```

**通过 Antigravity 使用 Gemini。** 安装 [Antigravity CLI](https://antigravity.google/cli)，运行一次 `agy` 完成登录。菜单里没有 Gemini，请改用下面的命令直接启动。

```powershell
.\.venv\Scripts\python tools\play.py --model agy:gemini-4-neon
```

1. **启动自动模式。** 看到“Who plays?”时输入 `2`。框架会使用游戏电脑的鼠标和键盘。
2. **如有提示，选择模型。** 使用 Antigravity 命令时会跳过这一步。
3. **选择固定阵容。** 输入 `list`，再输入一套 S 级阵容的编号，按回车确认。也可直接输入阵容名称，输入 `random` 随机选一套 S 级或 A 级阵容，或输入 `flex` 让 AI 在对局中选阵容。
4. **在客户端中排队并接受对局。** 框架会备份显示设置，再把游戏切换到无边框全屏。

接管对局后，再按 <kbd>F7</kbd> 可交回给 AI。按 <kbd>F8</kbd> 关闭框架后，你可以继续自己玩。

<details>
<summary>命令行示例和可选参数</summary>

用 `--mode autoplay` 直接进入自动模式，用 `--model` 跳过模型菜单。

```powershell
.\.venv\Scripts\python tools\play.py "Renegade Qiyana" --mode autoplay --lang zh
.\.venv\Scripts\python tools\play.py flex --mode autoplay --lang zh
```

- `--lang zh` 或 `--lang en` 可覆盖自动识别的语言。国服客户端请加上 `--lang zh`。
- `--effort low|medium|high` 设置模型的推理强度。
- `--games 3` 连续运行三局。使用 `--auto-queue` 自动匹配普通对局，使用 `--ranked` 自动匹配排位赛。
- `--no-screenshots` 关闭截图保存。每局的提问和回复仍会保存在 `runs/` 中。

</details>

**国服说明：** 游戏内的识别（商店、羁绊、装备、海克斯、回合）已用国服的中文名称和国服对局录像验证过。
国服的反作弊是否允许框架操作鼠标还没有在国服实测过，欢迎试用并反馈。

## 后续计划

- **侦察对手。** 查看其他玩家的棋盘，找出同行，观察对方主 C 的站位。
- **战斗预测。** 在开战前估算本回合的胜率。

## 许可证

MIT
