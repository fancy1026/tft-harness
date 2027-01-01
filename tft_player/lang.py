"""The game client in Chinese: what the screen reads is turned into English before anything else sees it.

Everything after the OCR (name matching, screen checks, the state text, the model's prompts) works in English. The
client's language changes only the words on screen, so ScreenReader passes each OCR result through to_en(): names of
units, traits, items and augments come from data/sources/names-zh.json (tools/fetch_names_zh.py, MetaTFT's Chinese
lookup paired with the English one by game ID), and the few fixed words the harness checks (choice titles, the
settings menu, the damage chart, uses left, the game's refusals) from WORDS below. Text with no Chinese in it is
returned unchanged, so an English client reads exactly as before.

When the client is in Chinese (chinese(): the TFT client's language setting, or TFT_LANG=zh), what we show is in
Chinese too: the model writes its text in Chinese (MODEL_TEXT, added to its instructions) and the overlay passes
each text through show(), which names units, traits, items and augments as the client does and translates the
overlay's own labels (LABELS).
"""
from __future__ import annotations

import difflib
import json
import os
import time
import threading
import re
from pathlib import Path

NAMES = Path(__file__).resolve().parent.parent / 'data' / 'sources' / 'names-zh.json'
CJK = re.compile(r'[㐀-鿿豈-﫿]')
RUN = re.compile(r'[㐀-鿿豈-﫿·・]+')

# The fixed words the harness looks for on screen -> the English words its checks expect. Keys are parts of the
# Chinese text; a match adds the English words to the result.
WORDS = [
    ('选择', 'Choose'),                    # "Choose One" titles: augments, anvils, choice screens
    ('设置', 'SETTINGS'),
    ('恢复', 'RESTORE'),
    ('投降', 'SURRENDER'),
    ('退出', 'EXIT'),
    ('立即离开', 'EXIT NOW'),                # the elimination screen's leave button
    ('再来一局', 'PLAY AGAIN'),              # the client's screen after a game
    ('继续', 'CONTINUE'),
    ('伤害', 'DAMAGE'),
    ('队伍规模', 'exceed the maximum team size'),
    ('人口上限', 'exceed the maximum team size'),
    ('备战席已满', 'bench is full'),
    ('备战席满', 'bench is full'),
    # the client around the game: lobby (tft_player/lobby.py) and the end of the game (tft_player/ending.py)
    ('普通匹配', 'NORMAL'),
    ('积分对战', 'RANKED'),
    ('排位赛', 'RANKED'),                   # the Chinese server's (zh_cn) wording
    ('匹配', 'NORMAL'),
    ('开始', 'BEGIN'),                     # the home screen's PLAY and the lobby's START: lobby.screen_state tells
    ('接受', 'ACCEPT'),
    ('拒绝', 'DECLINED'),
    ('淘汰', 'ELIMINATED'),
]
TIERS = [('黑铁', 'IRON'), ('青铜', 'BRONZE'), ('白银', 'SILVER'), ('黄金', 'GOLD'), ('铂金', 'PLATINUM'),
         ('翡翠', 'EMERALD'), ('钻石', 'DIAMOND'), ('宗师', 'GRANDMASTER'), ('大师', 'MASTER'), ('王者', 'CHALLENGER')]
USES = re.compile(r'(\d+)\s*次')           # "(剩余3次)" -> "(3 uses left)"
PLACE = re.compile(r'第\s*([1-8])\s*名')    # "第4名" -> "4TH PLACE"
ORDINAL = {1: 'ST', 2: 'ND', 3: 'RD'}


def plain_numerals(text):
    """OCR reads the tier of a Chinese card ("珠光莲花 II") as one character, "Ⅱ" or "ⅡI" (both are II on the
    recorded cards). Left as it was, the tier was dropped: the model got the name and text of the lowest tier."""
    return (text or '').replace('ⅡI', 'II').replace('Ⅰ', 'I').replace('Ⅱ', 'II').replace('Ⅲ', 'III')


_names = None


def names():
    global _names
    if _names is None:
        try:
            raw = json.loads(NAMES.read_text(encoding='utf-8')).get('names', {})
            _names = {}                          # keys without spaces, as name_en looks them up ('珍藏财宝 III')
            for zh, en in raw.items():
                _names.setdefault(re.sub(r'\s', '', zh), en)
        except (OSError, ValueError):
            _names = {}
    return _names


def name_en(text):
    """A Chinese name -> its English name, or None: exact only. A near miss (OCR drops or swaps a character, the
    client spells a name its own way) is left to match_zh, which compares only the names that fit the place read."""
    return names().get(re.sub(r'\s', '', plain_numerals(text)))


_spellings = {}


def match_zh(text, english, cutoff=None):
    """Chinese text -> the closest of the given English names by their Chinese spellings, or None
    (screen.match_name for text that stayed Chinese: the trait panel compares with traits only, the shop with units)."""
    t = RUN.sub(lambda m: m.group(0), re.sub(r'[^\u3400-\u9fff\uf900-\ufaff]', '', text or ''))
    if len(t) < 2:
        return None
    key = tuple(english)
    if key not in _spellings:
        wanted = set(english)
        _spellings[key] = {zh: en for zh, en in names().items() if en in wanted}
    table = _spellings[key]
    if cutoff is None:          # one character in two (保镖 / 保镳) among few names (traits); stricter among many
        cutoff = 0.5 if len(table) <= 200 else 0.67
    # two characters more or fewer: another name (超级变形重组器 is not 变形重组器)
    hit = [zh for zh in difflib.get_close_matches(t, table, n=3, cutoff=cutoff) if abs(len(zh) - len(t)) < 2]
    if hit:
        return table[hit[0]]
    # a 2-3 character name with one character misread is under the cutoff (Yone 犽凝 read 羽凝 or 牙凝, Smeech 斯米奇
    # read 斯秘奇): the same length with one character different, one that no name of the list has (else it can be a
    # name the list lacks), and no other name as near
    known = set(''.join(table))
    near = {en for zh, en in table.items() if len(zh) == len(t)
            and [b in known for a, b in zip(zh, t) if a != b] == [False]}
    return near.pop() if len(near) == 1 else None


def to_en(text):
    """OCR text -> English. Unchanged when it has no Chinese."""
    if not text or not CJK.search(text):
        return text
    text = plain_numerals(text)
    exact = dict(WORDS).get(text.strip())
    if exact:                                     # a button or title that is only the word: just its English (开始 is
        return exact                              # also an augment's name)
    whole = name_en(text)
    if whole:
        return whole
    tier = next((en for zh, en in TIERS if re.fullmatch(rf'{zh}\s*(IV|III|II|I)?', text.strip())), None)
    if tier:                                      # the rank under our name: "黄金 II" -> "GOLD II"
        return f'{tier} {text.strip()[2:].strip()}'.strip()
    words = [en for zh, en in WORDS if zh in text]
    m = USES.search(text)
    if m:
        words.append(f'({m.group(1)} uses left)')
    m = PLACE.search(text)
    if m:
        n = int(m.group(1))
        words.append(f'{n}{ORDINAL.get(n, "TH")} PLACE')

    def run(m):                                   # a name inside longer text: exact only (short runs mismatch);
        return names().get(m.group(0), m.group(0))    # other words stay (the level's "3级" is read as Chinese)
    rest = ' '.join(RUN.sub(lambda m: f' {run(m)} ', text).replace('（', '(').replace('）', ')').split())
    return ' '.join([rest, *words]).strip()          # the name first: item titles are cut at "("


SETTINGS = Path('C:/ProgramData/Riot Games/Metadata/teamfighttactics.live/teamfighttactics.live.product_settings.yaml')
_chinese = None


def chinese():
    """The game client is set to Chinese (zh_MY, zh_TW, ...). TFT_LANG=zh / en overrides the client's setting."""
    global _chinese
    if _chinese is None:
        import os
        forced = os.environ.get('TFT_LANG', '').lower()
        if forced:
            _chinese = forced.startswith('zh')
        else:
            try:
                m = re.search(r'^\s*locale:\s*"?([a-z]{2})_', SETTINGS.read_text(encoding='utf-8'), re.M)
                _chinese = bool(m) and m.group(1) == 'zh'
            except OSError:
                # no Riot Client settings (the Chinese server's Tencent client): Windows' display language decides
                try:
                    import ctypes
                    _chinese = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x04
                except Exception:
                    _chinese = False
    return _chinese


MODEL_TEXT = ('\n\nLANGUAGE: the game client is in Chinese and the people watching read Chinese. Write every free-text '
              'field of your answers (reasons, why, notes, game_strategy text, thinking shown to viewers) in Simplified '
              'Chinese. Names of units, items, traits and augments, and every JSON key and value the controller reads, '
              'stay exactly as in the state (English).')

# The overlay's own words (panel titles, step tags, fixed lines). Longer phrases first.
LABELS = {
    'AI DECISION': 'AI 决策', 'TARGET COMP': '目标阵容', 'EXECUTION': '执行', 'STRATEGY': '策略',
    'Waiting for the first decision.': '等待第一个决策。', 'No steps yet this round.': '本回合还没有操作。',
    'The model is preparing its strategy…': '模型正在准备策略…', 'strategy: preparing…': '策略：准备中…',
    'answered in': '用时', 'priority': '优先级', 'AI PLAYS': 'AI 操作中', 'YOU PLAY': '你在操作', 'off': '关闭', 'you': '你来',
    'stop': '停止', 'PICK': '选择', 'LOOK': '查看',
    'MODEL': '模型', 'TAKING': '拿取', 'COMBAT': '战斗', 'ECONOMY': '经济', 'thinking': '思考中',
    'SELL': '出售', 'BUY': '购买', 'LEVEL': '升级', 'BOARD': '站位', 'ITEMS': '装备', 'ITEM': '装备',
    'OPEN': '打开', 'NEXT': '下一步', 'ECON': '经济', 'NOTE': '备注', 'NOW': '当前', 'AUGMENT': '强化符文',
    'CHOICE': '选择', 'ANVIL': '铁砧', 'CAROUSEL': '选秀', 'XP': '经验', 'MOVE': '移动', 'ROLL': '刷新',
    'done': '完成', 'failed': '失败', 'waiting': '等待', 'skipped': '跳过', 'bench': '备战席', 'board': '棋盘',
    'gold': '金币', 'round': '回合', 'stage': '阶段', 'pause': '暂停', 'PLAN': '计划', 'TRAITS': '羁绊',
    'win': '赢', 'lose': '输', 'nothing': '无', 'sell': '出售', 'buy': '购买', 'with': '与', 'roll': '刷新',
    'level': '升级', 'items': '装备', 'item': '装备', 'give': '给予', 'Give': '给予', 'to': '给', 'active': '已激活',
    'slot': '格', 'hex': '格', 'Trait panel differs from the records': '羁绊面板与记录不同',
}
_show = None


def show(text):
    """English -> Chinese for what the overlay shows (only when chinese())."""
    global _show
    if not text or not isinstance(text, str) or not chinese():
        return text
    if _show is None:
        try:                                          # the client's spelling of each name (tools/fetch_names_zh.py)
            en_zh = dict(json.loads(NAMES.read_text(encoding='utf-8')).get('shown', {}))
        except (OSError, ValueError):
            en_zh = {}
        for zh, en in names().items():
            en_zh.setdefault(en, zh)
        en_zh.update({k: v for k, v in LABELS.items()})
        keys = sorted(en_zh, key=len, reverse=True)
        rx = re.compile('|'.join(rf'(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])' for k in keys))
        _show = (rx, en_zh)
    rx, table = _show
    if not PROSE.search(text):
        return rx.sub(lambda m: table[m.group(0)], text)          # a label or names: the table alone
    named = _names_only(text)                          # the translator gets the client's spelling of every name
    if named in _tr:
        return _tr[named]
    _translate_later(named)
    return text                                        # English until its translation arrives (a few seconds)


_names_rx = [None]


def _names_only(text):
    """Unit, trait, item and augment names in the client's Chinese; the rest of the sentence left as it is."""
    if _names_rx[0] is None:
        try:
            en_zh = dict(json.loads(NAMES.read_text(encoding='utf-8')).get('shown', {}))
        except (OSError, ValueError):
            en_zh = {}
        for zh, en in names().items():
            en_zh.setdefault(en, zh)
        keys = sorted((k for k in en_zh if len(k) > 2), key=len, reverse=True)
        _names_rx[0] = (re.compile('|'.join(rf'(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])' for k in keys)), en_zh)
    rx, table = _names_rx[0]
    return rx.sub(lambda m: table[m.group(0)], text)


# The model reasons and writes in English (its data, notes and state are English; asked to write Chinese it played far
# worse: games 92-94 8th, 8th, 7th against 1st in English - the owner, 2026-12-13: "keep the internal English and only
# display Chinese"). What the overlay shows of its text is translated here, off the game's path: a worker thread asks
# a small model, the overlay redraws when TRANSLATED changes.
PROSE = re.compile(r'[A-Za-z]{2,}[^\n]*?\s[A-Za-z]{2,}[^\n]*?\s[A-Za-z]{2,}')    # three or more English words
TRANSLATED = [0]
_tr, _todo, _tr_lock = {}, [], threading.Lock()
_worker = [None]


def _translate_later(text):
    with _tr_lock:
        if text in _todo:
            return
        _todo.append(text)
        if _worker[0] is None or not _worker[0].is_alive():
            _worker[0] = threading.Thread(target=_translate_loop, daemon=True)
            _worker[0].start()


def _translate_loop():
    while True:
        time.sleep(0.5)
        with _tr_lock:
            batch, _todo[:] = _todo[:12], _todo[12:]
        if not batch:
            return
        try:
            out = _ask_translation(batch)
        except Exception as e:
            print(f'overlay translation failed: {e.__class__.__name__}: {e}')
            out = {}
        for k in batch:
            _tr[k] = out.get(k) or k
        TRANSLATED[0] += 1


def _ask_translation(texts):
    """{English text: Simplified Chinese} from one call to a small model (Codex, GPT-6 Luna, low effort: ~7 s)."""
    import subprocess
    import tempfile
    from pathlib import Path as _P
    exe = sorted(_P(os.environ.get('LOCALAPPDATA', '')).glob('OpenAI/Codex/bin/*/codex.exe'))
    prompt = ('Translate each item of this JSON list into Simplified Chinese for a Teamfight Tactics (云顶之弈) broadcast overlay, in the words players on the mainland China (CN) server use. '
              'Keep names already in Chinese, numbers, hexes like (3, 2) and stage numbers like 3-2 unchanged. Use the '
              'usual Chinese TFT terms: roll/reroll = D牌, roll down = 大D, level up = 升级, buy XP = 买经验, interest = 利息, '
              'win/loss streak = 连胜/连败, carry = 主C, tank = 主坦, frontline = 前排, backline = 后排, econ = 运营, '
              'augment = 海克斯强化, component = 散件, item = 装备, bench = 备战席, board = 棋盘, 2-star = 2星, '
              'reroll comp = 赌狗阵容, fast 8 = 速8, HP = 血量, gold = 金币. Answer with only a JSON list of the translations, same order and length.\n'
              + json.dumps(texts, ensure_ascii=False))
    claude = _P(os.environ.get('USERPROFILE', '')) / '.local/bin/claude.exe'
    with tempfile.TemporaryDirectory(prefix='tft-zh-') as d:   # Claude first, Codex last (the owner's order, 12-14)
        if claude.exists():
            r = subprocess.run([str(claude), '-p', '--model', 'claude-haiku-5-5'], input=prompt, capture_output=True,
                               text=True, encoding='utf-8', errors='replace', timeout=120, cwd=d,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            m = re.search(r'\[[\s\S]*\]', r.stdout or '')
            if m:
                got = json.loads(m.group(0))
                return {k: v for k, v in zip(texts, got) if isinstance(v, str) and v.strip()}
        if not exe:
            return {}
        r = subprocess.run([str(exe[-1]), 'exec', '-m', 'gpt-6-luna', '-c', 'model_reasoning_effort=low', '-s',
                            'read-only', '--skip-git-repo-check', '-C', d, '-'], input=prompt, capture_output=True,
                           text=True, encoding='utf-8', errors='replace', timeout=120,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    m = re.search(r'\[[\s\S]*\]', r.stdout or '')
    got = json.loads(m.group(0)) if m else []
    return {k: v for k, v in zip(texts, got) if isinstance(v, str) and v.strip()}
