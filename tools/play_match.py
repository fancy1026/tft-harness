"""Queue TFT matches and play them to the end, recording the official placement.

    python tools/play_match.py                 one full game
    python tools/play_match.py --games 5       five in a row

Per game:
1. queue + accept AFK checks through the standalone TFT client UI
2. wait for the TFT window, run the player until the game is over
3. dismiss end-of-game screens, read our placement from TFTEoGStats.json and
   append it to runs/games.jsonl
F8 stops all game input at any time.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings('ignore')
import tft_player.game  # noqa: E402,F401  (arms the F8 kill switch from the start, queueing included)

ROOT = Path(__file__).resolve().parent.parent


def gold(p):
    r, g, b = int(p[0]), int(p[1]), int(p[2])
    return r > 75 and r - g >= 20 and g - b >= 20


def menu_state(frame):
    """Settings / surrender-confirmation anchors, measured on 1920x1080 (centred, height-scaled)."""
    h, w = frame.shape[:2]
    s = h / 1080
    px = lambda x, y: frame[round(y * s), round(w / 2 + (x - 960) * s)]
    if gold(px(650, 390)) and gold(px(1268, 693)):
        return 'confirmation'
    if gold(px(400, 115)) and not gold(px(650, 390)):
        return 'settings'
    return 'unknown'


def surrender_button(reader, frame):
    """The SURRENDER button of an open Settings menu, found by its text: (x, y) in frame pixels, or None."""
    if frame is None:
        return None
    hits = {t.strip().upper(): xy for t, xy in reader.find_text(frame, width=frame.shape[1])}
    if 'SURRENDER' in hits and ('EXIT TFT' in hits or 'SETTINGS' in hits or 'RESTORE DEFAULTS' in hits):
        return hits['SURRENDER']
    return None


def surrender(cap, inp, client, log):
    """Escape -> Settings menu -> Surrender -> confirm. The menu and the confirmation are recognised by reading their
    fixed lines (a text search over the screen took 5 s, and the next Escape then closed the open menu: live game 2,
    2026-12-31); every look is at a frame newer than our last input. Escape opens and closes the menu, so it is sent only
    after a look without a menu. Success by the client's gameflow phase, never by a click alone. Once we are eliminated
    there is nothing to surrender: EXIT NOW is clicked instead."""
    from tft_player.screen import ScreenReader
    reader = surrender.__dict__.setdefault('reader', None) or ScreenReader()
    surrender.reader = reader

    def ended():
        return client.phase() in ('PreEndOfGame', 'EndOfGame', 'WaitingForStats')

    def look(sent, wait=3.0, clicked=False):
        """What stands on the screen after the input sent at `sent`: ('dialog' | 'menu' | 'out' | None, menu row, frame).
        clicked: SURRENDER was clicked - the menu still standing is no answer before the wait is over."""
        end, f, last = time.time() + wait, None, (None, None)
        while time.time() < end:
            got = cap.read()
            if got is None or got[1] < sent + 0.3:             # (the menu fades in)
                time.sleep(0.05)
                continue
            f = got[0]
            if reader.surrender_dialog(f):
                return 'dialog', None, f
            row = reader.menu_row(f)
            if reader.exit_now(f) or row and 'LEAVE' in row['text']:
                return 'out', row, f
            last = ('menu', row) if row else (None, None)
            if row and not clicked:
                break
            time.sleep(0.2)
        return (*last, f)

    def confirm_button(f):
        """The confirmation where the fixed lines do not know it (the standalone client's has not been recorded): its
        lowest button-like word in the middle of the screen, searched once after our click on SURRENDER."""
        h, w = f.shape[:2]
        x0, y0 = round(w / 2 - 400 * h / 1080), round(300 * h / 1080)
        found = [(y, x, t.strip().upper()) for x, y, _, t in
                 reader._detect(f[y0:round(790 * h / 1080), x0:w - x0], 'surrender_dialog')]
        log(ev='surrender_dialog_words', words=[t for _, _, t in sorted(found)][:20])
        if not any('SURRENDER' in t for _, _, t in found):
            return None
        yes = [(y, x) for y, x, t in found if t in ('SURRENDER', 'YES', 'CONFIRM', 'ACCEPT', 'OK')]
        if not yes:
            return None
        y, x = max(yes)
        return 960 + (x0 + x - w / 2) * 1080 / h, (y0 + y) * 1080 / h

    sent, seen, said, clicked = 0.0, False, 0, False
    for _ in range(8):
        if ended():
            return 'surrendered'
        what, row, f = look(sent, 3.0 if sent else 1.0, clicked)
        at = (1069, 624) if what == 'dialog' else confirm_button(f) if clicked and what != 'out' and f is not None else None
        clicked = False
        if at:
            inp.click(at)               # confirm
            for _ in range(20):
                if ended():
                    return 'surrendered'
                time.sleep(0.5)
            sent = time.time()
        elif what == 'out':
            if row:                     # the menu over the end screen: closed first
                inp.click(row['close'])
            else:
                inp.click(reader.exit_now(f) or (960, 505))
                for _ in range(20):
                    if ended():
                        break
                    time.sleep(0.5)
                return 'eliminated'
            sent = time.time()
        elif what == 'menu':
            if said >= 2:               # SURRENDER is greyed out (too early): the menu is closed again
                inp.click(row['close'])
                return 'no confirmation after clicking SURRENDER'
            seen, said, clicked = True, said + 1, True
            inp.click(row['surrender'])
            sent = time.time()
        else:
            # after an Escape: a menu whose lines are not known (another window size) is searched by its text, slowly,
            # before the next Escape could close it
            hit = surrender_button(reader, f) if sent else None
            if hit and said >= 2:
                inp.key('escape')
                return 'no confirmation after clicking SURRENDER'
            if hit:
                h, w = f.shape[:2]
                seen, said, clicked = True, said + 1, True
                inp.click((960 + (hit[0] - w / 2) * 1080 / h, hit[1] * 1080 / h))
            else:
                inp.key('escape')
            sent = time.time()
    return 'no end-of-game phase after confirming' if seen else 'settings menu not seen'


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=1, help='full games to play in a row')
    ap.add_argument('--ranked', action='store_true', help='queue TFT Ranked (1100) instead of Normal (1090)')
    ap.add_argument('--lang', choices=('en', 'zh'),
                    help='the game client\'s language (default: read from the Riot Client, else Windows)')
    ap.add_argument('--auto-queue', action='store_true',
                    help='queue and accept by itself (the climb loop); by default the player queues and accepts')
    ap.add_argument('--normal', action='store_true', help=argparse.SUPPRESS)     # the default now
    ap.add_argument('--no-screenshots', action='store_true',
                    help="do not save screenshots in the game's folder (runs/<ts>); its log and the model "
                         'conversation are saved either way')
    ap.add_argument('--no-overlay', action='store_true', help='no on-screen explanation panels')
    args = ap.parse_args()
    if args.lang:
        os.environ["TFT_LANG"] = args.lang          # before tft_player.lang reads the client's setting
    os.environ['TFT_TEST_MODE'] = '0'
    if args.no_screenshots:
        os.environ['TFT_NO_SCREENSHOTS'] = '1'

    print(json.dumps({'code': str(ROOT)}), flush=True)     # which version is playing
    print(json.dumps({'loaded': load_harness()}), flush=True)
    try:                                    # F8 also leaves the model's conversation open for questions
        from tft_player import game
        from tft_player.coach import _cli, active_session
        kind, exe = _cli()
        if kind in ('claude-cli', 'codex', 'grok', 'agy', 'cursor') and not os.environ.get('TFT_NO_CHAT_WINDOW'):
            game.STOP_HOOKS.append(lambda: active_session().open_terminal(exe, locked=False))
    except Exception as e:
        print('F8 reopen hook not set:', e)
    from tft_player.lobby import LeagueClient
    from tft_player.game import overwolf_running
    client = LeagueClient()
    # the game needs no MetaTFT app (the user, 2026-10-15): its data comes from fetch_meta as text
    if overwolf_running():
        print('WARNING: Overwolf (MetaTFT companion) is running. Its in-game overlay can take the game input: '
              'clicks and keys (run20 lost ~30 inputs). Close it before the game.', flush=True)
    for n in range(args.games):
        print(f'===== game {n + 1}/{args.games}', flush=True)
        rec = play_one(client, args)
        print(json.dumps(rec), flush=True)
        if rec.get('result', '').startswith('stopped'):
            break
    try:                                    # keep the model's conversation: ask it why, in a terminal
        from tft_player.coach import _cli, active_session
        kind, exe = _cli()
        # (not in unattended runs - TFT_NO_CHAT_WINDOW, tools/benchmark.py: the windows piled up between games, and
        # Cursor's, started through its launcher, kept its self-update waiter running)
        if (kind in ('claude-cli', 'codex', 'grok', 'agy', 'cursor') and not os.environ.get('TFT_NO_CHAT_WINDOW')
                and active_session().open_terminal(exe)):
            print('model conversation reopened in a terminal window - ask it about the game', flush=True)
    except Exception as e:
        print('could not reopen the conversation:', e)
    client.close()


def load_harness():
    """Every tft_player module now, so a game runs one version of the harness: a module first imported later (the
    player after matchmaking, others inside functions) came from the working tree as it was then - benchmark game
    20261020-154342 ran a player.py that called coach.stop_model() against the coach.py loaded before the queue: 590
    tick errors after the elimination, no exit click, no record. A fix landed while a game queues waits for the next
    game. -> the code version loaded (the run log's run_config)."""
    import importlib
    import pkgutil
    import tft_player
    for m in pkgutil.iter_modules(tft_player.__path__):
        importlib.import_module(f'tft_player.{m.name}')
    from tft_player import player
    player.CODE_VERSION = player.code_version()
    return player.CODE_VERSION


META_MAX_AGE_H = 48


def run_tools(*tools):
    """Run tools/<name> one after the other -> None, or the first failure in a few words."""
    import subprocess
    for tool in tools:
        r = subprocess.run([sys.executable, str(ROOT / 'tools' / tool)], cwd=ROOT, capture_output=True,
                           text=True, encoding='utf-8', errors='replace')
        if r.returncode:
            return f'{tool} failed: {(r.stderr or r.stdout).strip().splitlines()[-1:]}'
    return None


BUILD = ('fetch_assets.py', 'fetch_meta.py', 'build_reference.py')      # build_reference last: game_data_built reads it


def game_data_built():
    """Whether the reference files, the last thing built, are made from the game data we have."""
    from tft_player import gamedata
    path = gamedata.latest_path()
    made = json.loads(path.read_text(encoding='utf-8'))['_metadata'].get('generated')
    try:
        text = (ROOT / 'data' / 'reference' / 'README.md').read_text(encoding='utf-8')
    except OSError:
        return False
    return f'{path.name}, generated {made}' in text


def update_game_data():
    """The set's champions, traits, items and augments: MetaTFT's file in place of ours when it is newer
    (gamedata.newer_lookup), and everything built from it. A failed build puts the old file back.
    -> (changed, what happened)."""
    from tft_player import gamedata
    content, said = gamedata.newer_lookup()
    if content is None:
        if game_data_built():
            return False, said
        # the program was closed while the last update was being built: the build is finished now
        why = run_tools(*BUILD)
        if why:
            return False, f'{said}; its unfinished build failed again: {why}'
        reload_game_data()
        return True, f'{said}; its unfinished build is done'
    before = {p: p.read_bytes() for p in gamedata.SOURCES.glob('metatft-*.json')}
    try:
        path = gamedata.save_lookup(content, json.loads(content))
    except OSError as e:                     # no right to write, a full disk
        return False, f'game data kept, the new one could not be saved: {e}'
    # the icons and lists first; the MetaTFT comps take their names and card texts from the new file
    why = run_tools(*BUILD)
    if why:
        if path in before:
            path.write_bytes(before[path])
        else:
            path.unlink()
        run_tools('build_factual_catalogue.py', 'build_reference.py')
        return False, f'game data kept, the new one could not be built: {why}'
    reload_game_data()
    return True, said


def reload_game_data():
    """What the loaded modules keep of the game data, read again in place (as META.__init__ does for the comps).
    Item icons and recipes are read when tft_player.items is imported: an item new in a patch counts from the next start."""
    from tft_player import choice, emblems, items, patch_data, state, trait_text
    from tft_player.catalog import CATALOG
    from tft_player.meta import META
    from tft_player.screen import ScreenReader
    for module in (patch_data, trait_text, choice, items):
        for f in list(vars(module).values()):
            if hasattr(f, 'cache_clear'):
                f.cache_clear()
    items._DESC.clear()
    state._OBJECTS = ScreenReader.ITEM_NAMES = None
    emblems.reload()
    # every module holds these same objects. The new contents go in at one stroke: a game may be running (the refresh
    # is a background thread), and __init__ would leave them empty while it reads
    CATALOG.__dict__.update(type(CATALOG)().__dict__)
    META.__dict__.update(type(META)().__dict__)


def update_meta(max_age_h=META_MAX_AGE_H):
    """The game data when MetaTFT has a newer one (checked at every game), then the MetaTFT comps and the model's
    reference files, downloaded again when older than max_age_h (plain downloads, no model calls); META is reloaded
    in place. Returns what happened, in a few words."""
    from tft_player.meta import META
    changed, said = update_game_data()
    if changed:
        return f'{said}; MetaTFT patch {META.patch}, {len(META.comps)} comps'
    cur = ROOT / 'data' / 'meta' / 'current.json'
    if cur.exists() and time.time() - cur.stat().st_mtime < max_age_h * 3600:
        return f'{said}; comps fresh ({(time.time() - cur.stat().st_mtime) / 3600:.1f} h old)'
    why = run_tools('fetch_meta.py', 'build_reference.py')
    if why:
        return f'{said}; {why}'
    META.__init__()                  # every module holds this same object
    return f'{said}; comps refreshed: patch {META.patch}, {len(META.comps)} comps'


def refresh_meta():
    """While we queue, in the background (plain downloads, no model calls): the MetaTFT data and the
    model's reference files when older than META_MAX_AGE_H, and - for a fixed-comp game - the comp's
    page screenshots and their transcription when older than metatft_shots.MAX_AGE_H. The thread's
    .result says what happened; a refreshed META is reloaded in place."""
    import threading
    t = threading.Thread(daemon=True)

    def run():
        t0, said = time.time(), [update_meta()]
        from tft_player.coach import forced_comp
        comp = forced_comp()
        if comp:
            try:
                from tft_player.metatft_shots import comp_pages
                comp_pages(comp.name)            # no-op while younger than its MAX_AGE_H
                said.append(f'{comp.name} pages ready')
            except Exception as e:
                said.append(f'{comp.name} pages failed: {e}')
        t.result = f"{'; '.join(said)} ({time.time() - t0:.0f}s)"

    t.run = run
    t.result = 'running'
    t.start()
    return t


PREP_DATA_WAIT = 20      # s: longest the preparation waits for the MetaTFT refresh before it starts on the old data


def start_preparation(refresh):
    """The model's preparation, in the background while we queue (coach.prepare): it starts once the data
    refresh is done (it reads that data) and is cut off at the game's first question. The thread's .result
    is prepare()'s. Before: the briefing went out in the loading screen and was answered in 4-16 s with at
    most one file read, while 1-2 ran (10 games, 2026-10-10)."""
    import threading
    from tft_player.coach import prepare
    t = threading.Thread(daemon=True)

    def run():
        # the data on disk is good enough to prepare with: waiting for the whole refresh (~3 min) let the game's
        # first question arrive first and cut the preparation at once (run 20261018-092528: no briefing at 1-3)
        refresh.join(timeout=PREP_DATA_WAIT)
        print('model preparing (while we queue) ...' + ('' if not refresh.is_alive() else
              ' with the data on disk (the refresh is still running)'), flush=True)
        t.result = prep = prepare()
        meta = prep.get('meta') or {}
        print(json.dumps({'preparation_s': round(prep['seconds']), 'turns': meta.get('num_turns'),
                          'cut': prep['cut'], 'error': prep['error']}), flush=True)

    t.run = run
    t.result = None
    t.start()
    return t


def wait_for_game(client, timeout=3600):
    """The player queues and accepts in the client; the harness takes over when the game starts (the owner,
    2026-12-13: "people have the freedom to manually click yes and then start the agent harness" - also the only way
    on the Chinese server, whose Tencent client the harness does not drive). -> {'entered': bool}"""
    print('Queue and accept in the TFT client yourself (any mode): the harness takes over when the game starts.',
          flush=True)
    end, said = time.time() + timeout, None
    while time.time() < end:
        try:
            phase = client.phase()
        except Exception:
            phase = None
        if phase in ('InProgress', 'GameStart', 'Reconnect'):
            return {'entered': True, 'phase': phase}
        if phase is None:
            # no client state to read (the Chinese server's Tencent client keeps no log where the Riot one does): the
            # game's window appearing is the start
            from tft_player.game import find_client
            if find_client():
                return {'entered': True, 'phase': 'game window'}
        if phase != said:
            print(json.dumps({'waiting_for_game': phase}), flush=True)
            said = phase
        time.sleep(2)
    return {'entered': False, 'why': f'no game started within {timeout // 60} min'}


def play_one(client, args):
    from tft_player import coach
    from tft_player.lobby import enter_match
    from tft_player.setup import INI, ensure_settings, fullscreen_client
    from tft_player.game import coach_mode
    started_ms = int(time.time() * 1000)
    client.begin_game(started_ms)
    run_dir = ROOT / 'runs' / time.strftime('%Y%m%d-%H%M%S')
    client.record_dir = run_dir / 'lobby'
    coach.new_game(run_dir / 'calls')       # this game's own conversation (STOPPED from the last game cleared)
    if client.phase() in ('Lobby', 'None', None, 'EndOfGame', 'PreEndOfGame', 'WaitingForStats'):
        changed = ensure_settings()      # game not running: safe to set its display config
        print(json.dumps({'settings': str(INI), 'changed': changed}), flush=True)
        if client.phase() in ('Lobby', 'None'):
            # the owner (x18.3): a window that is not the screen's size -> the client is restarted full screen
            # (Coach Mode: the person's own client is not closed and opened again)
            done = None if coach_mode() else fullscreen_client()
            if done:
                print(json.dumps({'fullscreen_restart': done}), flush=True)
    print(json.dumps({'phase': client.phase(), 'queue': client.queue_id()}), flush=True)
    refresh = prep = None
    if client.phase() not in ('InProgress', 'GameStart', 'Reconnect'):
        if os.environ.get('TFT_FORCE_COMP'):
            # a fixed comp is checked against fresh data before we queue for it: MetaTFT renames and
            # drops comps between patches, and a comp it no longer has has no page to brief the model
            print(json.dumps({'meta': update_meta()}), flush=True)
            if not coach.forced_comp():
                return {'result': f"stopped: no comp named {os.environ['TFT_FORCE_COMP']!r} on MetaTFT any more "
                                  f"- choose one again (python tools/play.py)"}
        if coach._cli()[0] and not os.environ.get('TFT_PILOT') and not coach.SPEED:
            # the model's decision times against the game's windows, told before it plays (the user, 2026-10-20);
            # before the preparation, which starts the game's own conversation
            print('speed check: two questions of a recorded game to the model ...', flush=True)
            coach.speed_check(log=lambda m: print(m, flush=True))
            print(coach.speed_note(), flush=True)
            print(json.dumps({'speed_check': coach.SPEED}), flush=True)
            if coach.speed_refused():
                return {'result': f'stopped: {coach.speed_refused()}'}
        refresh = refresh_meta()            # ~3 min of MetaTFT downloads, no model tokens: runs while we queue
        if coach._cli()[0]:
            prep = start_preparation(refresh)
        if args.auto_queue and not coach_mode():
            res = enter_match(client, emit=lambda e: print(json.dumps(e), flush=True), timeout=1800,
                              queue_id=1100 if args.ranked else 1090)   # Normal by default (the user, 2026-10-14)
        else:
            res = wait_for_game(client)
        if not res.get('entered'):
            coach.cut_preparation('no game started')
            return {'result': f'stopped: could not enter a match: {res}'}

    from tft_player.game import Capture, Input, Stopped, find_client, settled_client
    from tft_player.player import Player
    t0 = time.time()
    client_win = None
    while time.time() - t0 < 240:
        client_win = find_client()
        if client_win:
            break
        time.sleep(1)
    if not client_win:
        return {'result': 'stopped: TFT window never appeared'}
    if refresh is not None:
        refresh.join(timeout=max(0, 90 - (time.time() - t0)))     # the loading screen gives it time
        print(json.dumps({'meta_refresh': refresh.result if not refresh.is_alive() else 'still running: old data'}),
              flush=True)
    client_win = settled_client(timeout=60) or client_win         # measured once its size holds (fullscreen)
    print(f'TFT client {client_win.width}x{client_win.height} at {client_win.left},{client_win.top}', flush=True)
    from tft_player.game import bring_to_front
    print('focus:', bring_to_front(client_win.hwnd), flush=True)
    time.sleep(2)
    cap = Capture(client_win)
    inp = Input(client_win, auto_focus=True)     # dedicated test machine: take focus when covered
    from tft_player.overlay import Overlay
    overlay = None if args.no_overlay else Overlay(client_win)
    p = Player(cap, inp, run_dir, None, overlay=overlay, client=client, prep=prep)
    result = 'stopped'
    try:
        p.run()
        result = 'game over' if p.ending.game_over else 'stage limit reached'
        if result == 'stage limit reached':
            for attempt in range(6):
                time.sleep(1)
                result = surrender(cap, inp, client, p.log)
                print('surrender:', result, flush=True)
                p.log(ev='surrender', result=result, attempt=attempt)
                if result in ('surrendered', 'eliminated'):
                    break
                time.sleep(8)                   # SURRENDER greyed out (too early) or a missed click: again later
    except Stopped as e:
        result = f'stopped: {e}'
        print(result, flush=True)
    finally:
        # the game is over: the overlay and the capture go first (the owner, 2026-10-30: they stayed about a minute,
        # through the conversation file, the client's close, the match history and the report - game 50)
        if overlay is not None:
            overlay.close()
        cap.close()
        p.ending.running = False
        print('latency:', p.latency_report(), flush=True)
        p.reader.memo.save()                  # keep what this game's OCR learned
        p.stop_recording()
        # the whole model conversation of this game, as a file in the run folder
        try:
            import subprocess
            subprocess.run([sys.executable, str(ROOT / 'tools' / 'transcript.py'), str(run_dir),
                            '--out', str(run_dir / 'conversation.md')], timeout=60)
        except Exception as e:
            print('conversation file failed:', e)
    rec = {'run_dir': str(run_dir), 'result': result, 'started_ms': started_ms,
           'seconds': round(time.time() - started_ms / 1000),
           'last_stage': p.phase.stage, 'comp': p.brain.plan.comp, 'carry': p.brain.plan.carry}
    from tft_player.meta import META
    played = META.comps.get(str(p.brain.plan.comp))
    rec.update(comp_name=played.name if played else None, patch=META.patch,    # MetaTFT renumbers comps each patch
               model=coach.model_name())
    if not result.startswith('stopped'):
        for _ in range(60):                     # wait for the game to close
            if client.phase() not in ('InProgress', 'GameStart', 'Reconnect'):
                break
            time.sleep(2)
        time.sleep(3)
        try:
            if not coach_mode():
                client.dismiss_end_of_game()
        except Exception as e:
            print('dismiss failed:', e)
        from tft_player.ending import fetch_placement
        rec.update(fetch_placement(client, started_ms, tries=3) or {'placement': None})
    # the place the game itself showed (or a win: the game ended with us still in it)
    scr_place = getattr(p, 'placement_screen', None)
    if scr_place:
        rec['placement_screen'], rec['placement_screen_how'] = scr_place
        if rec.get('placement') is None and scr_place[0] is not None:
            rec['placement'], rec['placement_source'] = scr_place[0], 'screen'
    with open(ROOT / 'runs' / 'games.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    p.log(ev='game_result', **rec)
    print('run dir:', run_dir, flush=True)
    try:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / 'tools' / 'report.py'), str(run_dir)])
    except Exception as e:
        print('report failed:', e)
    return rec


if __name__ == '__main__':
    main()
