"""TFT window, continuous capture and native input.

Safety kept from the old controller, minus the per-step overhead:
- only acts while the TFT client is the foreground window
- F8 latches a stop (checked before every input); held buttons are released
Everything uses 1080p reference coordinates; mapping to the real client
happens here.
"""
from __future__ import annotations

import os
import ctypes
import functools
import ctypes.wintypes
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

TFT_EXES = {'tftclient-win64-shipping.exe', 'tftclient.exe',
            'league of legends.exe'}     # the game inside League (before patch 18.6; the Chinese server may still be)
VK_F8 = 0x77
VK_F7 = 0x76

user32 = ctypes.WinDLL('user32', use_last_error=True)
try:
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass

import pydirectinput  # noqa: E402  (after DPI awareness)
import win32gui  # noqa: E402
import win32process  # noqa: E402
import psutil  # noqa: E402

pydirectinput.PAUSE = 0.0
pydirectinput.FAILSAFE = False


class Stopped(RuntimeError):
    pass


class Paused(RuntimeError):
    """An input tried while F7 has the bot paused: nothing is sent."""


class ExecutorOff(Paused):
    """Coach Mode refused an input; handled like F7: nothing is sent, tracking goes on."""


# F7 pauses and continues: while set, no input is sent (Input.check) and no model question goes out
# (coach.ask_model); the player keeps reading the game and tracking its board, and on continue asks the model
# again with the state as it is then (Player.paused_tick)
PAUSED = threading.Event()


# who plays (the owner, 2026-12-31): F7 switches at any time between the AI playing (Autoplay, executor on) and the person
# playing (Coach Mode, executor off). The model advises and the overlay stays up in both. tools/play.py sets the start.
EXECUTOR_OFF = threading.Event()
if os.environ.get('TFT_EXECUTOR') == 'off':
    EXECUTOR_OFF.set()


def coach_mode():
    """Coach Mode (executor off): the model advises, the person plays. Nothing here may send a click or a key, or take
    the foreground: Input.check, _move_screen, mouse_taken and bring_to_front refuse."""
    return EXECUTOR_OFF.is_set()


# F7 against an input that is under way. INPUT_GATE is held for one Windows call at a time, never during a wait. _TURN goes
# up with every F7: an input begun before it does not go on, also when F7 came twice and the AI plays again.
INPUT_GATE = threading.Lock()
_TURN = 0
_ACTION = threading.local()      # .turn: the _TURN in which this thread's input began
_HELD = {}                       # what the bot holds down: id -> the function that lets it go


_ACCEPTED = None                 # the last switch the player's loop has dealt with (None: no player loop, e.g. in the lobby)


def turn():
    """How many times F7 was pressed."""
    return _TURN


def accept_turn(n):
    """The player's loop has dropped what was planned before switch n. Until it has, no input goes out: a second F7 within one
    tick left the old plan running on a game the person had changed (a caller that swallowed the refusal sent its next step)."""
    global _ACCEPTED
    _ACCEPTED = n


def _not_accepted():
    return _ACCEPTED is not None and _ACCEPTED != _TURN


def one_input(fn):
    """The outermost Input method fixes the turn; the moves inside it belong to the same input."""
    @functools.wraps(fn)
    def run(*a, **k):
        if hasattr(_ACTION, 'turn'):
            return fn(*a, **k)
        _ACTION.turn = _TURN
        try:
            return fn(*a, **k)
        finally:
            del _ACTION.turn
    return run


def _refuse_after_f7():
    if coach_mode() or _not_accepted() or getattr(_ACTION, 'turn', _TURN) != _TURN:
        raise ExecutorOff('F7 since this input began: the rest of it is not sent')
    if PAUSED.is_set():
        raise Paused('person active: input suspended')


def send_input(fn, *a, **k):
    """One Windows call for the bot: F7 comes before it (refused) or after it, not in between."""
    with INPUT_GATE:
        _refuse_after_f7()
        return fn(*a, **k)


def press_input(down, up):
    """Presses, and remembers `up` (a new function each time) as ours to let go."""
    with INPUT_GATE:
        _refuse_after_f7()
        down()
        _HELD[id(up)] = up


def release_input(up):
    """Lets go what press_input pressed, once: not when F7 has done it already (the person may hold the button now)."""
    with INPUT_GATE:
        if _HELD.pop(id(up), None) is not None:
            up()


def _switch_player():
    """F7: the other one plays. Only what the bot holds is let go. -> True: the person plays now."""
    global _TURN
    got = INPUT_GATE.acquire(timeout=0.25)       # the thread that calls this also watches F8: it must not get stuck here
    try:
        _TURN += 1
        if EXECUTOR_OFF.is_set():
            EXECUTOR_OFF.clear()
        else:
            EXECUTOR_OFF.set()
        if got:                                  # (else a call is stuck in Windows: the input itself lets go after it)
            for up in list(_HELD.values()):
                try:
                    up()
                except Exception:
                    pass
            _HELD.clear()
        return EXECUTOR_OFF.is_set()
    finally:
        if got:
            INPUT_GATE.release()


STOP_HOOKS = []          # called once after F8 has killed the children, before the hard exit


def _kill_switch():
    """F8 ends the whole process, whatever it is doing: queueing, waiting for a window or
    the model, mid-drag, in a background thread. Polled every 15 ms from import on, so a
    tap is never missed (checked only before an input, F8 did nothing while the player
    waited - 2026-09-29). Buttons are released, child processes killed, then a hard exit."""
    import os
    import sys
    user32.GetAsyncKeyState(VK_F8)          # clear the 'pressed since last call' bit
    f7_down = False
    while True:
        down = bool(user32.GetAsyncKeyState(VK_F7) & 0x8000)
        if down and not f7_down:
            if _switch_player():
                msg = '\nF7: you play (executor off) - the AI keeps advising\n'
            else:
                msg = '\nF7: the AI plays (executor on)\n'
            try:
                sys.stdout.write(msg)
                sys.stdout.flush()
            except Exception:
                pass
        f7_down = down
        if user32.GetAsyncKeyState(VK_F8) & 0x8001:
            try:
                for b in (() if coach_mode() else ('left', 'right')):
                    pydirectinput.mouseUp(button=b)
            except Exception:
                pass
            try:
                for c in psutil.Process().children(recursive=True):
                    c.kill()
            except Exception:
                pass
            try:
                sys.stdout.write('\nF8: stopped\n')
                sys.stdout.flush()
            except Exception:
                pass
            for hook in STOP_HOOKS:                # e.g. reopen the model's conversation for questions
                try:
                    t = _threading.Thread(target=hook, daemon=True)
                    t.start()
                    t.join(5)
                except Exception:
                    pass
            os._exit(3)
        time.sleep(0.015)


import os as _os  # noqa: E402
import threading as _threading  # noqa: E402

_threading.Thread(target=_kill_switch, daemon=True, name='f8-kill-switch').start()


@one_input
def clear_above(hwnd) -> int:
    """Minimize the ordinary windows stacked above the client that cover part of it (2026-12-13: the MetaTFT companion
    app sat over the client's results screen while the client was the foreground window, and the climb waited 30
    minutes). Always-on-top windows (our overlay, input popups) and our own processes are left. -> how many."""
    import os
    if coach_mode() or PAUSED.is_set():
        return 0
    import win32con
    try:
        cl, ct, cr, cb = win32gui.GetWindowRect(hwnd)
    except Exception:
        return 0
    above, me = [], os.getpid()

    def walk(h, _):
        if h == hwnd:
            return False
        if win32gui.IsWindowVisible(h) and not win32gui.IsIconic(h):
            l, t, r, b = win32gui.GetWindowRect(h)
            cover = max(0, min(r, cr) - max(l, cl)) * max(0, min(b, cb) - max(t, ct))
            topmost = win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOPMOST
            pid = win32process.GetWindowThreadProcessId(h)[1]
            if cover > 0.25 * (cr - cl) * (cb - ct) and not topmost and pid != me and win32gui.GetWindowText(h) \
                    and win32gui.GetClassName(h) not in ('Progman', 'WorkerW', 'Shell_TrayWnd'):
                above.append(h)
        return True
    try:
        win32gui.EnumWindows(walk, None)
    except Exception:
        pass                                    # EnumWindows raises when the callback stops it
    minimized = 0
    for h in above:
        try:
            send_input(win32gui.ShowWindow, h, win32con.SW_MINIMIZE)
            minimized += 1
        except Paused:
            break
        except Exception:
            pass
    return minimized


def _tap_window_key(vk):
    up = lambda: user32.keybd_event(vk, 0, 2, 0)
    press_input(lambda: user32.keybd_event(vk, 0, 0, 0), up)
    release_input(up)


@one_input
def bring_to_front(hwnd) -> bool:
    """Do not take focus away from a person, including after focus recovery has started."""
    try:
        _refuse_after_f7()
        return _focus_game(hwnd)
    except Paused:
        return False


def _focus_game(hwnd) -> bool:
    """Put the TFT window in front (test runs only: the machine is dedicated to TFT)."""
    if coach_mode():
        return False                     # the person's own windows stay as they are
    import win32con
    if win32gui.GetForegroundWindow() == hwnd:
        return True
    kernel32 = ctypes.WinDLL('kernel32')
    fg = win32gui.GetForegroundWindow()
    fg_thread = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
    me = kernel32.GetCurrentThreadId()
    attached = False
    try:
        if fg_thread and fg_thread != me:
            attached = send_input(user32.AttachThreadInput, fg_thread, me, True)
        if win32gui.IsIconic(hwnd):
            send_input(win32gui.ShowWindow, hwnd, win32con.SW_RESTORE)
        send_input(win32gui.BringWindowToTop, hwnd)
        try:
            send_input(win32gui.SetForegroundWindow, hwnd)
        except Exception:
            # Windows may refuse; a bare Alt tap makes this process eligible
            _tap_window_key(0x12)
            send_input(win32gui.SetForegroundWindow, hwnd)
    except Exception:
        pass
    finally:
        if attached:
            user32.AttachThreadInput(fg_thread, me, False)
    time.sleep(0.15)
    _refuse_after_f7()
    if win32gui.GetForegroundWindow() != hwnd and fg and _shell_flyout(fg):
        # Quick settings / Start / Search keep the foreground against SetForegroundWindow: the
        # whole of game 20261010-093812 was played by nobody behind Quick settings. Escape closes them.
        _tap_window_key(0x1B)
        time.sleep(0.3)
        try:
            send_input(win32gui.SetForegroundWindow, hwnd)
        except Exception:
            pass
        time.sleep(0.15)
    fg = win32gui.GetForegroundWindow()
    if fg != hwnd and fg and not _shell_flyout(fg):
        # another app's window keeps the foreground (2026-12-13: the MetaTFT companion app opened over the client at
        # the end of a game and the loop waited 30 min on "TFT client phase EndOfGame"): it is minimized, not closed
        try:
            send_input(win32gui.ShowWindow, fg, win32con.SW_MINIMIZE)
            time.sleep(0.3)
            send_input(win32gui.SetForegroundWindow, hwnd)
        except Exception:
            pass
        time.sleep(0.15)
    _refuse_after_f7()
    return win32gui.GetForegroundWindow() == hwnd


def _shell_flyout(h) -> bool:
    """A Windows shell surface (Quick settings, notification centre, Start, Search) in front."""
    try:
        cls = win32gui.GetClassName(h)
    except Exception:
        return False
    return cls in ('ControlCenterWindow', 'Windows.UI.Core.CoreWindow', 'Shell_TrayWnd',
                   'NotifyIconOverflowWindow', 'XamlExplorerHostIslandWindow')


@dataclass
class Client:
    hwnd: int
    left: int
    top: int
    width: int
    height: int

    def to_screen(self, p):
        """1080p reference point -> screen. HUD scales with height; most of it is
        centred, the item bench is left-anchored ('L'), the player list right ('R')."""
        s = self.height / 1080
        anchor = p[2] if len(p) > 2 else 'C'
        if anchor == 'L':
            x = p[0] * s
        elif anchor == 'R':
            x = self.width - (1920 - p[0]) * s
        else:
            x = self.width / 2 + (p[0] - 960) * s
        return self.left + round(x), self.top + round(p[1] * s)

    def from_screen(self, pt, anchor='C'):
        """Screen point -> 1080p reference point in the given anchor."""
        s = self.height / 1080
        x, y = (pt[0] - self.left) / s, (pt[1] - self.top) / s
        if anchor == 'R':
            x = 1920 - (self.width / s - x)
        elif anchor != 'L':
            x = 960 + x - self.width / s / 2
        return x, y


def live_rect(hwnd):
    """The window's client area on screen now: (left, top, width, height), or None."""
    try:
        _, _, w, h = win32gui.GetClientRect(hwnd)
        x, y = win32gui.ClientToScreen(hwnd, (0, 0))
        return x, y, w, h
    except Exception:
        return None


def settled_client(timeout=120.0, steady=3.0):
    """The TFT window once its size has held for `steady` s: it opens as a small window and only then goes
    borderless fullscreen (run 20261010-002419: measured at 1729x1123 while opening, captured that crop for the
    whole game and never read a stage - 25 minutes blind, 8th)."""
    end, last, since = time.time() + timeout, None, None
    while time.time() < end:
        c = find_client()
        rect = (c.left, c.top, c.width, c.height) if c else None
        if rect and rect == last:
            if time.time() - since >= steady:
                return c
        else:
            last, since = rect, time.time()
        time.sleep(0.5)
    return find_client()


def find_client() -> Client | None:
    found = []

    def visit(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            exe = psutil.Process(pid).name().lower()
        except Exception:
            return
        if exe in TFT_EXES:
            _, _, w, h = win32gui.GetClientRect(hwnd)
            if w >= 640 and h >= 360:
                x, y = win32gui.ClientToScreen(hwnd, (0, 0))
                found.append(Client(hwnd, x, y, w, h))

    win32gui.EnumWindows(visit, None)
    return max(found, key=lambda c: c.width * c.height) if found else None


def _fast_capture_recovery():
    """When Windows takes the screen image away (a scene change, a display-mode switch), dxcam retries
    with a growing wait: 0.25 s steps for 5 s, then 2 s steps - the screen came back to us seconds after
    the game showed it again. Retry every 0.05 s instead, and print dxcam's recovery messages so the run
    log shows each loss."""
    import logging
    from dxcam.core import dxgi_errors
    dxgi_errors.ProgressiveWait.next_delay_seconds = lambda self: 0.05
    lg = logging.getLogger('dxcam')
    if not lg.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter('CAPTURE: %(message)s'))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)


class Capture:
    """Always-running DXGI capture of the client region; read() returns the
    newest frame (RGB numpy) and its capture time.

    One pump thread takes every frame from dxcam and keeps the newest; every reader gets each new frame. dxcam's
    get_latest_frame clears one shared "new frame" flag, so with several readers (the game loop, the Watcher, the
    carousel recorder) each frame went to only one of them and the loop waited for the next (the user, 2026-10-11:
    carousel looks 0.6-1.1 s apart; replayed on 32 recorded carousels the chaser got its target 26 times at a look
    every 0.35 s and 0 times at 1.0 s)."""

    STALL = 0.5                     # a read that waited this long for a frame is logged

    def __init__(self, client: Client, fps=30):
        import dxcam
        _fast_capture_recovery()
        self.client = client
        self.stalls = []                # (time, seconds waited): the loop logs and empties it
        self.cam = dxcam.create(output_color='RGB')
        # exclusive fullscreen switches the display mode, but Windows may still
        # report the old window size: trust the capture output's real size
        ow, oh = self.cam.width, self.cam.height
        if client.width > ow or client.height > oh or (client.left <= 0 and client.top <= 0
                                                        and client.width >= ow):
            client.left, client.top, client.width, client.height = 0, 0, ow, oh
        region = (client.left, client.top, client.left + client.width, client.top + client.height)
        self.fps = fps
        self.cam.start(region=region, target_fps=fps, video_mode=True)
        self._last = None
        self.raw = None
        self._rect_at = time.time()
        import threading
        self._cond = threading.Condition()
        self._small_lock = threading.Lock()
        self._latest = None             # (raw, perception frame, capture time, sequence number)
        self._seq = 0
        self._seen = threading.local()  # per reader: the last sequence number it was given
        self._win_lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._pump, name='capture-pump', daemon=True).start()

    def _pump(self):
        """Every new frame, kept as the newest; _small downscales it when a reader takes it."""
        while self._running:
            try:
                frame = self.cam.get_latest_frame()
            except Exception:
                frame = None
            if frame is None:
                time.sleep(0.02)          # stopped (a window change restarts it) or not started yet
                continue
            raw = np.asarray(frame)
            with self._cond:
                self._seq += 1
                self._latest = [raw, None, time.time(), self._seq]
                self._cond.notify_all()

    def _small(self, latest):
        """The frame for perception (at most 1080 high), made once, by the first reader that takes it. Made for all 30
        frames a second it kept some 3 cores busy (2026-12-31: the harness used 5.3 of a full PC's 16) for the ~10
        that anything looked at."""
        import cv2
        with self._small_lock:
            if latest[1] is None:
                raw = latest[0]
                h, w = raw.shape[:2]
                latest[1] = (cv2.resize(raw, (round(w * 1080 / h), 1080), interpolation=cv2.INTER_AREA)
                             if h > 1100 else raw)
            return latest[1]

    def follow_window(self):
        """The window moved or changed size (it went fullscreen after we measured it): capture its new area,
        and update the client in place so input mapping follows. Checked every 2 s by read()."""
        if not self._win_lock.acquire(blocking=False):
            return False                  # another reader is checking it right now
        try:
            return self._follow_window()
        finally:
            self._win_lock.release()

    def _follow_window(self):
        self._rect_at = time.time()
        rect = live_rect(self.client.hwnd)
        if not rect or rect[2] < 640 or rect[3] < 360:
            return False
        c = self.client
        ow, oh = self.cam.width, self.cam.height
        x, y, w, h = rect
        if w > ow or h > oh or (x <= 0 and y <= 0 and w >= ow):
            x, y, w, h = 0, 0, ow, oh
        if (x, y, w, h) == (c.left, c.top, c.width, c.height):
            return False
        print(f'WINDOW: the TFT window is now {w}x{h} at {x},{y} (was {c.width}x{c.height} at {c.left},{c.top}) - '
              f'capturing the new area', flush=True)
        try:
            self.cam.stop()
        except Exception:
            pass
        c.left, c.top, c.width, c.height = x, y, w, h
        self.cam.start(region=(x, y, x + w, y + h), target_fps=self.fps, video_mode=True)
        self._last = None
        return True

    def read(self):
        if time.time() - getattr(self, '_rect_at', 0) > 2.0:
            self.follow_window()
        return self._read()

    def _read(self, small=True):
        """Newest frame for perception, at most 1080 high (the calibration
        height; a native 2560x1600 frame becomes 1728x1080). The untouched
        frame is kept in .raw for full-resolution snapshots. Input mapping uses
        the real window size, so the downscale never affects clicks."""
        t0 = time.time()
        seen = getattr(self._seen, 'seq', 0)
        with self._cond:                  # a frame this reader has not had yet (each reader gets every frame)
            self._cond.wait_for(lambda: self._latest is not None and self._latest[3] != seen, timeout=1.0)
            latest = self._latest
        waited = time.time() - t0
        if waited > self.STALL:
            self.stalls.append((round(t0, 2), round(waited, 2)))
            print(f'CAPTURE: no frame for {waited:.1f}s', flush=True)
        if latest is not None and latest[3] != seen:
            self._seen.seq = latest[3]
            self._seen.raw = latest[0]
            self.raw = latest[0]
            if small:
                self._last = (self._small(latest), latest[2])
            else:
                return latest[0], latest[2]
        return self._last

    def read_raw(self):
        """The newest full-resolution frame this reader has not had yet (the carousel recorder), or None."""
        got = self._read(small=False)
        return getattr(self._seen, 'raw', None) if got is not None else None

    def close(self):
        self._running = False
        try:
            self.cam.stop()
        except Exception:
            pass


def window_desc(hwnd) -> str:
    """'title' [class] process.exe - to name whatever took the foreground or sits under a click."""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        import psutil
        exe = psutil.Process(pid).name()
    except Exception:
        exe = '?'
    try:
        return f"{win32gui.GetWindowText(hwnd)!r} [{win32gui.GetClassName(hwnd)}] {exe}"
    except Exception:
        return f'hwnd {hwnd} {exe}'


def overwolf_running() -> bool:
    """Overwolf (the MetaTFT companion) injects an overlay into the game that can take its
    mouse and keyboard input (run20: ~30 of 45 inputs lost from 2-5 to 3-5 with it running)."""
    try:
        import psutil
        return any((p.info['name'] or '').lower().startswith('overwolf') for p in psutil.process_iter(['name']))
    except Exception:
        return False


user32.GetKeyboardLayout.restype = ctypes.c_void_p
user32.LoadKeyboardLayoutW.restype = ctypes.c_void_p
WM_INPUTLANGCHANGEREQUEST = 0x0050


def game_layout(hwnd) -> int:
    """The keyboard layout (HKL) of the game window's thread: low word 0x0804 = Chinese, where an
    IME would turn the F/D/E/W hotkeys into composition text."""
    tid, _ = win32process.GetWindowThreadProcessId(hwnd)
    return user32.GetKeyboardLayout(tid) or 0


class Input:
    def __init__(self, client: Client, dry_run=False, auto_focus=False):
        self.client = client
        self.dry_run = dry_run
        self.auto_focus = auto_focus
        self.stopped = False
        self.focus_steals = []           # times another window had the foreground when we sent input
        self.blocked = []                # (time, point, window) a click target covered by another window
        self.layout_fixes = []           # (time, layout) the game's keyboard layout was not Latin
        self.log = []

    # -- guards ----------------------------------------------------------------
    def check(self):
        if self.stopped or user32.GetAsyncKeyState(VK_F8) & 0x8000:
            self.stopped = True
            raise Stopped('F8 stop')
        if coach_mode():
            raise ExecutorOff('Coach Mode: the person plays')
        if _not_accepted():
            raise ExecutorOff('F7: the loop has not dropped the old plan yet')
        if PAUSED.is_set():
            raise Paused('F7 pause')
        if not self.dry_run:
            self.release_stuck_buttons()
        if not self.dry_run and win32gui.GetForegroundWindow() != self.client.hwnd:
            other = window_desc(win32gui.GetForegroundWindow())
            if not (self.auto_focus and bring_to_front(self.client.hwnd)):
                from tft_player.player import NotForeground
                raise NotForeground()
            # the game drops input that arrives just as it regains focus: record it and let it settle
            self.focus_steals.append((time.time(), other))
            print(f'INPUT: focus taken back from {other}')
            time.sleep(0.3)


    @one_input
    def release_stuck_buttons(self):
        """No mouse button may be down before an input of ours (we never hold one between
        inputs). A held right button made the game ignore every click and drag for 470 s in
        run22; a release from here could not clear it, only a real click did. Release what we
        can; if it stays down, say so and don't send the input."""
        held = [b for b, vk in (('left', 1), ('right', 2)) if user32.GetAsyncKeyState(vk) & 0x8000]
        if not held:
            return
        for b in held:
            send_input(pydirectinput.mouseUp, button=b)
        time.sleep(0.05)
        still = [b for b, vk in (('left', 1), ('right', 2)) if user32.GetAsyncKeyState(vk) & 0x8000]
        if still and time.time() - getattr(self, '_mwb_closed_at', 0) > 60:
            # Mouse Without Borders holds it (game 79's lobby): it is closed and the button looked at again (the owner,
            # 2026-11-08: "when such problems happen, you should automatically close the MWB and try")
            from tft_player.setup import close_mwb
            self._mwb_closed_at = time.time()
            left = close_mwb(wait=5)
            print(f'INPUT: the {"/".join(still)} mouse button is held down outside the bot - Mouse Without Borders '
                  f'closed{" (still running: " + ", ".join(left) + ")" if left else ""}', flush=True)
            for b in still:
                send_input(pydirectinput.mouseUp, button=b)
            time.sleep(0.05)
            still = [b for b, vk in (('left', 1), ('right', 2)) if user32.GetAsyncKeyState(vk) & 0x8000]
        if still:
            if time.time() - getattr(self, '_held_said', 0) > 5:
                self._held_said = time.time()
                print(f'INPUT: the {"/".join(still)} mouse button is held down outside the bot (a physical '
                      f'button, or Mouse Without Borders from another PC) - the game ignores clicks until it '
                      f'is released: click it once')
            from tft_player.player import NotForeground
            raise NotForeground()

    @one_input
    def keep_latin_layout(self):
        """Hotkeys need a non-IME layout in the game window: a Chinese one gets switched to US."""
        if self.dry_run:
            return
        hkl = game_layout(self.client.hwnd)
        if hkl & 0xFFFF in (0x0804, 0x0404, 0x0411, 0x0412):     # zh-CN, zh-TW, ja, ko: IME layouts
            us = user32.LoadKeyboardLayoutW('00000409', 0)
            send_input(win32gui.PostMessage, self.client.hwnd, WM_INPUTLANGCHANGEREQUEST, 0, us)
            self.layout_fixes.append((time.time(), hex(hkl)))
            print(f'INPUT: the game window had keyboard layout {hex(hkl)} (IME): switched to US')
            time.sleep(0.2)

    def diagnose(self, p=None) -> dict:
        """The input conditions right now, for a failed action: foreground, the game's keyboard
        layout, where the cursor is and which window is under it (and under the target)."""
        out = {}
        try:
            out['foreground'] = window_desc(win32gui.GetForegroundWindow())
            out['game_foreground'] = win32gui.GetForegroundWindow() == self.client.hwnd
            out['layout'] = hex(game_layout(self.client.hwnd))
            cx, cy = win32gui.GetCursorPos()
            out['cursor'] = (cx, cy)
            out['under_cursor'] = window_desc(user32.GetAncestor(win32gui.WindowFromPoint((cx, cy)), 2))
            if p is not None:
                tx, ty = self.client.to_screen(p)
                out['target'] = (tx, ty)
                out['under_target'] = window_desc(user32.GetAncestor(win32gui.WindowFromPoint((tx, ty)), 2))
            out['buttons_down'] = [b for b, vk in (('left', 1), ('right', 2)) if user32.GetAsyncKeyState(vk) & 0x8000]
        except Exception as e:
            out['error'] = repr(e)
        return out

    @one_input
    def clear_at(self, p):
        """The window under the click point must be the game's: another top window there takes
        the click. Name it, put the game on top, and check again."""
        if self.dry_run:
            return
        x, y = self.client.to_screen(p)
        for attempt in range(2):
            h = win32gui.WindowFromPoint((x, y))
            root = user32.GetAncestor(h, 2) if h else 0          # GA_ROOT
            if not root or root == self.client.hwnd:
                return
            desc = window_desc(root)
            self.blocked.append((time.time(), (x, y), desc))
            print(f'INPUT: click point {x},{y} is covered by {desc} - bringing the game to the top')
            bring_to_front(self.client.hwnd)
            send_input(win32gui.BringWindowToTop, self.client.hwnd)
            time.sleep(0.2)

    @one_input
    def ensure_front(self):
        """Called every tick: a covered TFT window also means unreadable frames."""
        if coach_mode():                                   # the person's windows are theirs: covered = wait
            return self.dry_run or win32gui.GetForegroundWindow() == self.client.hwnd
        if self.auto_focus and not self.dry_run and win32gui.GetForegroundWindow() != self.client.hwnd:
            other = window_desc(win32gui.GetForegroundWindow())
            ok = bring_to_front(self.client.hwnd)
            self.focus_steals.append((time.time(), other))
            print(f'INPUT: the game lost the foreground to {other}; taken back: {ok}')
            return ok
        return True

    def _record(self, kind, *args):
        self.log.append((time.time(), kind, args))

    # -- primitives (1080p reference coordinates) ---------------------------
    @one_input
    def move(self, p):
        if not self.dry_run:
            self.mouse_taken()
        self._move_screen(self.client.to_screen(p))

    @one_input
    def mouse_taken(self):
        if coach_mode():
            raise ExecutorOff('Coach Mode: the person plays')     # (never closes Mouse Without Borders for it either)
        """The owner (2026-11-08): when Windows refuses our mouse input, Mouse Without Borders is closed automatically
        and the input tried again (at most once a minute; its main processes need the owner's yes on a Windows prompt,
        waited for 5 s here). Still refused: the input is not sent, its step stays to do."""
        from tft_player.setup import close_mwb, mouse_accepted
        if mouse_accepted() or mouse_accepted():          # a single refusal also comes with the mouse working
            return
        if time.time() - getattr(self, '_mwb_closed_at', 0) > 60:
            self._mwb_closed_at = time.time()
            left = close_mwb(wait=5)
            ok = mouse_accepted()
            print(f'INPUT: Windows refused our mouse input - Mouse Without Borders '
                  f'{"still running (" + ", ".join(left) + ")" if left else "closed"}; the mouse is '
                  f'{"taken again" if ok else "still refused"}', flush=True)
            if ok:
                return
        from tft_player.player import NotForeground
        raise NotForeground()

    @one_input
    def _move_screen(self, p):
        """Move in screen pixels after the reference point's anchor has been resolved."""
        if coach_mode():
            raise ExecutorOff('Coach Mode: the person plays')
        x, y = round(p[0]), round(p[1])
        if not self.dry_run:
            send_input(user32.SetCursorPos, x, y)
            # plus a real mouse-move event (a 1px SendInput nudge there and back): after a
            # bare SetCursorPos the game can keep its old hover target, and E then sold a
            # different unit than the one under the cursor (action test, 2026-09-27).
            # Absolute SendInput moves are ignored on this machine.
            send_input(pydirectinput.moveRel, 1, 0, relative=True)
            send_input(pydirectinput.moveRel, -1, 0, relative=True)
            for attempt in range(4):
                cx, cy = win32gui.GetCursorPos()
                if abs(cx - x) <= 3 and abs(cy - y) <= 3:
                    break
                # something moved it away (Mouse Without Borders parks it at the screen edge)
                print(f'INPUT: cursor is at {cx},{cy}, not at the target {x},{y} - placing it again')
                time.sleep(0.05)
                send_input(user32.SetCursorPos, x, y)
            else:
                from tft_player.player import NotForeground
                raise NotForeground()          # the click would land elsewhere: don't send it

    @one_input
    def hover(self, p, steps=8, duration=0.15):
        """Glide the cursor to p: hover tooltips need motion over the target."""
        self.check()
        self._record('hover', p)
        if self.dry_run:
            return
        pt = ctypes.wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        x0, y0 = self.client.from_screen((pt.x, pt.y), p[2] if len(p) > 2 else 'C')
        for i in range(1, steps + 1):
            self.move((x0 + (p[0] - x0) * i / steps, y0 + (p[1] - y0) * i / steps) + tuple(p[2:]))
            time.sleep(duration / steps)

    @one_input
    def click(self, p, button='left'):
        self.check()
        self.clear_at(p)
        self._record('click', p, button)
        if self.dry_run:
            return
        self.move(p)
        time.sleep(0.02)
        up = lambda: pydirectinput.mouseUp(button=button)
        press_input(lambda: pydirectinput.mouseDown(button=button), up)
        try:
            time.sleep(0.03)
        finally:
            release_input(up)

    KEY_HOLD = 0.06

    @one_input
    def key(self, k, at=None):
        """Press a game hotkey; `at` hovers a point first (E sell, W place)."""
        self.check()
        self.keep_latin_layout()
        self._record('key', k, at)
        if self.dry_run:
            return
        if at is not None:
            self.move(at)
            time.sleep(0.03)
        up = lambda: pydirectinput.keyUp(k)
        press_input(lambda: pydirectinput.keyDown(k), up)
        # held over two game frames: on this machine under load (~15-25 fps) a 30 ms tap went unanswered - E sells
        # failed on 12-30% of sells from 2026-10-13 on, 0-7% before, most with time left and the unit hovered
        try:
            time.sleep(self.KEY_HOLD)
        finally:
            release_input(up)

    @one_input
    def drag(self, a, b, duration=0.12, hold=0.03):
        """hold: seconds the mouse rests on a before the press, and on b before the release. ITEM_HOLD for a drag off the
        item bench: the game follows with a lag there (benchmark 20270101-073942, video: 3-1 the Tear was never picked
        up; 4-5 it was still next to the item bench when the mouse was on the unit, and went back)."""
        self.check()
        self.clear_at(a)
        self.clear_at(b)
        self._record('drag', a, b)
        if self.dry_run:
            return
        start, end = self.client.to_screen(a), self.client.to_screen(b)
        self.move(a)
        time.sleep(hold)
        up = lambda: pydirectinput.mouseUp()
        press_input(lambda: pydirectinput.mouseDown(), up)
        try:
            # Let the game sample the press before crossing another unit's body.
            # Game 63 4-1's first 1/6 step crossed bench slot 1 and picked up Krug.
            time.sleep(0.12)
            distance = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
            first = min(1.0, 4 * self.client.height / 1080 / distance)
            self._move_screen((start[0] + (end[0] - start[0]) * first,
                               start[1] + (end[1] - start[1]) * first))
            time.sleep(0.06)
            steps = 6
            for i in range(1, steps + 1):
                fraction = first + (1 - first) * i / steps
                self._move_screen((start[0] + (end[0] - start[0]) * fraction,
                                   start[1] + (end[1] - start[1]) * fraction))
                time.sleep(duration / steps)
            time.sleep(hold)
        finally:
            release_input(up)

    @one_input
    def drag_hover(self, a, b, hover=1.0):
        """Press on a, move onto b, stay there `hover` seconds, release: how the game links two things (the user,
        2026-10-10: the BFF to its Sprykin rider, Taric to his ally - a progress bar fills while hovering, ~1 s)."""
        self.check()
        self.clear_at(a)
        self.clear_at(b)
        self._record('drag_hover', a, b)
        if self.dry_run:
            return
        start, end = self.client.to_screen(a), self.client.to_screen(b)
        self.move(a)
        time.sleep(0.03)
        up = lambda: pydirectinput.mouseUp()
        press_input(lambda: pydirectinput.mouseDown(), up)
        try:
            time.sleep(0.06)
            for i in range(1, 7):
                self._move_screen((start[0] + (end[0] - start[0]) * i / 6,
                                   start[1] + (end[1] - start[1]) * i / 6))
                time.sleep(0.02)
            time.sleep(hover)
        finally:
            release_input(up)


class ScreenRecorder:
    """A full video of the game (the user, 2026-10-10: every game recorded, a real video, not frames): ffmpeg in
    its own process grabs the display by Desktop Duplication and encodes on the GPU, so the player's loop pays
    little. 15 fps (30 took capture from ~25 to 15 fps in run 20261010-235723, with the profiler also on), scaled to
    1080 high. Fragmented mp4: the file plays even if the process is killed mid-game. ffmpeg comes from the
    imageio-ffmpeg package.

    The encoder is the first of ENCODERS this machine runs: Intel Quick Sync, NVIDIA, AMD, then the CPU - one that
    exits within START_S is replaced by the next (a PC without Intel graphics recorded nothing with Quick Sync only).
    Frames keep the times Desktop Duplication gives them: a constant frame rate filled the gaps with copies the
    encoder could not keep up with, and the video stopped 9-12 minutes in (games 80-88, "More than 10000 frames
    duplicated"; game 79, on the source's times, was whole)."""
    # gdi-*: the screen through GDI when desktop duplication has no free session ("Too many open duplication
    # sessions": run 20261212-234626, a 1st place recorded nothing - the harness's own capture and another app held
    # them); 25 fps at 2560x1600 with Quick Sync
    ENCODERS = ('qsv', 'nvenc', 'amf', 'x264', 'gdi-qsv', 'gdi-x264')
    START_S = 3

    def __init__(self, path, output_idx=0, fps=15, encoders=ENCODERS):
        import os
        import threading
        self.path = path
        self.hq = os.environ.get('TFT_VIDEO_HQ') == '1'      # --video-hq: 30 fps, native size, quality 20
        self.fps = 30 if self.hq else fps
        self.output_idx = output_idx
        self.log = open(str(path) + '.ffmpeg.log', 'w', encoding='utf-8')
        self.lock = threading.Lock()
        self.stopped = False
        self.encoder = None
        self.proc = self._start(encoders[0])
        if len(encoders) > 1:
            threading.Thread(target=self._fallback, args=(encoders[1:],), daemon=True).start()

    def _cmd(self, enc):
        import imageio_ffmpeg
        quality = '20' if self.hq else '28'
        grab = f'ddagrab=output_idx={self.output_idx}:framerate={self.fps}'
        if enc.startswith('gdi-'):
            pre = ['-f', 'gdigrab', '-framerate', str(self.fps), '-i', 'desktop']
            scale = '' if self.hq else 'scale=-2:1080,'
            codec = (['-vf', scale + 'format=nv12', '-c:v', 'h264_qsv', '-global_quality', quality] if enc == 'gdi-qsv' else
                     ['-vf', scale + 'format=yuv420p', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', quality])
            return ([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'warning', '-y'] + pre + codec
                    + (['-bf', '0'] if self.hq else []) + ['-movflags', '+frag_keyframe+empty_moov', str(self.path)])
        if enc == 'qsv':
            pre = ['-init_hw_device', 'd3d11va']
            graph = grab + ',hwmap=derive_device=qsv,vpp_qsv=' + ('format=nv12' if self.hq else 'w=-1:h=1080:format=nv12')
            codec = ['-c:v', 'h264_qsv', '-global_quality', quality]
        else:
            pre = []
            graph = grab + ',hwdownload,format=bgra' + ('' if self.hq else ',scale=-2:1080') + ',format=nv12'
            codec = {'nvenc': ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', quality],
                     'amf': ['-c:v', 'h264_amf', '-rc', 'cqp', '-qp_i', quality, '-qp_p', quality],
                     'x264': ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', quality]}[enc]
        # no B-frames at high quality (game 79: "Non-monotonic DTS" all game with them)
        return ([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'warning', '-y'] + pre
                + ['-filter_complex', graph] + codec + (['-bf', '0'] if self.hq else [])
                + ['-movflags', '+frag_keyframe+empty_moov', str(self.path)])

    def _start(self, enc):
        import subprocess
        self.encoder = enc
        self.log.write(f'--- encoder {enc}\n')
        self.log.flush()
        return subprocess.Popen(self._cmd(enc), stdin=subprocess.PIPE, stdout=self.log, stderr=self.log,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def _fallback(self, rest):
        import time
        for enc in rest:
            t0 = time.time()
            while time.time() - t0 < self.START_S:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.2)
            with self.lock:
                if self.stopped or self.proc.poll() is None:
                    return
                self.proc = self._start(enc)

    def stop(self):
        """'q' lets ffmpeg finish the file; killed if it does not within 10 s."""
        with self.lock:
            self.stopped = True
            if self.proc.poll() is None:
                try:
                    self.proc.communicate(b'q', timeout=10)
                except Exception:
                    self.proc.kill()
            self.log.close()


_PROFILER = []


def start_profiler(path, rate=50):
    """A sampling profile of this whole process (every thread, waiting included) by py-spy in its own process,
    for finding what slows the loop (the user, 2026-10-10: slow reads, 1.5-2x the earlier games). It reads our
    memory from outside without pausing us, and writes `path` (speedscope JSON, tools/profile_report.py) when
    this process exits. One per process: a multi-game run profiles all its games into the first run folder."""
    import os
    import subprocess
    if _PROFILER:
        return None
    exe = os.path.join(sys.prefix, 'Scripts', 'py-spy.exe')
    if not os.path.exists(exe):
        raise FileNotFoundError(exe)
    log = open(str(path) + '.log', 'w', encoding='utf-8')
    _PROFILER.append(subprocess.Popen(
        [exe, 'record', '--pid', str(os.getpid()), '--rate', str(rate), '--threads', '--idle', '--nonblocking',
         '--format', 'speedscope', '-o', str(path)],
        stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)))
    return path
