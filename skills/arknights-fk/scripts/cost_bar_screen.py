"""Read the Arknights cost bar straight from the screen (read-only screen grab).

Used while Claude drives the game with computer use and the game is paused:
the bar length tells the tick within the current cost point (0-29).

  python -I cost_bar_screen.py                  -> {"width": px, "phase": est}
  python -I cost_bar_screen.py --sample 3       -> distinct widths seen in 3 s (calibration while running)
  python -I cost_bar_screen.py --calib out.png  -> save the searched crop

The phase estimate uses --px-per-tick. The default (5.33) is just the value from
one setup (a ~1755 px wide Google Play Games window on a portrait monitor); the
window size and aspect ratio differ between setups (monitor orientation, window
size), so measure it with --sample during battle first: neighbouring widths
differ by multiples of one tick. The search box is a fixed fraction of the
window and may need adjusting for other layouts (check with --calib).
Trust differences between readings more than the absolute phase.
Needs Pillow and numpy; Windows only.
"""
import argparse, ctypes, ctypes.wintypes as wt, json, sys, time
import numpy as np
from PIL import ImageGrab

ctypes.windll.user32.SetProcessDPIAware()
u = ctypes.windll.user32


def find_window(prefix):
    res = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def cb(h, l):
        n = u.GetWindowTextLengthW(h)
        if n and u.IsWindowVisible(h):
            b = ctypes.create_unicode_buffer(n + 1); u.GetWindowTextW(h, b, n + 1)
            if b.value.startswith(prefix):
                r = wt.RECT(); u.GetWindowRect(h, ctypes.byref(r)); res.append((r.left, r.top, r.right, r.bottom))
        return True
    u.EnumWindows(cb, 0)
    if not res:
        sys.exit(f'no visible window titled "{prefix}..."')
    return res[0]


def grab(bbox):
    return np.asarray(ImageGrab.grab(bbox=bbox, all_screens=True)).astype(np.int16)


def measure(im):
    g = im.min(axis=2) > 190
    best = None
    for y in range(g.shape[0]):
        xs = np.where(g[y])[0]
        if len(xs) < 3:
            continue
        run = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)[0]
        cand = (y, int(run[0]), int(run[-1] + 1 - run[0]))
        # the bar row is the one whose run starts furthest left among long-ish rows near the bottom
        if best is None or (cand[1] < best[1] - 2) or (abs(cand[1] - best[1]) <= 2 and cand[2] > best[2]):
            best = cand
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--title', default='アークナイツ')
    p.add_argument('--px-per-tick', type=float, default=5.33)
    p.add_argument('--sample', type=float)
    p.add_argument('--calib')
    a = p.parse_args()
    L, T, R, B = find_window(a.title)
    w, h = R - L, B - T
    # cost bar lives just under the cost number, bottom-right of the battle screen
    bbox = (L + int(w * 0.85), T + int(h * 0.80), R - 2, T + int(h * 0.84))
    if a.calib:
        from PIL import Image
        Image.fromarray(grab((L + int(w * 0.85), T + int(h * 0.70), R - 2, T + int(h * 0.85))).astype('uint8')).save(a.calib)
        print(json.dumps({'window': [L, T, R, B], 'bar_search_box': bbox})); return
    if a.sample:
        seen, t0 = set(), time.time()
        while time.time() - t0 < a.sample:
            m = measure(grab(bbox))
            if m:
                seen.add(m[2])
        print(sorted(seen)); return
    m = measure(grab(bbox))
    if not m:
        sys.exit('bar not found (not in battle, cost capped at 99 hides progress, or window covered)')
    print(json.dumps({'width': m[2], 'phase_est': round(m[2] / a.px_per_tick, 1), 'left': m[1], 'row': m[0]}))


if __name__ == '__main__':
    main()
