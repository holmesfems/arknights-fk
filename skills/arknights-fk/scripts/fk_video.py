"""Arknights recording analysis: use the cost bar as a game-tick clock.

The cost bar under the cost number fills once per cost point (30 game ticks).
Counting how far it moves between recorded frames gives the game tick of every
frame, independent of game speed (1x/2x), pauses, duplicated or dropped frames.

Subcommands
  timeline VIDEO [--bar X0,X1,Y0,Y1] [--counter X,Y,W,H] [--out DIR]
      Writes DIR/timeline.csv (frame, bar_end_px, tick) and DIR/summary.json
      (bar box, px per tick, counter-change frames with ticks, paused segments).
  sheet VIDEO --timeline DIR --ticks A:B --crop X,Y,W,H [--extra X,Y,W,H ...] [--out FILE]
      Contact sheet with the first frame of every tick in [A, B], labelled
      "frame tN", so a person/Claude can read when a shadow, silhouette, stop
      mark or the full enemy counter first appears.
  frame VIDEO --at FRAME [--crop X,Y,W,H] [--out FILE]
      Save one frame (to find crop boxes).

Run with `python -I fk_video.py ...`. Needs opencv-python and numpy.
"""
import argparse, csv, json, os, sys
import cv2
import numpy as np


def box(s):
    return [int(v) for v in s.split(',')]


def open_video(path):
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        sys.exit(f'cannot open {path} (still being recorded? OBS mp4 needs the recording stopped)')
    return c


def detect_bar(path, samples=240):
    """Find the cost bar: a white horizontal run in the bottom-right whose left
    edge never moves while its length changes."""
    c = open_video(path)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(c.get(3)); H = int(c.get(4))
    x0, x1, y0, y1 = int(W * 0.72), W, int(H * 0.68), int(H * 0.88)
    lefts, ends = [], []
    for i in np.linspace(n * 0.05, n * 0.95, samples).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = c.read()
        if not ok:
            continue
        g = im[y0:y1, x0:x1].min(axis=2) > 190
        L = np.full(g.shape[0], -1); E = np.full(g.shape[0], -1)
        for y in range(g.shape[0]):
            xs = np.where(g[y])[0]
            if len(xs) >= 3:
                run = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)[0]
                L[y], E[y] = run[0], run[-1] + 1
        lefts.append(L); ends.append(E)
    lefts = np.array(lefts); ends = np.array(ends)
    best, by = -1, None
    for y in range(lefts.shape[1]):
        l = lefts[:, y]; e = ends[:, y]; ok = l >= 0
        if ok.sum() < samples * 0.4:
            continue
        mode = np.bincount(l[ok]).argmax()
        steady = (np.abs(l[ok] - mode) <= 1).mean()
        spread = np.percentile(e[ok] - l[ok], 95) - np.percentile(e[ok] - l[ok], 5)
        score = steady * spread
        if steady > 0.8 and score > best:
            best, by, bl = score, y, mode
    if by is None:
        sys.exit('cost bar not found; pass --bar X0,X1,Y0,Y1 (see `frame` subcommand)')
    # thicken to the band of rows sharing this left edge
    rows = [y for y in range(lefts.shape[1])
            if (np.abs(lefts[:, y] - bl) <= 1).mean() > 0.6]
    rows = [y for y in rows if abs(y - by) <= 4]
    return [int(x0 + bl - 6), int(x1), int(y0 + min(rows)), int(y0 + max(rows) + 1)]


def timeline(args):
    bar = box(args.bar) if args.bar else detect_bar(args.video)
    bx0, bx1, by0, by1 = bar
    c = open_video(args.video)
    W = int(c.get(3)); H = int(c.get(4))
    cnt = box(args.counter) if args.counter else None
    ends, cdiff, prev = [], [], None
    while True:
        ok, im = c.read()
        if not ok:
            break
        row = im[by0:by1, bx0:bx1].min(axis=2).min(axis=0)
        xs = np.where(row > 180)[0]
        if len(xs):
            run = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)[0]
            ends.append(int(run[-1] + 1 - run[0]))
        else:
            ends.append(-1)
        if cnt:
            cx, cy, cw, ch = cnt
            g = cv2.resize(im[cy:cy + ch, cx:cx + cw], (64, 24)).astype(np.int16)
            cdiff.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
        else:
            cdiff.append(0.0)
    e = np.array(ends, float)
    # widths cluster at e0 + k*px (k = 0..29); use widths seen on >= 3 frames
    vals, counts = np.unique(e[e > 0].astype(int), return_counts=True)
    common = vals[counts >= 3]
    e0, e29 = float(common.min()), float(common.max())
    px = (e29 - e0) / 29.0
    phase = np.where(e > 0, np.clip(np.round((e - e0) / px), 0, 29), -1).astype(int)
    tick = np.zeros(len(e), int); t = 0; last = None
    for k in range(len(e)):
        p = phase[k]
        if p >= 0:
            if last is not None:
                if p < last - 15:      # wrapped to the next cost point
                    t += p + 30 - last
                elif p > last:
                    t += p - last
            last = p
        tick[k] = t
    # paused segments: tick unchanged for >= 20 frames
    pauses, s = [], 0
    for k in range(1, len(tick) + 1):
        if k == len(tick) or tick[k] != tick[s]:
            if k - s >= 20:
                pauses.append([s, k - 1, int(tick[s])])
            s = k
    changes = [[k, int(tick[k]), round(cdiff[k], 1)] for k in range(1, len(cdiff)) if cdiff[k] > args.counter_threshold]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'timeline.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['frame', 'bar_px', 'tick'])
        w.writerows(zip(range(len(e)), e.astype(int), tick))
    summ = {'video': args.video, 'frames': len(e), 'bar_box': bar, 'px_per_tick': round(px, 3),
            'bar_px_at_phase0': e0,
            'counter_box': cnt, 'counter_changes[frame,tick,diff]': changes,
            'paused[from,to,tick]': pauses}
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'paused[from,to,tick]'}, ensure_ascii=False)[:3000])
    print(f'{len(pauses)} paused segments; last tick {int(tick[-1])}')


def load_ticks(d):
    with open(os.path.join(d, 'timeline.csv')) as f:
        r = csv.reader(f); next(r)
        return np.array([int(row[2]) for row in r])


def sheet(args):
    ticks = load_ticks(args.timeline)
    a, b = [int(v) for v in args.ticks.split(':')]
    idx = np.where((ticks >= a) & (ticks <= b))[0]
    if not len(idx):
        sys.exit('no frames in that tick range')
    crops = [box(args.crop)] + [box(x) for x in (args.extra or [])]
    c = open_video(args.video); c.set(cv2.CAP_PROP_POS_FRAMES, int(idx[0]))
    tiles, last = [], None
    for k in range(int(idx[0]), int(idx[-1]) + 1):
        ok, im = c.read()
        if not ok:
            break
        t = int(ticks[k])
        if t == last:
            continue
        last = t
        parts = []
        for x, y, w, h in crops:
            p = im[y:y + h, x:x + w]
            parts.append(cv2.resize(p, (args.width, int(args.width * h / w))))
        tile = np.vstack(parts)
        cv2.putText(tile, f'{k} t{t}', (3, 18), 0, 0.55, (0, 255, 255), 2)
        tiles.append(tile)
    cols = args.cols
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    out = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(args.out, out)
    print(args.out, f'{len(tiles)} tiles')


def frame(args):
    c = open_video(args.video); c.set(cv2.CAP_PROP_POS_FRAMES, args.at)
    ok, im = c.read()
    if args.crop:
        x, y, w, h = box(args.crop); im = im[y:y + h, x:x + w]
    cv2.imwrite(args.out, im); print(args.out, im.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('timeline'); t.add_argument('video'); t.add_argument('--bar'); t.add_argument('--counter')
    t.add_argument('--counter-threshold', type=float, default=12.0); t.add_argument('--out', default='fk_out')
    s = sp.add_parser('sheet'); s.add_argument('video'); s.add_argument('--timeline', default='fk_out')
    s.add_argument('--ticks', required=True); s.add_argument('--crop', required=True); s.add_argument('--extra', action='append')
    s.add_argument('--width', type=int, default=320); s.add_argument('--cols', type=int, default=6); s.add_argument('--out', default='fk_sheet.jpg')
    f = sp.add_parser('frame'); f.add_argument('video'); f.add_argument('--at', type=int, required=True)
    f.add_argument('--crop'); f.add_argument('--out', default='fk_frame.png')
    a = p.parse_args()
    {'timeline': timeline, 'sheet': sheet, 'frame': frame}[a.cmd](a)


if __name__ == '__main__':
    main()
