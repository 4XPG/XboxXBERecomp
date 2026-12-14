#!/usr/bin/env python3
"""Compares two playbacks of the same GPU trace (XBE_TRACE_PLAY), each in its own XBE_TRACE_OUT folder: the build
before a change (A) and after it (B). Frames whose pictures differ (by their hashes in frames.csv), frames whose
GPU time grew by more than 15% and 1.5 ms, and frames whose flicker score rose. With --video, each differing frame's
pixels are compared through the two frames.mkv (ffmpeg and numpy needed), and --images N writes the N most changed
as A | B | difference PNGs into B's folder.
    scripts/trace_compare.py A_play B_play [--video] [--images N]
Exit code 1 when a frame differs or got slower, else 0."""
import csv, os, subprocess, sys

args = sys.argv[1:]
if len(args) < 2:
    print(__doc__)
    sys.exit(2)
a_dir, b_dir = args[0], args[1]
video = '--video' in args
images = int(args[args.index('--images') + 1]) if '--images' in args else 0
if images:
    video = True


def load(d):
    rows = {}
    with open(os.path.join(d, 'frames.csv'), newline='') as f:
        for r in csv.DictReader(f):
            rows[int(r['frame'])] = r
    return rows


def num(r, k):
    v = r.get(k) or ''
    return float(v) if v else None


A, B = load(a_dir), load(b_dir)
frames = sorted(set(A) & set(B))
if len(A) != len(B):
    print(f'frame counts differ: A {len(A)}, B {len(B)}; comparing the {len(frames)} both have')
differ = [n for n in frames if A[n]['hash'] != B[n]['hash']]
slower, flick = [], []
for n in frames:
    ga, gb = num(A[n], 'gpu_ms'), num(B[n], 'gpu_ms')
    if ga is not None and gb is not None and gb > ga * 1.15 and gb - ga > 1.5:
        slower.append((gb - ga, n, ga, gb))
    fa, fb = num(A[n], 'flicker_spike'), num(B[n], 'flicker_spike')
    if fa is not None and fb is not None and fb - fa > 2.0:
        flick.append((fb - fa, n, fa, fb))


def runs(ns):
    out, start = [], None
    for i, n in enumerate(ns):
        if start is None:
            start = n
        if i + 1 == len(ns) or ns[i + 1] != n + 1:
            out.append(f'{start}' if start == n else f'{start}-{n}')
            start = None
    return ', '.join(out)


print(f'{len(frames)} frames; {len(differ)} differ' + (f': {runs(differ)}' if differ else ''))
if slower:
    slower.sort(reverse=True)
    print(f'{len(slower)} frames slower on the GPU in B, the most:')
    for d, n, ga, gb in slower[:10]:
        print(f'  frame {n}: {ga:.2f} -> {gb:.2f} ms')
gsum = [(num(A[n], 'gpu_ms'), num(B[n], 'gpu_ms')) for n in frames]
gsum = [(x, y) for x, y in gsum if x is not None and y is not None]
if gsum:
    sa, sb = sorted(x for x, _ in gsum), sorted(y for _, y in gsum)
    p = lambda s, q: s[min(len(s) - 1, int(len(s) * q))]
    print(f'GPU ms per frame, A -> B: median {p(sa, .5):.2f} -> {p(sb, .5):.2f}, 99th percentile '
          f'{p(sa, .99):.2f} -> {p(sb, .99):.2f} (playback runs flat out: compare builds on one machine)')
if flick:
    flick.sort(reverse=True)
    print(f'{len(flick)} frames with a larger flicker spike in B, the most:')
    for d, n, fa, fb in flick[:10]:
        print(f'  frame {n}: {fa:.2f} -> {fb:.2f}')

if video and differ:
    import numpy as np

    def size(path):
        o = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                            '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
        w, h = o.split(',')[:2]
        return int(w), int(h)

    def grab(path, ns, w, h):
        # the frames by number, in one pass
        sel = '+'.join(f'eq(n\\,{n})' for n in ns)
        p = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v', '-vf', f'select={sel}', '-vsync', '0',
                            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
        n = len(p.stdout) // (w * h * 3)
        return np.frombuffer(p.stdout[:n * w * h * 3], np.uint8).reshape(n, h, w, 3)

    va, vb = os.path.join(a_dir, 'frames.mkv'), os.path.join(b_dir, 'frames.mkv')
    w, h = size(va)
    pick = differ[:400]
    fa, fb = grab(va, pick, w, h), grab(vb, pick, w, h)
    changed = []
    for i, n in enumerate(pick[:min(len(fa), len(fb))]):
        d = np.abs(fa[i].astype(np.int16) - fb[i].astype(np.int16)).max(2)
        changed.append(((d > 24).mean() * 100, float(d.max()), n, i, d))
    changed.sort(key=lambda c: -c[0])
    print('differing frames, by how much of the picture changed (over 24 of 255):')
    for pct, mx, n, i, d in changed[:20]:
        print(f'  frame {n}: {pct:.2f}% of the picture, at most {mx:.0f}')
    if images:
        from PIL import Image
        for pct, mx, n, i, d in changed[:images]:
            diff = np.repeat(np.minimum(d * 4, 255).astype(np.uint8)[:, :, None], 3, 2)
            out = os.path.join(b_dir, f'compare_frame_{n}.png')
            Image.fromarray(np.hstack([fa[i], fb[i], diff])).save(out)
            print(f'  wrote {out}')

sys.exit(1 if differ or slower else 0)
