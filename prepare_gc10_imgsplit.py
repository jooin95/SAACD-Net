#!/usr/bin/env python
# -*- coding: ascii -*-
"""
prepare_gc10_imgsplit.py - GC10-DET split at the source-image level (revision, R1-2). CPU only.

check_splits.py showed that the current GC10-DET split (gc10_cropped/classification) was made per half:
1,091 of the 2,300 source images have halves in more than one split, and 14 byte-identical files sit in
more than one split. This script re-splits the SAME half images (same files, same class labels) so that
every source image, with all its halves, falls into exactly one split:
  - halves are grouped by source image (file name without the _left / _right suffix);
  - byte-identical copies of a half (from the images that GC10-DET places in two class folders) are kept once;
  - whole source images are assigned to train / val / test so that every class gets as close as possible
    to 70 / 15 / 15 of its halves (greedy start in a seeded random order, then single moves and swaps).
Output: OUT/{train,val,test}/<class>/<file> (symlinks to the original files), OUT/manifest.csv, OUT/summary.txt

  python prepare_gc10_imgsplit.py --src /home/cgac/jooin/data/gc10_cropped/classification \
      --out /home/cgac/jooin/data/gc10_cropped/classification_imgsplit --dry_run
  python prepare_gc10_imgsplit.py --src /home/cgac/jooin/data/gc10_cropped/classification \
      --out /home/cgac/jooin/data/gc10_cropped/classification_imgsplit
  python check_splits.py gc10 /home/cgac/jooin/data/gc10_cropped/classification_imgsplit
"""
import argparse
import csv
import hashlib
import os
import random
import re
import sys
from collections import Counter, defaultdict

EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
SPLITS = ['train', 'val', 'test']
SPLIT_NAMES = {'train': 'train', 'training': 'train', 'val': 'val', 'valid': 'val', 'validation': 'val', 'test': 'test'}
HALF_RE = re.compile(r'^(?P<src>.+?)[_.-](?P<side>left|right)$', re.I)


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def collect(src):
    files, bad = [], []
    for d in sorted(os.listdir(src)):
        sp = SPLIT_NAMES.get(d.lower())
        if not sp or not os.path.isdir(os.path.join(src, d)):
            continue
        for cls in sorted(os.listdir(os.path.join(src, d))):
            cdir = os.path.join(src, d, cls)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if not fn.lower().endswith(EXTS):
                    continue
                m = HALF_RE.match(os.path.splitext(fn)[0])
                if not m:
                    bad.append(fn)
                    continue
                files.append({'old_split': sp, 'cls': cls, 'path': os.path.join(cdir, fn), 'name': fn,
                              'src': m.group('src'), 'side': m.group('side').lower()})
    if bad:
        sys.exit('%d file names without a _left/_right suffix, e.g. %s' % (len(bad), bad[:5]))
    if not files:
        sys.exit('no images under %s/{train,val,test}/<class>/' % src)
    return files


def assign(units, classes, ratios, seed):
    """units: source -> Counter(class -> halves). Whole sources go to one split."""
    total = Counter()
    for c in units.values():
        total += c
    tgt = {s: {c: r * total[c] for c in classes} for s, r in zip(SPLITS, ratios)}

    def cost(s, cnt):
        return sum(((cnt[c] - tgt[s][c]) / max(tgt[s][c], 1.0)) ** 2 for c in classes)

    keys = sorted(units)
    cur = {s: Counter() for s in SPLITS}
    where = {}
    for k in random.Random(seed).sample(keys, len(keys)):
        b = min(SPLITS, key=lambda s: (cost(s, cur[s] + units[k]) - cost(s, cur[s]), SPLITS.index(s)))
        where[k] = b
        cur[b] += units[k]
    improved = True
    while improved:
        improved = False
        for k in keys:  # single moves
            a, u = where[k], units[k]
            for b in SPLITS:
                if b != a and cost(a, cur[a] - u) + cost(b, cur[b] + u) < cost(a, cur[a]) + cost(b, cur[b]) - 1e-12:
                    cur[a] -= u
                    cur[b] += u
                    where[k] = a = b
                    improved = True
        rng = random.Random(seed + 1)
        for _ in range(20000):  # random swaps between two splits
            k1, k2 = rng.choice(keys), rng.choice(keys)
            a, b = where[k1], where[k2]
            if a == b:
                continue
            u1, u2 = units[k1], units[k2]
            new = cost(a, cur[a] - u1 + u2) + cost(b, cur[b] - u2 + u1)
            if new < cost(a, cur[a]) + cost(b, cur[b]) - 1e-12:
                cur[a] = cur[a] - u1 + u2
                cur[b] = cur[b] - u2 + u1
                where[k1], where[k2] = b, a
                improved = True
    return where, cur, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='current split: SRC/{train,val,test}/<class>/<half image>')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ratios', type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dry_run', action='store_true', help='print the split without creating files')
    a = ap.parse_args()

    files = collect(a.src)
    print('files: %d in %s' % (len(files), a.src))
    for f in files:
        f['sha1'] = sha1(f['path'])

    # byte-identical copies of the same half: keep one (the first by old split order and path)
    by_hash = defaultdict(list)
    for f in files:
        by_hash[(f['src'], f['sha1'])].append(f)
    keep, dropped, conflict = [], 0, 0
    for k, fs in sorted(by_hash.items()):
        fs.sort(key=lambda f: (SPLITS.index(f['old_split']), f['path']))
        if len({f['cls'] for f in fs}) > 1:
            conflict += 1
            keep.extend(fs)  # same pixels, different labels: kept as they are and reported
            continue
        keep.append(fs[0])
        dropped += len(fs) - 1
    print('byte-identical copies dropped: %d | identical copies with different labels (kept): %d' % (dropped, conflict))

    units = defaultdict(Counter)
    for f in keep:
        units[f['src']][f['cls']] += 1
    classes = sorted({f['cls'] for f in keep})
    old_split_of = defaultdict(set)
    for f in files:
        old_split_of[f['src']].add(f['old_split'])
    n_mixed = sum(1 for s in old_split_of.values() if len(s) > 1)
    print('source images: %d | split across folders in the current split: %d' % (len(units), n_mixed))
    print('halves per source image after removing copies: %s' % dict(sorted(Counter(sum(c.values()) for c in units.values()).items())))

    where, cur, total = assign(units, classes, a.ratios, a.seed)
    n = sum(total.values())
    lines = ['split at the source-image level, seed %d, ratios %s' % (a.seed, '/'.join('%g' % r for r in a.ratios)),
             '%-15s' % 'class' + ''.join('%14s' % s for s in SPLITS) + '%7s' % 'total']
    for c in classes:
        lines.append('%-15s' % c + ''.join('%6d (%4.1f%%)' % (cur[s][c], 100.0 * cur[s][c] / total[c]) for s in SPLITS)
                     + '%7d' % total[c])
    lines.append('%-15s' % 'total' + ''.join('%6d (%4.1f%%)' % (sum(cur[s].values()), 100.0 * sum(cur[s].values()) / n)
                                            for s in SPLITS) + '%7d' % n)
    lines.append('source images per split: %s' % ', '.join('%s %d' % (s, sum(1 for v in where.values() if v == s)) for s in SPLITS))
    print('\n'.join(lines))
    if a.dry_run:
        return

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'class', 'source_image', 'side', 'old_split', 'new_split', 'sha1', 'source_path'])
        for f in sorted(keep, key=lambda f: (where[f['src']], f['cls'], f['name'])):
            s = where[f['src']]
            dst_dir = os.path.join(a.out, s, f['cls'])
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, f['name'])
            if os.path.lexists(dst):
                sys.exit('two files would share %s' % dst)
            os.symlink(os.path.abspath(f['path']), dst)
            w.writerow([f['name'], f['cls'], f['src'], f['side'], f['old_split'], s, f['sha1'], os.path.abspath(f['path'])])
    with open(os.path.join(a.out, 'summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\nfiles linked: %d (byte-identical copies dropped: %d)\n' % (len(keep), dropped))
    print('done: %d files -> %s/{train,val,test}/<class>/' % (len(keep), a.out))


if __name__ == '__main__':
    main()
