#!/usr/bin/env python
# -*- coding: ascii -*-
"""
check_splits.py - split checks for the paper (reads files only; no training, writes nothing)

  gc10 ROOT   ROOT holds train/ val/ test/ (each with class folders) of the GC10-DET halves.
              Checks that both halves of every source image are in the same split, as the
              paper states (split made at the original-image level, before bisection).
              Prints counts and a few file names (GC10-DET is public).

  dup ROOT    ROOT holds train/ val/ test/ of the lens images. Counts images that are
              byte-identical or pixel-identical across splits. Prints counts only, no names.

usage:
  python check_splits.py gc10 /path/to/gc10_halves_root
  python check_splits.py dup  /cgac/lens_data/split
"""
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict

EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
SPLIT_NAMES = {'train': 'train', 'training': 'train', 'val': 'val', 'valid': 'val',
               'validation': 'val', 'test': 'test'}
ORDER = ['train', 'val', 'test']


def find_splits(root):
    out = {}
    for d in sorted(os.listdir(root)):
        k = SPLIT_NAMES.get(d.lower())
        if k and os.path.isdir(os.path.join(root, d)):
            out[k] = os.path.join(root, d)
    if not out:
        sys.exit('no train/val/test folders under %s' % root)
    return out


def list_files(split_dir):
    items = []
    for dp, dn, fn in os.walk(split_dir):
        dn.sort()
        for f in sorted(fn):
            if f.lower().endswith(EXTS):
                rel = os.path.relpath(dp, split_dir)
                cls = rel.split(os.sep)[0] if rel != '.' else '.'
                items.append((os.path.join(dp, f), cls))
    return items


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def collect(root):
    splits = find_splits(root)
    rows = []
    for sp in ORDER:
        if sp in splits:
            for path, cls in list_files(splits[sp]):
                rows.append((sp, cls, path))
    return splits, rows


def print_counts(rows):
    per = Counter(sp for sp, _, _ in rows)
    line = ' | '.join('%s %d (%s)' % (sp, per[sp], 'odd' if per[sp] % 2 else 'even') for sp in ORDER if sp in per)
    print('files per split: %s | total %d' % (line, len(rows)))
    classes = sorted(set(c for _, c, _ in rows))
    print('per class (train/val/test):')
    for c in classes:
        cnt = Counter(sp for sp, cc, _ in rows if cc == c)
        print('  %-16s %s' % (c, ' / '.join(str(cnt.get(sp, 0)) for sp in ORDER)))


# ---------------------------------------------------------------- gc10: halves of one source image
def _suffix(rx):
    return lambda stem: (lambda m: m.group(1) if m else None)(rx.match(stem))


def _prefix(rx):
    return lambda stem: (lambda m: m.group(2) if m else None)(rx.match(stem))


PATTERNS = [
    ('suffix _left/_right', _suffix(re.compile(r'^(.+?)[_.-](left|right)$', re.I))),
    ('suffix _l/_r', _suffix(re.compile(r'^(.+?)[_.-](l|r)$', re.I))),
    ('suffix _h0/_half0/_part0/_p0 (0-2)', _suffix(re.compile(r'^(.+?)[_.-](?:h|half|part|p|crop|c)[_-]?([0-2])$', re.I))),
    ('suffix _0/_1/_2', _suffix(re.compile(r'^(.+?)[_.-]([0-2])$'))),
    ('suffix _a/_b', _suffix(re.compile(r'^(.+?)[_.-](a|b)$', re.I))),
    ('prefix left_/right_', _prefix(re.compile(r'^(left|right|l|r)[_.-](.+)$', re.I))),
    ('prefix 0_/1_', _prefix(re.compile(r'^([0-2])[_.-](.+)$'))),
]


def gc10(root):
    splits, rows = collect(root)
    print('root: %s | split folders: %s' % (root, ', '.join('%s=%s' % (k, os.path.basename(v)) for k, v in sorted(splits.items()))))
    print_counts(rows)
    stems = [os.path.splitext(os.path.basename(p))[0] for _, _, p in rows]
    best = None
    for name, fn in PATTERNS:
        keys = [fn(s) for s in stems]
        hit = sum(k is not None for k in keys)
        if best is None or hit > best[1]:
            best = (name, hit, keys)
    name, hit, keys = best
    print('half naming: %s matched %d of %d files' % (name, hit, len(rows)))
    if hit < 0.9 * len(rows):
        print('could not recognize the half naming; sample file names (please paste these):')
        for s in stems[:5] + stems[len(stems) // 2:len(stems) // 2 + 5]:
            print('  ' + s)
        return
    groups = defaultdict(list)
    for (sp, cls, path), k in zip(rows, keys):
        groups[k if k is not None else '?' + path].append((sp, cls))
    size = Counter(len(v) for v in groups.values())
    print('source images: %d | halves per source image: %s' % (len(groups), dict(sorted(size.items()))))
    cross = {k: v for k, v in groups.items() if len(set(sp for sp, _ in v)) > 1}
    combo = Counter('+'.join(sorted(set(sp for sp, _ in v), key=ORDER.index)) for v in cross.values())
    print('source images with halves in more than one split: %d %s' % (len(cross), dict(combo)))
    for k in sorted(cross)[:8]:
        print('  %s -> %s' % (k, ', '.join('%s/%s' % (sp, c) for sp, c in sorted(cross[k], key=lambda t: ORDER.index(t[0])))))
    # identical files in more than one split (e.g. an image released in two class folders)
    byhash = defaultdict(set)
    for sp, cls, path in rows:
        byhash[md5_file(path)].add(sp)
    dup_cross = sum(1 for v in byhash.values() if len(v) > 1)
    print('byte-identical files found in more than one split: %d' % dup_cross)
    if cross or dup_cross:
        print('RESULT: PROBLEM - some source images are not kept within one split')
    else:
        print('RESULT: OK - every source image has all its halves in one split')


# ---------------------------------------------------------------- dup: identical images across splits
def dup(root):
    splits, rows = collect(root)
    print('root: %s | split folders: %s' % (root, ', '.join(sorted(splits))))
    print_counts(rows)
    try:
        from PIL import Image
    except ImportError:
        Image = None
        print('PIL not available: pixel check skipped (byte check only)')
    by_bytes, by_pix = defaultdict(list), defaultdict(list)
    for i, (sp, cls, path) in enumerate(rows, 1):
        by_bytes[md5_file(path)].append(sp)
        if Image is not None:
            try:
                im = Image.open(path)
                im = im.convert('RGB')
                by_pix[hashlib.md5(im.tobytes()).hexdigest() + str(im.size)].append(sp)
            except Exception:
                by_pix['unreadable:' + path].append(sp)
        if i % 2000 == 0:
            sys.stderr.write('  %d / %d\n' % (i, len(rows)))
    for label, d in (('byte-identical', by_bytes), ('pixel-identical', by_pix)):
        if not d:
            continue
        groups = [v for v in d.values() if len(v) > 1]
        cross = [v for v in groups if len(set(v)) > 1]
        combo = Counter('+'.join(sorted(set(v), key=ORDER.index)) for v in cross)
        print('%s: %d groups of 2+ files; %d of them span more than one split %s; files involved %d'
              % (label, len(groups), len(cross), dict(combo), sum(len(v) for v in groups)))
    bad = sum(1 for k in by_pix if k.startswith('unreadable:'))
    if bad:
        print('unreadable images: %d' % bad)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('gc10', 'dup'):
        sys.exit(__doc__)
    {'gc10': gc10, 'dup': dup}[sys.argv[1]](sys.argv[2])
