"""Pair V4.7 decisions against unchanged V4.6 learned attention."""
import csv
import sys
from itertools import groupby
from pathlib import Path


def audit(rows, cutoff):
    for (factor, level), group in groupby(rows, key=lambda r:(r['factor'],r['level'])):
        stats = dict(factor=factor, level=level, cutoff=cutoff, ok=0, ng=0,
                     ok_flags_before=0, ok_flags_after=0, ng_missed_before=0,
                     ng_missed_after=0, new_misses=0, retakes=0)
        for row in group:
            if int(row['retake']):
                stats['retakes'] += 1
                continue
            a,b = float(row['learned']),float(row['shadow_bank'])
            if not 0 <= b <= a + 1e-5 or not 0 <= a <= 2:
                raise ValueError('Unexpected nearest-neighbour scores')
            if int(row['ng']):
                stats['ng'] += 1
                stats['ng_missed_before'] += a < cutoff
                stats['ng_missed_after'] += b < cutoff
                stats['new_misses'] += b < cutoff <= a
            else:
                stats['ok'] += 1
                stats['ok_flags_before'] += a >= cutoff
                stats['ok_flags_after'] += b >= cutoff
        yield stats


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with (root/'summary.csv').open() as f:
        threshold, = {float(r['cutoff']) for r in csv.DictReader(f)}
    with (root/'cases.csv').open() as f:
        results = list(audit(csv.DictReader(f), threshold))
    with (root/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
