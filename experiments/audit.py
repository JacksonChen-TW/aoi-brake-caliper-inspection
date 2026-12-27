"""Offline part-level audit of classify.py infer output (standard library)."""
import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aoi.decision import decide, Decision


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(manifest, predictions, views):
    if not views or len(set(views)) != len(views):
        raise ValueError('Specify unique required views')
    parts, images, hashes = {}, {}, {}
    for row in read(manifest):
        pid, split, view, image, qc, usable = (
            row[k].strip() for k in ('part_id','split','view','image','qc','usable'))
        if (not pid or not image or view not in views or split not in ('train','val','test')
                or qc not in ('OK','NG') or usable not in ('0','1')):
            raise ValueError(f'Invalid entry for {pid} {image}')
        group = parts.setdefault(pid, (split, qc, {}))
        if group[:2] != (split, qc):
            raise ValueError(f'Part crosses splits or has conflicting QC: {pid}')
        if view in group[2] or image in images:
            raise ValueError(f'Duplicate image or part/view: {image}')
        digest = hashlib.sha256((manifest.parent / image).read_bytes()).digest()
        if digest in hashes:
            raise ValueError(f'Identical files: {image} and {hashes[digest]}')
        hashes[digest] = image
        images[image] = split
        group[2][view] = (image, usable)
    scores = defaultdict(dict)
    for row in read(predictions):
        method, image = row['method'].strip(), row['image'].strip()
        if not method or image not in images or image in scores[method]:
            raise ValueError(f'Unknown or duplicate prediction: {method} {image}')
        p = float(row['p_ng'])
        if not 0 <= p <= 1:
            raise ValueError(f'Invalid probability: {image}')
        scores[method][image] = p
    if not scores:
        raise ValueError('No predictions')
    curves, reports, cases = [], [], []
    for method, values in sorted(scores.items()):
        groups = defaultdict(list)
        for pid, (split, qc, obs) in parts.items():
            if split == 'train':
                continue
            gaps = [v for v in views if v not in obs or obs[v][1] != '1'
                    or obs[v][0] not in values]
            available = [(values[i], i) for i, u in obs.values() if u == '1' and i in values]
            p, peak = max(available, default=(None, ''))
            groups[split].append((pid, qc, p, peak, gaps))

        def measure(split, conf, save=False):
            rows = groups[split]
            ok = sum(qc == 'OK' for _, qc, *_ in rows)
            ng = len(rows) - ok
            if not ok or not ng:
                raise ValueError(f'{split} needs OK and NG parts')
            escapes = passed = review = correct = complete = rejects_ok = 0
            for pid, qc, p, peak, gaps in rows:
                decision = decide(p, .5, conf) if p is not None else Decision.REVIEW
                if gaps and decision == Decision.AUTO_PASS:
                    decision = Decision.REVIEW
                if not gaps:
                    complete += 1
                    correct += (p >= .5) == (qc == 'NG')
                escaped = qc == 'NG' and decision == Decision.AUTO_PASS
                escapes += escaped
                passed += qc == 'OK' and decision == Decision.AUTO_PASS
                rejects_ok += qc == 'OK' and decision == Decision.REJECT
                review += decision == Decision.REVIEW
                if save:
                    cases.append(dict(method=method, split=split, part_id=pid, qc=qc,
                                      decision=decision.value, escape=int(escaped), peak_image=peak,
                                      max_p_ng=p, missing_or_invalid='|'.join(gaps)))
            return dict(method=method, split=split, auto_pass_conf=conf, ok=ok, ng=ng,
                        escaped_ng=escapes, passed_ok=passed, ok_pass_rate=passed/ok,
                        rejected_ok=rejects_ok, review=review, complete=complete,
                        binary_accuracy_complete=correct/complete if complete else '')

        grid = [measure('val', i/100) for i in range(51,101)]
        curves.extend(grid)
        valid = [r for r in grid if r['escaped_ng'] == 0]
        if not valid or any(not any(q == label and not gaps for _,q,_,_,gaps in groups['val'])
                            for label in ('OK','NG')):
            raise ValueError(f'{method}: no eligible validation policy or insufficient complete parts')
        best = max(valid, key=lambda r: (r['passed_ok'], r['auto_pass_conf']))
        for split in ('val','test'):
            baseline = measure(split, .9)
            result = measure(split, best['auto_pass_conf'], True)
            for key in ('escaped_ng', 'passed_ok', 'review'):
                result['baseline_' + key] = baseline[key]
            reports.append(result)
    return curves, reports, cases


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest', type=Path)
    ap.add_argument('predictions', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--views', nargs='+', required=True)
    args = ap.parse_args()
    tables = audit(args.manifest, args.predictions, args.views)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(('validation_grid','summary','parts'), tables):
        write(args.output / (name + '.csv'), rows)
