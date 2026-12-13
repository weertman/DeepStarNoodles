#!/usr/bin/env python3
"""Forward vs time-reversed run of a config on every unit (pseudo + 6 clips). The reversed run rebuilds everything
from the reversed frame list (ICP motions t+1 -> t estimated afresh, Hungarian on reversed pairs).
python reverse_check.py --kw '{...}' --name NAME -> results/NAME/reverse_check.json"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'harness')); sys.path.insert(0, str(HERE))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import api, cand  # noqa: E402

KW = {}


def job(unit):
    name, ctx, fr = unit
    a, _ = cand.run(fr, ctx, **KW)
    b, _ = cand.run(fr[::-1], ctx, **KW)
    b = b[::-1]
    nf = same = arms_a = arms_b = diff_arms = 0
    for ra, rb in zip(a, b):
        nf += 1
        A = sorted(np.round(np.asarray(x), 1).tobytes() for x in ra['arms'])
        B = sorted(np.round(np.asarray(x), 1).tobytes() for x in rb['arms'])
        same += int(A == B)
        arms_a += len(A); arms_b += len(B)
        diff_arms += len(set(A) ^ set(B))
    return name, dict(frames=nf, identical_frames=same, arms_fw=arms_a, arms_bw=arms_b, sym_diff_arms=diff_arms)


def main():
    global KW
    ap = argparse.ArgumentParser(); ap.add_argument('--kw'); ap.add_argument('--name')
    a = ap.parse_args(); KW = json.loads(a.kw)
    units = list(api.iter_units('h9', ('pseudo',), True)) + list(api.iter_units('h9', ('clips',), True))
    for _, _, fr in units:
        for f in fr:
            for k in ('anchor_logit', 'tip_logit', 'support', 'centreline'):
                f.pop(k, None)
    with Pool(int(os.environ.get('NPROC', 16))) as pool:
        res = dict(pool.map(job, sorted(units, key=lambda u: -len(u[2])), chunksize=1))
    ps = [r for n, r in res.items() if n.startswith('s') and not n.startswith('sleepy')]
    out = {'pseudo': {k: sum(r[k] for r in ps) for k in ps[0]}, 'clips': {n: r for n, r in res.items() if n not in
                                                                         {u[0] for u in units if u[1]['kind'] == 'pseudo'}}}
    od = HERE / 'results' / a.name; od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / 'reverse_check.json', 'w'), indent=1)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
