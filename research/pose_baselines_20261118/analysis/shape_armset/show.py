import json, sys
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results.json')); M = ['keypoint_rcnn', 'yolo_pose', 'dlc', 'sleap', 'armseg', 'classical']
ab = {'keypoint_rcnn': 'krcnn', 'yolo_pose': 'yolo', 'dlc': 'dlc', 'sleap': 'sleap', 'armseg': 'aseg', 'classical': 'clas'}
pat = sys.argv[2:] if len(sys.argv) > 2 else None
for k, e in R.items():
    if pat and not any(p in k for p in pat):
        continue
    t = e['test']
    if k.startswith('c_'):
        s = ' '.join(f"{ab[m]}:{t[m]:.3g}/ours{t['ours_vs_'+m]:.3g}" + (f"(GT{t['GT_common_'+m]:.3g})" if 'GT_common_'+m in t else '') for m in M)
    else:
        s = ('GT=%.3g ' % t['GT'] if 'GT' in t else '') + ' '.join(f"{ab.get(m, m)}:{t[m]:.3g}" for m in ['ours'] + M)
    print(f'## {k} [{e["better"]}] {s}')
    print('   ' + ' | '.join(f"{ab[m]} {o['test']['diff']:+.3g}[{o['test']['ci95'][0]:+.2g},{o['test']['ci95'][1]:+.2g}]v{o['val']['diff']:+.2g}{'' if o['direction_holds_on_val'] else '!'} {o['ours_is']}" for m, o in e['vs_ours'].items()))
