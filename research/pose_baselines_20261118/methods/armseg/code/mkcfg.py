"""mkcfg.py <members.json> <out cfg.json> [conf] [mconf]: harness config for a vote ensemble (paths made absolute)."""
import json, sys
base = json.load(open('$CAMPAIGN/methods/armseg/code/cfg_ens4x4_tta4.json'))
mem = json.load(open(sys.argv[1]))
for m in mem:
    if not m['weights'].startswith('/'):
        m['weights'] = '/workspace/pb/methods/armseg/' + m['weights']
base['members'] = mem
if len(sys.argv) > 3: base['conf'] = float(sys.argv[3])
if len(sys.argv) > 4: base['mconf'] = float(sys.argv[4])
json.dump(base, open(sys.argv[2], 'w'), indent=1)
