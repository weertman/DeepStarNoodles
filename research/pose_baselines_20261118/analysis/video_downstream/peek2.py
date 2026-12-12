import json, cv2, numpy as np, sys
c=sys.argv[1]; idx=[int(x) for x in sys.argv[2].split(',')]; ms=sys.argv[3].split(','); out=sys.argv[4]
base=f'viz/clips/{c}'
fr=[json.loads(l) for l in open(f'{base}/frames.jsonl')]; fr=[f for f in fr if f['detected']]
P={m:json.load(open(f'{base}/preds_base/{m}.json')) for m in ms}
rows=[]
for i in idx:
    f=fr[i]; im=cv2.imread(f"{base}/{f['image']}"); tiles=[cv2.resize(im,(448,448))]
    for m in ms:
        t=im.copy()
        for a in P[m][f['uid']]:
            a=np.int32(np.round(np.asarray(a)))
            cv2.polylines(t,[a],False,(0,255,255),1); cv2.circle(t,tuple(a[-1]),3,(0,0,255),-1); cv2.circle(t,tuple(a[0]),2,(255,0,0),-1)
        cv2.putText(t,f"{m} n={len(P[m][f['uid']])} f{i}",(8,24),0,0.7,(255,255,255),2)
        tiles.append(cv2.resize(t,(448,448)))
    rows.append(np.hstack(tiles))
cv2.imwrite(out,np.vstack(rows))
