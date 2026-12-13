from emu import *
d = load("val_t02")
t=time.time(); preds, arms, miss = decode(d); print("miss", miss, time.time()-t)
print(hc.score(preds))
