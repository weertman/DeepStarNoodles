"""uniform weight average (model soup) of tracer checkpoints from the same init: soup.py OUT CKPT..."""
import sys, torch
out, paths = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
tpl = dict(cks[-1]); tpl.pop("training_state", None)
sd = {}
for k, v in tpl["model"].items():
    sd[k] = (sum(c["model"][k].double() for c in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v
tpl["model"] = sd; tpl["metadata"] = dict(tpl["metadata"], soup_of=paths)
torch.save(tpl, out); print("soup of", len(paths), "->", out)
