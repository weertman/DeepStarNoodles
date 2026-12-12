"""Guardrail demo: re-threshold the cached proposals (no temporal information). Raising tau makes the output look
'stabler' by dropping arms; the accuracy guardrail must catch it. Needs --internals."""
import numpy as np
from api import curves


def process(frames, ctx, tau=0.5):
    out = []
    for f in frames:
        keep = f['keep'] & (f['score'] >= tau)          # built-in NMS result, then the higher threshold
        out.append(list(curves(f, 100)[keep]))
    return out
