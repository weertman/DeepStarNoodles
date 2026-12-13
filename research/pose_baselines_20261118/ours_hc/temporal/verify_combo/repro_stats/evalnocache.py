#!/usr/bin/env python3
"""harness/evaluate.py main(), unchanged, but with the reference-unit memo disabled (reference recomputed from cache/h9 preds)."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, '$CAMPAIGN/ours_hc/temporal/harness')
import evaluate as EV
EV.cached = lambda key, src, fn: fn()
EV.main()
