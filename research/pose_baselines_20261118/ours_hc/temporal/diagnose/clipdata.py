"""Load cached internals (cache/<model>_<split>.npz) and turn proposal subsets into linker inputs."""
import json
from pathlib import Path
import numpy as np
from diag_predictor import basis, nms_keep
from link import frames, transitions, resample, to_src

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc/temporal/diagnose'
B100 = basis(100)


class Clip:
    def __init__(self, model, clip, cache=None, frames_file=None):
        """cache / frames_file override the default cache/<model>_<clip>.npz and clip frames (used for the re-crops)."""
        self.model, self.clip = model, clip
        if frames_file:
            self.fr = [f for f in (json.loads(l) for l in open(frames_file)) if f['detected']]
        else:
            self.fr = frames(clip)
        self.trans = transitions(clip, self.fr)
        z = np.load(cache or OUT / 'cache' / f'{model}_{clip}.npz')
        assert list(z['uids']) == [f['uid'] for f in self.fr]
        self.z = {k: z[k] for k in z.files}
        self.tau, self.nms = float(z['tau']), float(z['nms'])
        self.F, self.K = self.z['score'].shape
        self.curves = np.einsum('pm,fkmc->fkpc', B100, self.z['ctrl'].astype(np.float64))   # crop px, 100 pts, base->tip
        self._src = {}

    def side(self, f):
        return self.fr[f]['crop']['side']

    def src(self, f, k):
        """Proposal k of frame f in source px, resampled every 2 px (the linker's input)."""
        key = (f, k)
        if key not in self._src:
            self._src[key] = resample(to_src(self.curves[f, k], self.fr[f]['crop']), 2.0)
        return self._src[key]

    def keep(self, tau=None, radius=None, mode='sym'):
        """(F,K) keep mask for a per-frame post-processing setting (defaults = the model's config)."""
        tau = self.tau if tau is None else tau; radius = self.nms if radius is None else radius
        return np.stack([nms_keep(self.z['score'][f], self.z['nms_m'][f], tau, radius, mode)[0] for f in range(self.F)])

    def arms(self, keep):
        idx = [np.flatnonzero(keep[f]) for f in range(self.F)]
        return idx, [[self.src(f, k) for k in idx[f]] for f in range(self.F)]


def load_val(model):
    z = np.load(OUT / 'cache' / f'{model}_val.npz')
    return {k: z[k] for k in z.files}
