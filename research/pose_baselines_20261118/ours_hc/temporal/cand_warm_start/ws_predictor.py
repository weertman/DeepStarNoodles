"""Warm-start temporal H9 (candidate 'warm_start', 2026-11-26). Causal / online, no training.

Previous-frame emitted curves are warped into frame t and injected as extra proposals ("priors") into H9's own
refiner + score head next to the 64 fresh proposals (cross-arm attention sees both); optional score hysteresis delta for
priors; optional temporal seeding ('tseed'): anchor / tip heatmaps fused with the motion-compensated previous maps
(max(h_t, warp(h_{t-1}) - kappa)) for peak extraction only.
Based on RVLD (Jin et al. ICCV 2023), OMR (arXiv:2408.07486), CenterTrack (Zhou et al. ECCV 2020), Seq-NMS-style seeding.

    from ws_predictor import WSPredictor, Cfg
    P = WSPredictor('cuda:0')
    outs = P.run_group(seqs, cfgs)      # seqs: list of sequences, each a list of frame dicts {uid, image, crop, time_s}

Network code is imported read-only (fused/ssl/code/net.py via the harness's frozen DiagPredictor snapshot);
nothing under the model folders or the harness is modified.
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, cv2
from PIL import Image
from scipy.spatial import cKDTree

HARN = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HARN))
from diag_predictor_snapshot import DiagPredictor, H9_DIR   # noqa: E402
from common import icp, resample                             # noqa: E402
sys.path.insert(0, str(H9_DIR.parent / 'code'))
import net as NET                                            # noqa: E402  (read-only import)

QMAX = 24


@dataclass(frozen=True)
class Cfg:
    motion: str = 'icp'        # 'crop' | 'icp' | 'off' (no priors at all: plain H9)
    delta: float = 0.0         # score bonus for prior proposals
    kappa: float = 0.0         # tseed: 0 = off, else logit penalty of the warped previous heatmaps
    reset_side: float = 0.25   # hard reset if the crop side changes by more than this fraction
    reset_icp: float = 6.0     # hard reset if the ICP trimmed residual exceeds this (crop px of frame t)
    nms_pf: str = 'sym'        # NMS distance between prior and fresh proposals: 'sym' (built in) | 'min' (containment)
    fusion: str = 'joint'      # 'joint' (spec: one refiner/score pass over fresh + priors, all outputs from it);
                               # 'fresh_plain' (fresh outputs from a no-prior pass = H9; prior outputs from the joint pass);
                               # 'sep' (fresh = H9; priors refined + scored in their own pass, attention among priors only)
    geom: str = 'prior'        # 'prior': a kept prior emits its own refined curve; 'fresh_twin': if a fresh proposal of frame t
                               # lies within the NMS radius with score >= tau - delta, emit that curve (identity stays the prior's)

    @property
    def name(self):
        s = f"{self.motion}_d{self.delta:g}_k{self.kappa:g}"
        if self.fusion != 'joint':
            s = {'fresh_plain': 'fp', 'sep': 'sep'}[self.fusion] + '_' + s
        if self.nms_pf != 'sym':
            s += f"_pf{self.nms_pf}"
        if self.reset_icp != 6.0:
            s += f"_ri{self.reset_icp:g}"
        if self.geom != 'prior':
            s += '_gft'
        return s


def read_rgb(p):
    if p.endswith('.jpg'):
        return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(p).convert('RGB'))


def crop_affine(c0, c1, R=np.eye(2), t=np.zeros(2)):
    """crop_{t-1} px -> crop_t px through source px and the rigid source-px motion (R, t). Returns A (2,2), b (2,)."""
    s0, s1 = c0['side'] / 512.0, c1['side'] / 512.0
    l0, l1 = np.array([c0['left'], c0['top']]), np.array([c1['left'], c1['top']])
    A = R * (s0 / s1)
    b = (R @ l0 + t - l1) / s1
    return A, b


def to_src(p, c):
    return p * (c['side'] / 512.0) + np.array([c['left'], c['top']])


class WSPredictor:
    def __init__(self, device='cuda:0'):
        self.dev = torch.device(device)
        torch.cuda.set_device(self.dev)
        self.D = DiagPredictor(H9_DIR, device=device)
        self.b = self.D.base; self.net = self.b.net
        self.tau, self.nms = self.b.tau, self.b.nms
        self.B32, self.Bout = self.b.B32, self.b.Bout
        self.Bmid = torch.from_numpy(NET.bspline_basis(3)[1:2]).to(self.dev)     # spline at parameter 0.5
        self.Bout_np = self.Bout.double().cpu().numpy()
        self._grids = {}

    def grid_px(self, G):
        """(G,G,2) x,y crop px of the cell centres of a GxG heatmap (topk_peaks convention: cell = 512/G)."""
        if G not in self._grids:
            cell = 512 / G
            cc = (torch.arange(G, device=self.dev).float() + 0.5) * cell - 0.5
            yy, xx = torch.meshgrid(cc, cc, indexing='ij')
            self._grids[G] = torch.stack([xx, yy], -1)
        return self._grids[G]

    # ------------------------------------------------------------------ network pieces
    @torch.no_grad()
    def dense(self, ims):
        b, net = self.b, self.net
        x = torch.from_numpy(np.stack(ims)).to(self.dev).permute(0, 3, 1, 2).float().div_(255)
        if b.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=b.dtype or torch.float32, enabled=b.dtype is not None):
            p4, p8, raw18, al = net.dense(x)
            maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
            anc, hv, pt = net.proposals(al, raw18)
        return dict(maps=maps, ctx=ctx, raw18=raw18, al=al, anc=anc, hv=hv, pt=pt)

    @torch.no_grad()
    def head(self, d, anc, hv, pt, pr_ctrl=None, pr_anc=None, pr_hv=None, pr_mask=None):
        """ArmHead.forward with a prescribed init for the prior subset. Fresh: (N,64,...). Priors: (N,Q,10,2) ctrl,
        (N,Q,2) anchor, (N,Q) heat logit, (N,Q) valid. Returns final ctrl (N,K',10,2) f32, prob (N,K'), valid (N,K')."""
        b, arm = self.b, self.net.arm
        maps, ctx = d['maps'], d['ctx']
        with torch.autocast('cuda', dtype=b.dtype or torch.float32, enabled=b.dtype is not None):
            N, K, _ = anc.shape
            if pr_ctrl is None or pr_ctrl.shape[1] == 0:
                msk = torch.ones((N, K), dtype=torch.bool, device=self.dev)
                st, sc = arm(maps, ctx, anc, hv, pt, msk)
                ctrl = st[-1]
            else:
                h = hv / 4
                w = NET.sample(ctx, anc[:, :, None] + arm.woff[None, None]).flatten(2)
                dd = arm.init(torch.cat([w, h[..., None], pt[..., None]], -1)).reshape(N, K, NET.NCTRL, 2) * 16
                ctrl = torch.cat([anc[:, :, None] + dd, pr_ctrl.float()], 1)
                anchor = torch.cat([anc, pr_anc], 1)
                hh = torch.cat([h, pr_hv / 4], 1)
                ptt = torch.cat([pt, torch.zeros_like(pr_hv)], 1)
                msk = torch.cat([torch.ones((N, K), dtype=torch.bool, device=self.dev), pr_mask], 1)
                tok = None
                for r in arm.refine:
                    ctrl, tok = r(maps, ctrl, anchor, hh, ptt, msk, arm.Bp, arm.pBp)
                if arm.sref is not None:
                    _, tok = arm.sref([maps[1]] if arm.score_act else maps, ctrl, anchor, hh, ptt, msk, arm.Bp, arm.pBp)
                sin = torch.cat([tok, hh[..., None], ptt[..., None]], -1)
                sc = arm.score_of(sin, maps, ctrl, msk)
                if arm.score2 is not None:
                    arm.s2 = arm.score2(sin)[..., 0]
            p = torch.sigmoid(sc.float())
            if self.net.score_mode != 'o2o' and arm.s2 is not None:
                p2 = torch.sigmoid(arm.s2.float())
                p = p2 if self.net.score_mode == 'o2m' else torch.sqrt(p * p2)
        return ctrl.float(), p, msk

    @torch.no_grad()
    def head_priors(self, d, pr_ctrl, pr_anc, pr_hv, pr_mask):
        """Refiner + score head on the prior set alone (attention among priors only)."""
        b, arm = self.b, self.net.arm
        maps = d['maps']
        with torch.autocast('cuda', dtype=b.dtype or torch.float32, enabled=b.dtype is not None):
            ctrl = pr_ctrl.float(); hh = pr_hv / 4; ptt = torch.zeros_like(pr_hv); msk = pr_mask
            tok = None
            for r in arm.refine:
                ctrl, tok = r(maps, ctrl, pr_anc, hh, ptt, msk, arm.Bp, arm.pBp)
            if arm.sref is not None:
                _, tok = arm.sref([maps[1]] if arm.score_act else maps, ctrl, pr_anc, hh, ptt, msk, arm.Bp, arm.pBp)
            sin = torch.cat([tok, hh[..., None], ptt[..., None]], -1)
            sc = arm.score_of(sin, maps, ctrl, msk)
            p = torch.sigmoid(sc.float())
        return ctrl.float(), p, msk

    @torch.no_grad()
    def nms_gpu(self, ctrl, p, valid, n_fresh=64, pf_mode='sym'):
        """Threshold + greedy symmetric NMS (as the Predictor) over all K' proposals; invalid ones never kept.
        pf_mode 'min': between a prior and a fresh proposal use the containment distance min(m, m^T)."""
        N, K = p.shape
        keep = (p >= self.tau) & valid
        p32 = torch.einsum('pm,nkmc->nkpc', self.B32, ctrl)
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        m = D.min(4).values.mean(2)
        dist = 0.5 * (m + m.transpose(1, 2))
        if pf_mode == 'min' and K > n_fresh:
            isp = torch.arange(K, device=self.dev) >= n_fresh
            cross = isp[:, None] ^ isp[None, :]
            dist = torch.where(cross[None], torch.minimum(m, m.transpose(1, 2)), dist)
        order = torch.argsort(p.masked_fill(~keep, -1), 1, descending=True)
        supp_by = torch.full((N, K), -1, dtype=torch.long, device=self.dev)
        if self.nms > 0:
            close = dist <= self.nms
            close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, K)), 2, order[:, None, :].expand(-1, K, -1))
            ks = torch.gather(keep, 1, order)
            sb = torch.full((N, K), -1, dtype=torch.long, device=self.dev)
            for i in range(K):
                sup = close[:, i] & ks[:, i:i + 1]
                sup[:, :i + 1] = False
                sb = torch.where(sup & (sb < 0), torch.full_like(sb, i), sb)
                ks = ks & ~sup
            keep = torch.zeros_like(keep).scatter(1, order, ks)
            sbk = torch.where(sb >= 0, torch.gather(order, 1, sb.clamp(min=0)), sb)
            supp_by = torch.zeros_like(supp_by).scatter(1, order, sbk)
        return keep, supp_by, m

    # ------------------------------------------------------------------ temporal seeding
    @torch.no_grad()
    def warp_prev(self, prev_map, Ainv, binv):
        """prev_map (N,G,G) logits at t-1; Ainv/binv (N,2,2)/(N,2): crop_t px -> crop_{t-1} px. Outside -> -100."""
        g = torch.einsum('nij,hwj->nhwi', Ainv, self.grid_px(prev_map.shape[-1])) + binv[:, None, None, :]
        g = (2 * g + 1) / 512 - 1
        out = F.grid_sample(prev_map[:, None].float() + 100.0, g.float(), mode='bilinear', padding_mode='zeros', align_corners=False)
        return out[:, 0] - 100.0

    # ------------------------------------------------------------------ one group of sequences, many configs
    @torch.no_grad()
    def run_group(self, seqs, cfgs, dts, log=None, keep_internals=False, pad=0):
        """seqs: list of frame lists (time order). Runs every config in cfgs causally over every sequence, sharing the
        dense forward. Returns {cfg.name: {uid: record}} with record = dict(arms (n,100,2), ids, src (1 prior / 0 fresh),
        age, score, reset, plain_n) and, if keep_internals, per-frame K'-padded internals for the diagnosis classifier."""
        T = max(len(s) for s in seqs)
        out = {c.name: {} for c in cfgs}
        state = {c.name: [None] * len(seqs) for c in cfgs}
        next_id = {c.name: [0] * len(seqs) for c in cfgs}
        prevf = [None] * len(seqs)
        pool = ThreadPoolExecutor(8)
        load = lambda t: [read_rgb(s[t]['image']) if t < len(s) else None for s in seqs]
        fut = pool.submit(load, 0)
        for t in range(T):
            ims_all = fut.result()
            if t + 1 < T:
                fut = pool.submit(load, t + 1)
            act = [n for n in range(len(seqs)) if t < len(seqs[n])]
            ims = [ims_all[n] for n in act]
            fr = [seqs[n][t] for n in act]
            # pad: run the dense + plain pass at a fixed batch size (copies of the last image) so the bf16 kernels match
            # the harness cache (batch 16); outputs are sliced back to the active sequences
            Na = len(ims); ims_p = ims + [ims[-1]] * max(0, pad - Na)
            d = self.dense(ims_p)
            # plain H9 pass (= the cached H9 output): provisional curves for ICP and the no-prior result
            c0, p0, v0 = self.head(d, d['anc'], d['hv'], d['pt'])
            k0, s0, m0 = self.nms_gpu(c0, p0, v0)
            if len(ims_p) > Na:
                sl = lambda x: x[:Na]
                d = {k: ([sl(m) for m in v] if isinstance(v, list) else sl(v)) for k, v in d.items()}
                c0, p0, v0, k0, s0, m0 = map(sl, (c0, p0, v0, k0, s0, m0))
            k0n = k0.cpu().numpy(); c0n = c0.double().cpu().numpy()
            plain_src = []
            for i, n in enumerate(act):
                pts = np.einsum('pm,kmc->kpc', self.Bout_np, c0n[i][k0n[i]])
                plain_src.append([resample(to_src(a, fr[i]['crop']), 2.0) for a in pts])
            # continuity / reset flags shared by all configs (time gap, crop side jump)
            cont = []
            for i, n in enumerate(act):
                pf = prevf[n]; f = fr[i]; ok = pf is not None
                if ok:
                    dtt = f['time_s'] - pf['time_s']; dt = dts[n]
                    ok = abs(dtt - dt) < 1e-6 * max(1, dt) + 1e-6
                cont.append(ok)
            for c in cfgs:
                self._step_cfg(c, d, act, fr, cont, prevf, state[c.name], next_id[c.name], out[c.name],
                               (c0, p0, v0, k0, s0, m0), plain_src, keep_internals)
            for i, n in enumerate(act):
                prevf[n] = fr[i]
            if log and (t % 50 == 0 or t == T - 1):
                log(f'  t {t + 1}/{T} batch {len(act)}')
        pool.shutdown()
        return out

    def _step_cfg(self, c, d, act, fr, cont, prevf, st, nid, out, plain, plain_src, keep_int):
        N = len(act)
        c0, p0, v0, k0, s0, m0 = plain
        # ---- motion + priors per sequence
        pri = [None] * N; affs = [None] * N; reasons = [''] * N
        for i, n in enumerate(act):
            S = st[n]
            if c.motion == 'off' or S is None or not cont[i] or not len(S['ids']):
                reasons[i] = 'start' if S is None else ('gap' if not cont[i] else ('empty' if c.motion != 'off' else 'off'))
                continue
            pc, cc = S['crop'], fr[i]['crop']
            if abs(cc['side'] / pc['side'] - 1) > c.reset_side:
                reasons[i] = 'side'; continue
            R, tt = np.eye(2), np.zeros(2)
            if c.motion == 'icp':
                A = np.concatenate(S['src']); B = plain_src[i]
                if not B:
                    reasons[i] = 'noplain'; continue
                B = np.concatenate(B)
                R, tt = icp(A, B)
                dd = cKDTree(B).query(A @ R.T + tt)[0]
                res = float(dd[dd <= np.quantile(dd, 0.8)].mean()) / (cc['side'] / 512.0)
                if res > c.reset_icp:
                    reasons[i] = 'icp'; continue
            Am, bm = crop_affine(pc, cc, R, tt)
            affs[i] = (Am, bm)
            pri[i] = S['ctrl'] @ Am.T + bm                                     # (q,10,2), exact for B-splines
        # ---- fresh proposals (optionally temporally seeded)
        anc, hv, pt = d['anc'], d['hv'], d['pt']
        if c.kappa > 0 and any(a is not None for a in affs):
            Ainv = np.tile(np.eye(2), (N, 1, 1)); binv = np.zeros((N, 2)); use = np.zeros(N, bool)
            prev_al = torch.full_like(d['al'], -100.0); prev_tip = torch.full_like(d['al'], -100.0)
            for i, n in enumerate(act):
                if affs[i] is None:
                    continue
                Am, bm = affs[i]; Ai = np.linalg.inv(Am)
                Ainv[i] = Ai; binv[i] = -Ai @ bm; use[i] = True
                prev_al[i] = st[n]['al']; prev_tip[i] = st[n]['tip']
            Ai_t = torch.from_numpy(Ainv).float().to(self.dev); bi_t = torch.from_numpy(binv).float().to(self.dev)
            al_t = d['al'].float(); tip_t = d['raw18'][:, 9].float()
            wa = self.warp_prev(prev_al, Ai_t, bi_t); wt = self.warp_prev(prev_tip, Ai_t, bi_t)
            u = torch.from_numpy(use).to(self.dev)[:, None, None]
            fa = torch.where(u, torch.maximum(al_t, wa - c.kappa), al_t)
            ft = torch.where(u, torch.maximum(tip_t, wt - c.kappa), tip_t)
            a1, _ = NET.topk_peaks(fa, self.net.K); a2, _ = NET.topk_peaks(ft, self.net.Ktip)
            # heat value of every seed is read from frame t's own maps (peaks are cell centres -> exact values)
            h1 = NET.sample(al_t[:, None], a1[:, :, None])[..., 0, 0]
            h2 = NET.sample(tip_t[:, None], a2[:, :, None])[..., 0, 0]
            anc = torch.cat([a1, a2], 1); hv = torch.cat([h1, h2], 1)
            pt = torch.cat([torch.zeros_like(h1), torch.ones_like(h2)], 1)
            tseeded = True
        else:
            tseeded = False
        Q = max([len(p) for p in pri if p is not None] + [0])
        pra_n = None
        if Q == 0 and not tseeded:
            ctrl, p, valid, keep, supp, m = c0, p0, v0, k0, s0, m0
        else:
            if Q > 0:
                pr_ctrl = np.zeros((N, Q, 10, 2), np.float32); pr_mask = np.zeros((N, Q), bool)
                pr_ctrl[:] = -1e4
                for i in range(N):
                    if pri[i] is not None:
                        q = len(pri[i]); pr_ctrl[i, :q] = pri[i]; pr_mask[i, :q] = True
                prc = torch.from_numpy(pr_ctrl).to(self.dev); prm = torch.from_numpy(pr_mask).to(self.dev)
                pra = torch.einsum('pm,nkmc->nkpc', self.Bmid, prc)[:, :, 0]
                prh = NET.sample(d['al'].float()[:, None], pra[:, :, None])[..., 0, 0]
                prh = torch.where(prm, prh, torch.full_like(prh, -10.0))
                pra = torch.where(prm[..., None], pra, torch.full_like(pra, 256.0))
                prc = torch.where(prm[..., None, None], prc, pra[:, :, None, :].expand_as(prc))
                pra_n = pra.cpu().numpy()
                if c.fusion == 'joint':
                    ctrl, p, valid = self.head(d, anc, hv, pt, prc, pra, prh, prm)
                else:
                    fc, fpb, fv = (self.head(d, anc, hv, pt) if tseeded else (c0, p0, v0))
                    if c.fusion == 'fresh_plain':
                        jc, jp, jv = self.head(d, anc, hv, pt, prc, pra, prh, prm)
                        qc, qp, qv = jc[:, anc.shape[1]:], jp[:, anc.shape[1]:], jv[:, anc.shape[1]:]
                    else:
                        qc, qp, qv = self.head_priors(d, prc, pra, prh, prm)
                    ctrl = torch.cat([fc, qc], 1); p = torch.cat([fpb, qp], 1); valid = torch.cat([fv, qv], 1)
                isp = torch.zeros_like(valid); isp[:, anc.shape[1]:] = True
                p = torch.where(isp & valid, p + c.delta, p)
            else:
                ctrl, p, valid = self.head(d, anc, hv, pt)
            keep, supp, m = self.nms_gpu(ctrl, p, valid, anc.shape[1], c.nms_pf)
        K0 = anc.shape[1]
        keep_n = keep.cpu().numpy(); ctrl_n = ctrl.double().cpu().numpy(); p_n = p.cpu().numpy(); supp_n = supp.cpu().numpy()
        m_n = m.cpu().numpy()
        if c.geom == 'fresh_twin' and ctrl.shape[1] > K0:
            vn = valid.cpu().numpy()
            for i in range(N):
                for k in np.flatnonzero(keep_n[i][K0:]) + K0:
                    dsym = 0.5 * (m_n[i, k, :K0] + m_n[i, :K0, k])
                    ok = vn[i, :K0] & (p_n[i, :K0] >= self.tau - c.delta) & (dsym <= self.nms)
                    if ok.any():
                        j = int(np.argmax(np.where(ok, p_n[i, :K0], -1)))
                        ctrl_n[i, k] = ctrl_n[i, j]
        for i, n in enumerate(act):
            S = st[n]; f = fr[i]
            kk = np.flatnonzero(keep_n[i])
            ids, src, age = [], [], []
            used = set()
            for k in kk:
                if k >= K0:                                     # a prior survived
                    q = k - K0; ids.append(S['ids'][q]); src.append(1); age.append(S['age'][q] + 1); used.add(q)
                else:
                    ids.append(None); src.append(0); age.append(0)
            # fresh arms that suppressed a prior inherit its id (closest such prior)
            for a, k in enumerate(kk):
                if ids[a] is not None:
                    continue
                if pri[i] is not None:
                    sup = [j - K0 for j in np.flatnonzero(supp_n[i] == k) if j >= K0 and (j - K0) < len(pri[i]) and (j - K0) not in used]
                    if sup:
                        q = min(sup, key=lambda q: 0.5 * (m_n[i, k, K0 + q] + m_n[i, K0 + q, k]))
                        ids[a] = S['ids'][q]; used.add(q); continue
                ids[a] = nid[n]; nid[n] += 1
            cr = ctrl_n[i][kk]
            arms = np.einsum('pm,kmc->kpc', self.Bout_np, cr)
            sc = p_n[i][kk]
            rec = dict(arms=arms, ids=ids, src=src, age=age, score=sc.tolist(), reset=reasons[i], nq=0 if pri[i] is None else len(pri[i]),
                       plain_n=int(k0[i].sum().item()) if c.motion != 'off' else None)
            if keep_int:
                rec['int'] = dict(score=p_n[i], keep=keep_n[i], valid=valid[i].cpu().numpy(), ctrl=ctrl_n[i].astype(np.float32),
                                  anc=np.concatenate([anc[i].cpu().numpy(), pra_n[i] if pra_n is not None else np.zeros((0, 2))]).astype(np.float32),
                                  ptype=np.concatenate([pt[i].cpu().numpy(), np.zeros(ctrl.shape[1] - K0)]).astype(np.int8),
                                  supp_by=supp_n[i].astype(np.int16), nms_m=m_n[i].astype(np.float16),
                                  isprior=(np.arange(ctrl.shape[1]) >= K0))
            out[f['uid']] = rec
            # next state: top-QMAX emitted arms by score
            o = np.argsort(-sc, kind='stable')[:QMAX]
            S2 = dict(ctrl=cr[o], ids=[ids[j] for j in o], age=[age[j] for j in o], crop=f['crop'],
                      src=[resample(to_src(arms[j], f['crop']), 2.0) for j in o])
            if c.kappa > 0:
                S2['al'] = d['al'][i].float().clone(); S2['tip'] = d['raw18'][i, 9].float().clone()
            st[n] = S2
