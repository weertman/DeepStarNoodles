# tube_hmm: offline tube linking + per-tube 2-state Viterbi existence decision (H9)

**Verdict: helps, but only with one change to the spec.** The spec version (decision threshold tau = 0.31) is very stable, but it loses recall. The guardrail rejected it. With the decision threshold set to 0.29, both accuracy and stability improve:
- Pseudo-video F1@8 rises from 0.8210 to 0.8242 (+0.0032, CI excludes 0). F1@4 rises from 0.6359 to 0.6375 (CI covers 0). Recall does not drop: R@8 +0.0021.
- Pseudo |dn| falls from 0.530 to 0.060. Link events fall from 9.0 to 2.2 per 100 arm-frames.
- sleepy_t04A |dn| falls from 0.553 to 0.092, and events from 6.5 to 1.2.
- Harness verdict: `ACCURACY ok STABILITY better (12 sig better / 0 sig worse of 14 vs h9)`.

The method is **offline** (non-causal): it suits the backcast, not live use.

## What was implemented (`cand.py`, `--base h9 --internals`)
- **Candidates.** Proposals with score ≥ 0.10 that survive H9's symmetric NMS at 5 px, computed with a CPU copy of the built-in NMS on the cached `nms_m`. At tau 0.31 it matches H9's keep on all 7398 frames.
- **LINK.** Copied from `cand_byte_hyst`:
  - Rigid ICP in source px on H9's kept curves (4-px resample, trim 0.8), with identity motion when either frame has fewer than 3 kept arms.
  - The curve at t is warped into crop px of t+1, then matched by symmetric Chamfer on 100-pt curves, gated Hungarian, g = 16.
  - Clip detection gaps break tubes.
- **Gap bridging.** For gaps k = 1..G: tube ends at t are matched to tube starts at t+k+1, using the motion composed over the steps, with gate 1.5 g.
- **HMM.**
  - Viterbi over the span [t0-1, t1+1]. The padding frames are used only where that frame exists and is contiguous; a padding frame decoded "on" emits nothing.
  - Cost of "on" at an observed frame: −β(logit s − logit τ). Cost of "on" at a gap or padding frame: +β_gap. "Off" costs 0, and switching costs c_sw. Initial and final states are free.
  - In effect, the padding frames put a birth/death cost of min(c_sw, β_gap) on tubes that start or end inside the unit.
- **Seq-NMS variant.** Tube score = λ·mean + (1−λ)·max. Each tube is either all on or all off.
- **Twin rule.** As specified: a containment test (median d_cont ≤ c_cont AND median cover ≥ 0.8, with both tubes on in ≥ 50% of the frames they share), never d_sym alone. Every suppression is logged.
- **Output.**
  - Symmetric NMS at 5 px per frame.
  - Gap frames decoded "on" get control points interpolated in frame t's coordinates: both bracketing observations are warped into frame t with the composed ICP motion and averaged with time weights.
  - Arms come with tube ids.
- **Identity check.** With c_sw 0, G 0 and tau_floor 0.31 the output is bit-identical to H9:
  - Direct check: all 600 sleepy frames are identical.
  - Harness check (`results/tube_hmm_identity`): every difference is exactly +0.000, and the verdict is "STABILITY same (0/0 of 14)".

## Deviations from the spec (both are logged)
1. **Decision threshold τ = 0.29 instead of 0.31.**
   - Added as stage `ext`, after the whole spec grid failed my recall guard (dR@8 ≥ −0.005).
   - Every spec HMM config with |dn| < 0.12 lost 0.7–3.6 recall points. It removed more H9-kept arms (850–2100 on fold A, 52–60% of them true positives) than it rescued sub-threshold ones (420–700, 55–65% TPs).
   - τ only sets where the emission cost is zero. The candidate floor stays at 0.10.
   - **Control:** per-frame thresholding at 0.29 alone (c_sw = 0) gets dF8 +0.0047 but dF4 −0.0031, and keeps |dn| 0.486 (sleepy 0.516). So the stability gain comes from the HMM, not from the lower threshold.
2. **`pad` option.** pad=False removes the birth/death cost. It was tested and is worse on sleepy, better on flip |dn|, and was not chosen.

Other notes:
- **Fold A/B and the selection rule** are copied from `cand_byte_hyst/sweep.py`. Fold A is the sequences whose sha1('foldA'+split_group_id) is even: 83 sequences; fold B is the other 77.
  - The rule accepts a config if fold-A ACCURACY is ok and dF1@4 ≥ −0.003. Among those, it minimises fold-A |dn| + sleepy_t04A |dn|.
  - I added dR@8 ≥ −0.005. Both verdicts are logged for every config.
- **Twin rule.** It never fired on any unit or configuration; all suppression logs are empty.
  - After decoding, on-pairs with d_cont ≤ 4 px AND cover ≥ 0.8 occur in 9 pair-frames in a quarter of the pseudo set, and in 0 on sleepy_t04A. That is never enough to pass the median test.
  - The pseudo "dup" arms lie 4–8 px along arms, not contained within 3 px.
  - It is therefore off in the chosen config, and there is no twin-suppression precision to report: n = 0.
- **β, c_sw and β_gap only matter as ratios.** For example, β 0.5 / c 1 / bg 0.5 is identical to β 1 / c 2 / bg 1, so the grid holds exact duplicates; they are logged as separate rows.

## Tuning log (every configuration: `logs/{identity,grid,ext,twin}.{txt,jsonl}`; `python table.py grid ext twin`)
The sweep covered 117 configurations, all on fold-A pseudo plus flip_i2 and sleepy_t04A:
- identity: 1 configuration.
- grid: 78 configurations, which is β{0.5,1,2} × c_sw{0.5,1,2,4} × G{0,1,2} × β_gap{0.5,1} = 72, plus Seq-NMS λ{0.5,1} × G = 6.
- ext: 27 configurations (τ{0.29,0.27} × pad).
- twin: 11 configurations (c_cont{2,3,4} on the best 2 HMM configs and the best Seq-NMS config, plus 2 per-frame controls).

Selected rows:

| config | dF1@8 | dF1@4 | dR@8 | fold A \|dn\| | ev/100 | flip_i2 \|dn\| | sleepy \|dn\| / ev |
|---|---|---|---|---|---|---|---|
| H9 (identity) | 0 | 0 | 0 | 0.487 | 7.86 | 0.223 | 0.553 / 6.47 |
| spec pick by byte_hyst rule: hmm β0.5 c1 G2 bg0.5 | −0.0013 | +0.0028 | **−0.0110** | 0.045 | 1.66 | 0.261 | 0.082 / 1.08 |
| spec pick under recall guard: hmm β2 c0.5 G2 bg0.5 | −0.0001 | +0.0020 | −0.0042 | 0.120 | 2.38 | 0.210 | 0.179 / 2.02 |
| Seq-NMS λ0.5 G0 (BAD) | −0.0017 | −0.0110 | +0.0328 | 0.161 | 4.51 | 0.197 | 0.194 / 2.17 |
| Seq-NMS λ1 G0 | −0.0041 | −0.0009 | −0.0065 | 0.120 | 3.17 | 0.197 | 0.159 / 2.01 |
| **chosen: hmm β0.5 c1 G1 bg0.5 τ0.29** | **+0.0033** | **+0.0024** | **+0.0024** | **0.058** | **2.07** | **0.210** | **0.092 / 1.21** |
| same with τ0.27 (BAD, F1@4) | +0.0044 | −0.0033 | +0.0177 | 0.076 | 2.44 | 0.197 | 0.092 / 1.21 |
| control: per-frame τ0.29 (c_sw 0) | +0.0047 | −0.0031 | +0.0181 | 0.486 | 8.17 | 0.197 | 0.516 / 6.05 |

- With G = 0, flip_i2 |dn| gets worse (0.27–0.30 against 0.223), because tubes fragment on fast motion and pay the birth cost. G ≥ 1 restores it.
- Higher c_sw/β is more stable but loses more recall.

## Chosen configuration: final evaluation (`results/tube_hmm/metrics.json`, harness `evaluate.py`)
Held-out fold B also holds up: dF1@8 +0.0031, dF1@4 +0.0008, dR@8 +0.0018, and |dn| falls from 0.577 to 0.063.

Pseudo-video, all 160 sequences. Differences are against H9 with 95% CIs from a group bootstrap; * marks a CI that excludes 0.
- **Accuracy**
  - F1@8 0.8242 (+0.0032 [+0.0002, +0.0063]*).
  - F1@4 0.6375 (+0.0016 [−0.0010, +0.0044]).
  - R@8 +0.0021 [−0.0026, +0.0069] and P@8 +0.0047 [−0.0001, +0.0106].
  - Rest regime: R@8 +0.0087*. Move regime: R@8 −0.0048 (CI covers 0) and P@8 +0.0082*.
- **Stability**
  - |dn| 0.060 vs 0.530 (−0.470*).
  - Events per 100: 2.20 vs 9.01 (−6.80*). Split, merge, appear and vanish each fall by about 1.5–1.9* per 100. Jumps fall by 0.17 (CI covers 0).
  - det_flicker 2.54 vs 5.84*. dup_blink 0.74 vs 0.94*. Linker id switches 0.50 vs 0.77*.
- **Costs**
  - Tip-error jitter rises to 1.74 vs 1.67 px (+0.066*). Near-threshold arms that are now kept continuously are less precise.
  - dup per 100 rises in the rest regime: +0.33*. Duplicates are held steady rather than blinking.
  - Frame-0 F1@8 is 0.8149 vs 0.8193 (point estimate only), a sequence-edge effect.

Real clips. Differences are against H9 with 95% CIs from a block bootstrap; * marks a CI that excludes 0.

| clip | \|dn\| | events/100 | split+merge | notes |
|---|---|---|---|---|
| flip_i2 | 0.210 vs 0.223 (−0.013 [−0.104, +0.103]) | 14.09 vs 15.88* | 0.29 vs 0.10 (merge +0.096, CI lower bound 0.000) | vanish −0.75* |
| sleepy_t04A | **0.092 vs 0.553*** | **1.21 vs 6.47*** | 0.75 vs 3.77* | appear/vanish 0.11 vs 2.23* |
| flip_i3 (internal) | 0.245 vs 0.270 (ns) | 15.26 vs 18.53* | ns | jump −1.83* |
| flip_i9 (internal) | 0.138 vs 0.327* | 9.54 vs 11.34* | split −0.50* | |
| sleepy_t04B (internal) | 0.309 vs 0.720* | 8.90 vs 14.19* | 3.94 vs 9.84* | tip jitter +0.45 src px* |
| sleepy_t06C (internal) | 0.240 vs 0.653* | 7.92 vs 13.67* | 3.23 vs 9.40* | jump +0.65*, tip jitter +0.28 src px* |

- Mean arms per frame are about the same as H9's, so nothing is gained by dropping arms: sleepy_t04A 10.63 vs 10.54.
- Mean track length on sleepy_t04A is 164 frames (39 tracks).

**Provenance on pseudo, fold A / fold B (TP rate at 8 px)**
- Sub-threshold arms kept by the HMM: 882 / 927, with TP rates 0.63 / 0.58.
- H9-kept arms removed: 948 / 1006, of which 0.54 / 0.52 were TPs. That is about as precise as the arms kept below threshold, so the net effect on F1 is small and the gain is in stability.
- Interpolated gap arms: 26 / 18, TP rates 0.58 / 0.56. They are rare (G = 1).
- Twin-suppressed tubes: 0.

On clips, the counts kept / removed / interpolated are: flip_i2 15 / 36 / 10 and sleepy_t04A 226 / 176 / 8.

**Forward vs time-reversed runs are NOT identical** (`results/tube_hmm/reverse_check.json`).
- Identical frames: pseudo 4396/5120 (86%), sleepy_t04A 592/600, flip_i2 141/159.
- Arm symmetric difference: pseudo 1068 of about 42.9k.
- Viterbi itself is symmetric. Tube building is not: ICP is re-estimated in the reverse direction, and gap bridging runs in ascending t.

## Cost
- CPU only, no GPU and no training.
- Tube building (ICP plus 100-pt Chamfer Hungarian, G = 2) took about 0.14 s per frame on one core, measured on a heavily loaded machine (load 50–300). Decoding takes about 0.5 ms per frame.
- Memory is negligible.
- The sweep took about 4 h wall-clock on 16 processes, due to load from other jobs.

## Files
- `cand.py` is the post-processor: `process()` for `harness/run_postproc.py`.
- `sweep.py` is the local runner, sweep and final evaluation.
- `table.py` prints the tuning log.
- `reverse_check.py`, `viz.py`, `run_finals.sh`.
- `results/{tube_hmm, tube_hmm_spec_bh, tube_hmm_spec_recall, tube_hmm_identity}/`: harness-format predictions, `metrics.json` (official harness output) and `sweep_metrics.json` (fold A/B plus provenance).
- `logs/`: sweep logs and the twin-suppression logs (empty).
- `viz/{flip_i2, sleepy_t04A}_worst30s.mp4` and `_contact.jpg` (internal use; the approved clips only).
  - Left panel is raw H9; right panel is tube_hmm, coloured by tube id. Interpolated arms are dashed, and kept sub-threshold arms are drawn thin.
  - A red border marks a count change.
  - The windows are H9's worst 30 s by events: flip_i2 388.5–418.5 s and sleepy_t04A 109–139 s.

No harness bug was found. The harness was used unchanged. Its own evaluate.py caches (`_unitcache`, `cache/activity`) were already populated.
