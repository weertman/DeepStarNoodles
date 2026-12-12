# Independent checker ledger (2026-11-26, GPU1, CPUs 12-23)

Scope: the DISTILL (`fused/distill`), TIP (`tiphead`) and BASE (`basepilot`) tracks' claims. Nothing outside `checker/` edited;
no test file opened (test_locked file atimes: images 2026-11-19, test.jsonl 2026-11-22, i.e. nothing read during these tracks;
only the directory entries were listed on 2026-11-25 14:00). Prediction files: `reruns/`; bootstraps: `boot_*.json`.

## Code
- `code/reruns.sh`: harness reruns (`predictor.py` + config -> `run_predictor.py` -> `score.py`) on GPU1.
- `code/pboot.py`: independent paired group bootstrap (CORE chamfer + 2-px resample, greedy one-to-one at 4 and 8 px,
  180 split_group_id groups, 2,000 draws, seed 20261126). `code/pooled.py`: same with the two seeds' counts pooled.
- `code/tipchain.sh` + `tipchain/code/` (copy of tiphead/code): rerun of the tip best chain (outputs `tipchain/runs_arm/`;
  its 29 GB Hydra cache deleted after the run).

## E1. Harness reruns (val F1@8, all identical to the tracks' files: same TP and prediction count)
| run | F1@8 (P / R) | reported |
|---|---|---|
| D4 best/config.json | 0.8121 (0.8644 / 0.7659) | 0.8121 |
| D4 best/config_sum.json | 0.8091 | 0.8091 |
| C0 ep80 @8 / sum | 0.8043 / 0.8032 | same |
| D1 / D2 / D3 ep80 @8 | 0.8038 / 0.8031 / 0.8076 | same |
| A (stage2 best) | 0.8064 | same |
| bp_ctrl_e20 / bp_ring2_e20 / bp_ctrl_e20_s2 / bp_ring2_e20_s2 | 0.7912 / 0.7921 / 0.7936 / 0.7899 | same |
| tip ftF_focal_e3 chain (full rerun: Hydra cache, trace, chain refit on train1000) | 0.8200 (0.8763 / 0.7705), F1@4 0.6087 | same; val_preds identical |

## E2. Paired group bootstraps (delta = candidate - control, 95% CI, P(delta<=0)); 4 px | 8 px
| pair | 4 px | 8 px |
|---|---|---|
| D4 vs C0 (@8 points) | +0.0096 [+0.0009, +0.0185] p 0.016 | +0.0078 [+0.0026, +0.0137] p 0.0025 |
| D4 vs C0 (sum points) | +0.0088 [+0.0000, +0.0180] p 0.024 | +0.0059 [+0.0001, +0.0123] p 0.021 |
| D1 vs C0 | +0.0003 [-0.0076, +0.0090] | -0.0006 [-0.0066, +0.0058] |
| D2 vs C0 | +0.0058 [-0.0019, +0.0137] p 0.078 | -0.0012 [-0.0072, +0.0050] |
| D3 vs C0 | +0.0017 [-0.0062, +0.0096] | +0.0032 [-0.0028, +0.0093] p 0.14 |
| D4 vs A | +0.0067 [-0.0006, +0.0142] p 0.034 | +0.0057 [+0.0003, +0.0114] p 0.018 |
| D4 vs F | -0.0002 [-0.0084, +0.0079] | +0.0088 [+0.0030, +0.0153] p 0.002 |
| D4 vs E22 | +0.0125 [+0.0021, +0.0229] p 0.011 | +0.0097 [+0.0034, +0.0163] p 0.004 |
| C0 vs A (run-to-run noise) | -0.0029 [-0.0119, +0.0053] | -0.0021 [-0.0075, +0.0032] |
| tip ftF_focal_e3 vs ftC_ctrl_e3 (chain) | +0.0028 [-0.0017, +0.0078] p 0.11 | +0.0022 [-0.0012, +0.0061] p 0.10 |
| tip ftF_focal_e3 vs published chain | -0.0004 [-0.0053, +0.0045] | -0.0003 [-0.0041, +0.0036] |
| tip ftF_focal_e3_eq vs ctrl | +0.0024 [-0.0022, +0.0071] | -0.0007 [-0.0042, +0.0026] |
| tip plain focal vs ctrl (T2) | +0.0110 [+0.0061, +0.0151] | -0.0016 [-0.0073, +0.0034] |
| tip plain focal_eq vs ctrl (T2) | -0.0015 [-0.0047, +0.0019] | +0.0014 [-0.0014, +0.0045] |
| tip T1 focal vs ctrl (chain) | -0.0041 [-0.0086, +0.0004] | -0.0005 [-0.0043, +0.0030] |
| tip T1 union vs published | -0.0026 [-0.0061, +0.0009] | -0.0010 [-0.0035, +0.0014] |
| tip ftC_ctrl vs published chain | -0.0032 [-0.0076, +0.0010] | -0.0025 [-0.0055, +0.0002] |
| base ring2 vs ctrl, seed 1 | -0.0025 [-0.0111, +0.0065] | +0.0009 [-0.0056, +0.0074] |
| base ring2 vs ctrl, seed 2 | -0.0070 [-0.0174, +0.0025] p_le0 0.93 | -0.0036 [-0.0088, +0.0027] |
| base ring2 vs ctrl, two seeds pooled | -0.0048 [-0.0104, +0.0009] p_le0 0.95 | -0.0014 [-0.0059, +0.0032] |
| base ctrl seed 2 vs seed 1 (seed noise) | +0.0003 [-0.0096, +0.0113] | +0.0024 [-0.0042, +0.0086] |

## E3. D4 vs C0 over the 24-point NMS x tau evalvar grid (track's own evalvar files)
ep80: 8 px mean +0.0062 (min +0.0020, all 24 positive), 4 px mean +0.0131 (min +0.0105). ep70: +0.0069 / +0.0087 (all positive).
ep60: 8 px mean only +0.0011 (min -0.0030), 4 px +0.0115. The 8-px gain is therefore not present at ep60 across operating
points (the ledger's "ahead at every snapshot" holds at the chosen points only). D1-D3 each give +0.005-0.006 at 4 px on the
ep80 grid (all positive), so a small 4-px gain from any distillation term is plausible; their 8-px grid means are -0.000 ... +0.003.

## E4. Rule checks
- Single checkpoints: D4 `best/d4_all_ep080.pt` is byte-identical to `runs/d4_all/ep080.pt` (keys args/epoch/model; EMA of one
  run, as every recipe); fixed final epoch 80, no snapshot selection. Tip: Hydra `epoch_003.pt` (final epoch, not `best.pt`).
  Base: `ep020.pt` (final). No soup / averaging / TTA in any reported best.
- Train only: distill `train_multi.py` trains on `load_split("train")`, val only for the monitor; teacher H9 trained on train
  (ssl ledger). Tip: Hydra fine-tune train_index sha cd8c6f9e... = the frozen train split (4,062 uids = data/train.jsonl, 0 val
  uids), passes eval_seeds' split check; the chain is refit on train_sub1000 (all in train). Base: `labels/train_ring2.jsonl`
  has exactly the 4,062 train uids; val read from data/val.jsonl. Train and val share 0 split groups.
- Not verifiable from logs: the BP_LABELS env of the ring2 launches is not recorded in the run args (only the launch scripts
  show it); irrelevant to the verdict since no gain is claimed.
- Minor: tiphead/code/kp.py (copied from the keypoints track) references `anchor/ours_val.json` (val, not test).
- Operating points (tau, NMS) are chosen on val for both members of every pair (symmetric optimism).
