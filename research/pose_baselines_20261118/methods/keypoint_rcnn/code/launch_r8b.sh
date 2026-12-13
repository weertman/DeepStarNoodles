#!/usr/bin/env bash
# Round 8 (replaces the r8 + e14 waiters once e12's training had freed its GPU share): end-to-end checks of e10 with
# fuse 6 + voting and of the e09 + e10 ensemble, then e14 (code/launch_e14.sh body).
cd /workspace/pb/methods/keypoint_rcnn
bash code/e2e_cfg.sh e10_tta4_vote > runs/r8_e10_vote.log 2>&1
bash code/e2e_cfg.sh ens_e09e10_tta4_vote > runs/r8_ens_vote.log 2>&1
bash code/launch_e14.sh
