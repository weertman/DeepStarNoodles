#!/usr/bin/env bash
# Round 8: once e12's training + post_eval are done (frees its 5.5 GB), run the end-to-end check of e10 with polyline voting.
cd /workspace/pb/methods/keypoint_rcnn
E=runs/e12_ft_e10_ep16_lr002
until grep -q "post_eval done" $E/post_eval.log 2>/dev/null || ! tmux has-session -t e12 2>/dev/null; do sleep 60; done
bash code/e2e_cfg.sh e10_tta4_vote > runs/r8_e10_vote.log 2>&1
bash code/e2e_cfg.sh ens_e09e10_tta4_vote > runs/r8_ens_vote.log 2>&1
