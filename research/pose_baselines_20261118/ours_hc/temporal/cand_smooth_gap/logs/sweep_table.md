| # | stage | config | A dF1@8 | A dF1@4 | A R@8 | A tip-err jitter | B dF1@4 | B tip jitter | all \|dn\| | all ev/100 | clip res tip flip_i2 / sleepy_t04A | clip \|dn\| flip_i2 / sleepy_t04A | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | repr | mode=none recon=delta | -0.0001 | -0.0001 | 0.7549 | 1.724 | +0.0000 | 1.624 | 0.530 | 9.02 | 5.83 / 2.12 | 0.223 / 0.553 |
| 2 | repr | mode=none recon=direct | -0.0063 | -0.0105 | 0.7492 | 1.866 | -0.0078 | 1.741 | 0.530 | 9.25 | 5.95 / 2.24 | 0.223 / 0.553 |
| 3 | repr | mode=none recon=direct K=16 | -0.0063 | -0.0105 | 0.7492 | 1.866 | -0.0078 | 1.741 | 0.530 | 9.25 | 5.95 / 2.24 | 0.223 / 0.553 | INVALID (K ignored, rerun as #next)
| 4 | repr | mode=none recon=direct K=16 | -0.0019 | -0.0029 | 0.7532 | 1.807 | -0.0003 | 1.677 | 0.530 | 9.09 | 5.88 / 2.24 | 0.223 / 0.553 |
| 5 | repr | mode=none recon=direct K=32 | -0.0003 | -0.0011 | 0.7547 | 1.756 | -0.0000 | 1.649 | 0.530 | 9.04 | 5.87 / 2.19 | 0.223 / 0.553 |
| 6 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0017 | -0.0034 | 0.7534 | 1.462 | -0.0052 | 1.388 | 0.530 | 8.83 | 3.48 / 0.77 | 0.223 / 0.553 |
| 7 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0014 | -0.0016 | 0.7537 | 1.425 | -0.0028 | 1.337 | 0.530 | 8.84 | 3.97 / 0.99 | 0.223 / 0.553 |
| 8 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0014 | -0.0033 | 0.7537 | 1.652 | -0.0052 | 1.602 | 0.530 | 8.94 | 4.98 / 1.51 | 0.223 / 0.553 |
| 9 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0020 | -0.0039 | 0.7532 | 1.436 | -0.0050 | 1.362 | 0.530 | 8.84 | 3.70 / 0.94 | 0.223 / 0.553 |
| 10 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0015 | -0.0015 | 0.7536 | 1.358 | -0.0027 | 1.272 | 0.530 | 8.83 | 4.07 / 1.10 | 0.223 / 0.553 |
| 11 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | -0.0011 | -0.0015 | 0.7539 | 1.560 | -0.0046 | 1.510 | 0.530 | 8.94 | 5.03 / 1.56 | 0.223 / 0.553 |
| 12 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0022 | -0.0038 | 0.7530 | 1.645 | -0.0059 | 1.581 | 0.530 | 8.93 | 4.23 / 1.44 | 0.223 / 0.553 |
| 13 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0013 | -0.0013 | 0.7538 | 1.527 | -0.0032 | 1.460 | 0.530 | 8.92 | 4.51 / 1.53 | 0.223 / 0.553 |
| 14 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0015 | -0.0011 | 0.7536 | 1.634 | -0.0046 | 1.589 | 0.530 | 8.99 | 5.31 / 1.86 | 0.223 / 0.553 |
| 15 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0017 | -0.0038 | 0.7534 | 1.474 | -0.0053 | 1.389 | 0.530 | 8.83 | 3.49 / 0.77 | 0.223 / 0.553 |
| 16 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0009 | -0.0018 | 0.7542 | 1.427 | -0.0024 | 1.335 | 0.530 | 8.83 | 3.97 / 0.98 | 0.223 / 0.553 |
| 17 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0011 | -0.0023 | 0.7539 | 1.648 | -0.0040 | 1.596 | 0.530 | 8.92 | 4.98 / 1.51 | 0.223 / 0.553 |
| 18 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0019 | -0.0041 | 0.7532 | 1.434 | -0.0045 | 1.346 | 0.530 | 8.84 | 3.69 / 0.93 | 0.223 / 0.553 |
| 19 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0012 | -0.0010 | 0.7539 | 1.348 | -0.0021 | 1.257 | 0.530 | 8.83 | 4.06 / 1.08 | 0.223 / 0.553 |
| 20 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | -0.0008 | -0.0008 | 0.7542 | 1.551 | -0.0036 | 1.498 | 0.530 | 8.93 | 5.03 / 1.55 | 0.223 / 0.553 |
| 21 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0022 | -0.0037 | 0.7530 | 1.631 | -0.0052 | 1.567 | 0.530 | 8.93 | 4.22 / 1.43 | 0.223 / 0.553 |
| 22 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0010 | -0.0005 | 0.7541 | 1.520 | -0.0025 | 1.446 | 0.530 | 8.91 | 4.50 / 1.51 | 0.223 / 0.553 |
| 23 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0010 | -0.0005 | 0.7541 | 1.614 | -0.0028 | 1.574 | 0.530 | 8.96 | 5.30 / 1.85 | 0.223 / 0.553 |
| 24 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0020 | -0.0041 | 0.7532 | 1.525 | -0.0060 | 1.440 | 0.530 | 8.84 | 3.52 / 0.84 | 0.223 / 0.553 |
| 25 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0004 | -0.0017 | 0.7546 | 1.453 | -0.0011 | 1.341 | 0.530 | 8.82 | 3.96 / 1.01 | 0.223 / 0.553 |
| 26 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0006 | -0.0013 | 0.7544 | 1.653 | -0.0027 | 1.577 | 0.530 | 8.89 | 4.99 / 1.50 | 0.223 / 0.553 |
| 27 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0016 | -0.0039 | 0.7535 | 1.454 | -0.0057 | 1.363 | 0.530 | 8.83 | 3.73 / 0.96 | 0.223 / 0.553 |
| 28 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0003 | -0.0006 | 0.7547 | 1.342 | -0.0009 | 1.228 | 0.530 | 8.83 | 4.06 / 1.07 | 0.223 / 0.553 |
| 29 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | +0.0000 | -0.0004 | 0.7550 | 1.520 | -0.0013 | 1.442 | 0.530 | 8.88 | 4.95 / 1.52 | 0.223 / 0.553 |
| 30 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0018 | -0.0041 | 0.7534 | 1.606 | -0.0062 | 1.528 | 0.530 | 8.92 | 4.21 / 1.42 | 0.223 / 0.553 |
| 31 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0004 | -0.0009 | 0.7546 | 1.466 | -0.0010 | 1.359 | 0.530 | 8.89 | 4.45 / 1.47 | 0.223 / 0.553 |
| 32 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | +0.0001 | +0.0003 | 0.7551 | 1.523 | -0.0014 | 1.461 | 0.530 | 8.91 | 5.22 / 1.79 | 0.223 / 0.553 |
| 33 | rts2 | mode=rts lq_base=1 lq_L=0 lq_theta=0 | -0.0008 | -0.0023 | 0.7542 | 1.504 | -0.0024 | 1.425 | 0.530 | 8.86 | 4.14 / 1.22 | 0.223 / 0.553 |
| 34 | rts2 | mode=rts lq_base=3 lq_L=0 lq_theta=0 | -0.0016 | -0.0041 | 0.7535 | 1.657 | -0.0042 | 1.617 | 0.530 | 8.90 | 4.24 / 1.34 | 0.223 / 0.553 |
| 35 | rts2 | mode=rts lq_base=0 lq_L=0 lq_theta=-0.5 | -0.0014 | -0.0021 | 0.7537 | 1.397 | -0.0034 | 1.295 | 0.530 | 8.84 | 3.77 / 0.97 | 0.223 / 0.553 |
| 36 | rts2 | mode=rts lq_base=0 lq_L=0 lq_theta=0.5 | +0.0002 | +0.0001 | 0.7551 | 1.369 | -0.0005 | 1.268 | 0.530 | 8.86 | 4.48 / 1.27 | 0.223 / 0.553 |
| 37 | rts2 | mode=rts lq_base=0 lq_L=-0.5 lq_theta=0 | -0.0001 | -0.0010 | 0.7549 | 1.404 | -0.0007 | 1.293 | 0.530 | 8.82 | 3.97 / 1.01 | 0.223 / 0.553 |
| 38 | rts2 | mode=rts lq_base=0 lq_L=0.5 lq_theta=0 | -0.0004 | -0.0007 | 0.7546 | 1.341 | -0.0013 | 1.224 | 0.530 | 8.85 | 4.23 / 1.25 | 0.223 / 0.553 |
| 39 | xf | mode=rts xform=identity lq_base=0 lq_L=0 lq_theta=0 | -0.0004 | -0.0007 | 0.7546 | 0.953 | -0.0080 | 0.918 | 0.530 | 8.80 | 3.81 / 1.07 | 0.223 / 0.553 |
| 40 | xf | mode=rts xform=smooth_inc lq_inc=-2 lq_base=0 lq_L=0 lq_theta=0 | -0.0006 | -0.0010 | 0.7544 | 0.955 | -0.0063 | 0.909 | 0.530 | 8.80 | 3.95 / 1.07 | 0.223 / 0.553 |
| 41 | xf | mode=rts xform=smooth_inc lq_inc=-1 lq_base=0 lq_L=0 lq_theta=0 | -0.0002 | +0.0003 | 0.7548 | 0.922 | -0.0023 | 0.875 | 0.530 | 8.85 | 3.96 / 1.07 | 0.223 / 0.553 |
| 42 | xf | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 | -0.0002 | +0.0014 | 0.7548 | 0.920 | -0.0003 | 0.853 | 0.530 | 8.87 | 3.92 / 1.07 | 0.223 / 0.553 |
| 43 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=-1 lq_L=0 lq_theta=0 | -0.0004 | +0.0031 | 0.7546 | 0.945 | -0.0031 | 0.916 | 0.530 | 8.90 | 3.75 / 1.08 | 0.223 / 0.553 |
| 44 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=1 lq_L=0 lq_theta=0 | -0.0013 | -0.0023 | 0.7538 | 1.310 | -0.0016 | 1.249 | 0.530 | 8.85 | 4.02 / 1.22 | 0.223 / 0.553 |
| 45 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=-1 lq_theta=0 | -0.0002 | +0.0006 | 0.7548 | 1.014 | -0.0009 | 0.958 | 0.530 | 8.85 | 3.82 / 1.01 | 0.223 / 0.553 |
| 46 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=1 lq_theta=0 | -0.0004 | +0.0018 | 0.7546 | 1.318 | -0.0011 | 1.250 | 0.530 | 8.93 | 4.30 / 1.47 | 0.223 / 0.553 |
| 47 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-1 | -0.0023 | -0.0021 | 0.7528 | 1.039 | -0.0054 | 1.016 | 0.530 | 8.87 | 3.54 / 0.96 | 0.223 / 0.553 |
| 48 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=1 | +0.0000 | +0.0008 | 0.7550 | 1.313 | +0.0001 | 1.267 | 0.530 | 8.92 | 4.97 / 1.51 | 0.223 / 0.553 |
| 49 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-0.5 | -0.0010 | -0.0011 | 0.7540 | 0.969 | -0.0026 | 0.919 | 0.530 | 8.86 | 3.68 / 0.97 | 0.223 / 0.553 |
| 50 | rts3 | mode=rts xform=smooth_inc lq_inc=1 lq_base=0 lq_L=0 lq_theta=0 | -0.0004 | -0.0004 | 0.7546 | 1.146 | +0.0004 | 1.057 | 0.530 | 8.84 | 4.09 / 1.07 | 0.223 / 0.553 |
| 51 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 | -0.0006 | +0.0015 | 0.7544 | 0.909 | -0.0010 | 0.848 | 0.530 | 8.88 | 3.63 / 0.92 | 0.223 / 0.553 |
| 52 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=-1 lq_L=0 lq_theta=0 gamma=1 | -0.0009 | +0.0015 | 0.7542 | 0.909 | -0.0034 | 0.874 | 0.530 | 8.90 | 3.50 / 0.93 | 0.223 / 0.553 |
| 53 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-0.5 gamma=1 | -0.0017 | -0.0011 | 0.7534 | 0.966 | -0.0039 | 0.932 | 0.530 | 8.87 | 3.41 / 0.86 | 0.223 / 0.553 |
| 54 | rts4 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 | -0.0001 | +0.0014 | 0.7549 | 0.916 | +0.0004 | 0.852 | 0.530 | 8.87 | 4.01 / 1.07 | 0.223 / 0.553 |
| 55 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 tiphalf=True | -0.0002 | -0.0021 | 0.7548 | 1.455 | +0.0001 | 1.364 | 0.530 | 8.90 | 4.82 / 1.64 | 0.223 / 0.553 |
| 56 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.0 | -0.0023 | -0.0025 | 0.7529 | 1.215 | -0.0030 | 1.133 | 0.530 | 8.96 | 4.59 / 1.45 | 0.223 / 0.553 |
| 57 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.05 | -0.0006 | -0.0000 | 0.7544 | 1.350 | -0.0013 | 1.260 | 0.530 | 8.98 | 5.17 / 1.60 | 0.223 / 0.553 |
| 58 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.2 | +0.0000 | +0.0001 | 0.7550 | 1.505 | +0.0000 | 1.411 | 0.530 | 9.03 | 5.46 / 1.78 | 0.223 / 0.553 |
| 59 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.0 | -0.0010 | -0.0006 | 0.7540 | 1.331 | -0.0009 | 1.236 | 0.530 | 8.98 | 5.01 / 1.68 | 0.223 / 0.553 |
| 60 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.05 | +0.0003 | -0.0001 | 0.7552 | 1.435 | -0.0001 | 1.329 | 0.530 | 9.00 | 5.32 / 1.76 | 0.223 / 0.553 |
| 61 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.2 | +0.0003 | -0.0006 | 0.7552 | 1.541 | -0.0002 | 1.445 | 0.530 | 9.04 | 5.55 / 1.86 | 0.223 / 0.553 |
| 62 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.0 | -0.0001 | -0.0005 | 0.7549 | 1.438 | -0.0003 | 1.334 | 0.530 | 8.98 | 5.30 / 1.82 | 0.223 / 0.553 |
| 63 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.05 | +0.0000 | +0.0000 | 0.7550 | 1.502 | +0.0004 | 1.395 | 0.530 | 9.01 | 5.48 / 1.86 | 0.223 / 0.553 |
| 64 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.2 | +0.0000 | -0.0007 | 0.7550 | 1.582 | -0.0003 | 1.483 | 0.530 | 9.04 | 5.59 / 1.92 | 0.223 / 0.553 |
| 65 | oneeuro | mode=oneeuro xform=icp mincutoff=0.6 beta=0.05 | +0.0000 | -0.0006 | 0.7550 | 1.506 | -0.0003 | 1.398 | 0.530 | 9.00 | 5.31 / 1.76 | 0.223 / 0.553 |
| 66 | sg | mode=sg xform=smooth_inc lq_inc=0 sg_win=5 | +0.0012 | +0.0007 | 0.7561 | 1.208 | +0.0026 | 1.104 | 0.530 | 8.92 | 5.14 / 1.50 | 0.223 / 0.553 |
| 67 | sg | mode=sg xform=smooth_inc lq_inc=0 sg_win=7 | +0.0009 | +0.0011 | 0.7558 | 1.073 | +0.0024 | 0.963 | 0.530 | 8.96 | 5.03 / 1.25 | 0.223 / 0.553 |
| 68 | gap | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=1 | +0.0028 | +0.0013 | 0.7643 | 0.954 | -0.0016 | 0.897 | 0.331 | 5.28 | 3.44 / 1.00 | 0.248 / 0.339 |
| 69 | gap | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=2 | +0.0036 | +0.0006 | 0.7691 | 0.971 | -0.0018 | 0.914 | 0.266 | 4.21 | 3.37 / 1.02 | 0.261 / 0.275 |
| 70 | gap | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 | -0.0005 | +0.0011 | 0.7545 | 0.891 | -0.0006 | 0.843 | 0.530 | 8.87 | 3.80 / 0.94 | 0.223 / 0.553 |
| 71 | gap | mode=oneeuro xform=filter_inc lq_inc=0 G=1 mincutoff=0.6 beta=0.0 | +0.0028 | -0.0023 | 0.7720 | 1.411 | -0.0038 | 1.341 | 0.344 | 5.56 | 4.27 / 1.76 | 0.401 / 0.326 |
| 72 | gap | mode=oneeuro xform=filter_inc lq_inc=0 G=2 mincutoff=0.6 beta=0.0 | +0.0024 | -0.0048 | 0.7787 | 1.432 | -0.0069 | 1.359 | 0.282 | 4.77 | 4.10 / 1.75 | 0.548 / 0.259 |
| 73 | gap2 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=1 | +0.0027 | +0.0017 | 0.7643 | 0.942 | -0.0009 | 0.897 | 0.328 | 5.26 | 3.59 / 1.03 | 0.261 / 0.336 |
| 74 | gap2 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=2 | +0.0035 | +0.0014 | 0.7691 | 0.958 | -0.0009 | 0.916 | 0.265 | 4.20 | 3.50 / 1.05 | 0.261 / 0.272 |
