#!/usr/bin/env python3
"""Train a sleap-nn model from a YAML config without the CLI's post-training inference on train/val.

    python train.py cfg/bu_k8_v1.yaml trainer_config.run_name=xyz trainer_config.max_epochs=3
(overrides are OmegaConf dotlist entries; keys may be new)
"""
import sys, time
from omegaconf import OmegaConf
from sleap_nn.training.model_trainer import ModelTrainer
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastmaps; fastmaps.install()
if float(os.environ.get("DEGRADE_P", "0")) > 0:  # resolution-degradation augmentation (round 5), training only
    import degrade; degrade.install(float(os.environ["DEGRADE_P"]), float(os.environ.get("DEGRADE_MAX", "4")))

cfg = OmegaConf.load(sys.argv[1])
OmegaConf.set_struct(cfg, False)
cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(sys.argv[2:]))
t = time.time()
trainer = ModelTrainer.get_model_trainer_from_config(cfg)
trainer.train()
print(f"TRAIN_DONE seconds={time.time() - t:.0f}", flush=True)
