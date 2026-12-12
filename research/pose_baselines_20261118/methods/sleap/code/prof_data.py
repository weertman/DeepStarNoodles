#!/usr/bin/env python3
"""Time the training dataset __getitem__ in one process (data-loading bottleneck check)."""
import sys, time, torch
from omegaconf import OmegaConf
from sleap_nn.training.model_trainer import ModelTrainer
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastmaps; fastmaps.install()
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
cfg = OmegaConf.load(sys.argv[1]); OmegaConf.set_struct(cfg, False)
cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(sys.argv[3:] + ["data_config.data_pipeline_fw=torch_dataset", "trainer_config.save_ckpt=false", "trainer_config.run_name=prof"]))
tr = ModelTrainer.get_model_trainer_from_config(cfg)
from sleap_nn.data.custom_datasets import get_train_val_datasets
ds, _ = get_train_val_datasets(tr.train_labels, tr.val_labels, tr.config, rank=0)
print(type(ds))
t = time.time(); n = 20
import cProfile, pstats
pr = cProfile.Profile(); pr.enable()
for i in range(n):
    s = ds[i]
pr.disable()
print("per sample s", (time.time() - t) / n, {k: tuple(v.shape) for k, v in s.items() if hasattr(v, "shape")})
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
