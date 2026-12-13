#!/usr/bin/env python3
"""Edit a shuffle's pytorch_config.yaml (graph, assembly, stride, augmentation, schedule) and train it.

    python train.py --proj runs/projK8 --shuffle 1 --graph chain2 --epochs 60 --batch 8 \
        --set data.train.affine.rotation=180 --set model.backbone.output_stride=8 [--no-train]
"""
import argparse, json, sys
from pathlib import Path
import yaml


def set_dot(cfg, key, value):
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if isinstance(d, list):
            d = d[int(p)]
        else:
            if d.get(p) is None:
                d[p] = {}
            d = d[p]
    last = parts[-1]
    if isinstance(d, list):
        d[int(last)] = value
    else:
        d[last] = value


def make_graph(name, K):
    chain = [[i, i + 1] for i in range(K - 1)]
    if name == "chain":
        return chain
    if name == "chain2":
        return chain + [[i, i + 2] for i in range(K - 2)]
    if name == "chain3":
        return chain + [[i, i + 2] for i in range(K - 2)] + [[i, i + 3] for i in range(K - 3)]
    if name == "full":
        return [[i, j] for i in range(K) for j in range(i + 1, K)]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", required=True); ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--graph", default=None); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None); ap.add_argument("--save-epochs", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], help="dotted.key=json_value")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    proj = Path(a.proj).resolve()
    cfgs = list((proj / "dlc-models-pytorch").glob(f"iteration-0/*shuffle{a.shuffle}/train/pytorch_config.yaml"))
    assert len(cfgs) == 1, cfgs
    pc = cfgs[0]
    cfg = yaml.safe_load(pc.read_text())
    K = cfg["model"]["heads"]["bodypart"]["predictor"].get("num_multibodyparts")
    head = cfg["model"]["heads"]["bodypart"]
    if a.graph:
        g = make_graph(a.graph, K)
        head["predictor"]["graph"] = g
        head["predictor"]["edges_to_keep"] = list(range(len(g)))
        for gen in head["target_generator"]["generators"]:
            if gen["type"] == "PartAffinityFieldGenerator":
                gen["graph"] = g
        head["paf_config"]["channels"][-1] = 2 * len(g)
    cfg["train_settings"]["dataloader_workers"] = 8
    cfg["train_settings"]["dataloader_pin_memory"] = True
    if a.epochs:
        cfg["train_settings"]["epochs"] = a.epochs
    if a.batch:
        cfg["train_settings"]["batch_size"] = a.batch
    if a.save_epochs:
        cfg["runner"]["snapshots"]["save_epochs"] = a.save_epochs
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_dot(cfg, k, json.loads(v))
    pc.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", pc)
    if a.no_train:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fast_targets  # noqa: F401  (GPU target generation, identical targets)
    import os
    if os.environ.get("DLC_FAST_GS"):   # CTD: faster generative sampling of conditions (same distribution)
        import fast_gensample  # noqa: F401
        import fast_condenc  # noqa: F401  (condition heatmaps drawn and blurred on the GPU, same values)
    if os.environ.get("DLC_FRESH_SCHEDULER"):   # warm restart: do not restore the snapshot's scheduler state
        from deeplabcut.pose_estimation_pytorch.runners import train as _tr
        _orig = _tr.TrainingRunner._load_scheduler_state_dict
        _tr.TrainingRunner._load_scheduler_state_dict = lambda self, load_state_dict, snapshot: _orig(self, False, snapshot)
    import deeplabcut
    deeplabcut.train_network(str(proj / "config.yaml"), shuffle=a.shuffle, device=a.device)


if __name__ == "__main__":
    main()
