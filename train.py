"""Train MultiReSketch or the three-head baseline.

    # Stage 1: ControlSketch
    python train.py --config configs/controlsketch.yaml --model multiresketch --run_name mrs_s42
    python train.py --config configs/controlsketch.yaml --model baseline --run_name base_s42 --set loss.w_ink=10
    # Stage 2: Photo-Sketching fine-tuning from the Stage 1 checkpoint
    python train.py --config configs/photosketch_finetune.yaml --model multiresketch --run_name ft_mrs_s42 \
        --init_checkpoint outputs/runs/mrs_s42/best.pt
    # smoke test
    python train.py --model multiresketch --subset 32 --max_steps 10

Two stages: (1) encoder frozen, lr = stage1_lr; (2) full network, lr = stage2_lr with cosine decay. The model is
validated after every epoch; best.pt is the checkpoint with the highest validation mean line F1 over the three
levels. Writes outputs/runs/{run_name}/{config.yaml, log.csv, vis/, best.pt, last.pt}.
"""
import argparse
import csv
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dataset import LEVELS, PhotoSketchDataset, SketchDataset, denormalize  # noqa: E402
from src.losses import MultiLevelLoss  # noqa: E402
from src.metrics import MetricMeter, sample_metrics  # noqa: E402
from src.models import MODELS, build_model  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def apply_overrides(cfg, overrides):
    """--set a.b=value (value parsed as YAML)."""
    for kv in overrides:
        key, value = kv.split("=", 1)
        *path, last = key.split(".")
        node = cfg
        for k in path:
            node = node.setdefault(k, {})
        value = yaml.safe_load(value)
        if isinstance(value, str):  # PyYAML reads "3e-05" as a string
            try:
                value = float(value)
            except ValueError:
                pass
        node[last] = value
    return cfg


def build_datasets(cfg, subset):
    d = cfg["data"]
    vsub = max(subset // 4, 8) if subset else None
    if d["dataset"] == "photosketch":
        kw = dict(root=d["root"], crop_size=d.get("crop_size", 256), seed=cfg["seed"])
        return (PhotoSketchDataset(d["manifest"], "train", augment=True, subset=subset, **kw),
                PhotoSketchDataset(d["manifest"], "val", augment=False, subset=vsub, **kw))
    return (SketchDataset(d["manifest"], "train", d["root"], augment=True, subset=subset, seed=cfg["seed"]),
            SketchDataset(d["manifest"], "val", d["root"], augment=False, subset=vsub, seed=cfg["seed"]))


@torch.no_grad()
def validate(model, loader, criterion, device, ecfg):
    model.eval()
    losses, metrics = MetricMeter(), MetricMeter()
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch["image"])
        _, parts = criterion(out, batch)
        losses.add({f"loss_{k}": v.item() for k, v in parts.items()})
        for i in range(batch["image"].shape[0]):
            pred = {lv: out[lv][i, 0].float().cpu().numpy() for lv in LEVELS}
            gt = {lv: batch[lv][i, 0].cpu().numpy() for lv in LEVELS}
            metrics.add(sample_metrics(pred, gt, ecfg["tolerance_px"], ecfg["thresh"]))
    return {**{k: v for k, v in losses.means().items() if k != "mean_f1"}, **metrics.means()}


@torch.no_grad()
def save_visuals(model, batch, device, path):
    """Rows = samples: input, predicted levels, reference levels (+ S for MultiReSketch)."""
    model.eval()
    batch = to_device(batch, device)
    out = model(batch["image"])
    cols = [(out[lv][:, 0], f"pred {lv}") for lv in LEVELS] + [(batch[lv][:, 0], f"ref {lv}") for lv in LEVELS]
    has_s = "S" in out
    n, nc = batch["image"].shape[0], 1 + len(cols) + int(has_s)
    fig, axes = plt.subplots(n, nc, figsize=(2.0 * nc, 2.0 * n), squeeze=False)
    imgs = denormalize(batch["image"]).permute(0, 2, 3, 1).cpu().numpy()
    for i in range(n):
        axes[i, 0].imshow(imgs[i])
        for c, (t, _) in enumerate(cols, 1):
            axes[i, c].imshow(1 - t[i].float().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        if has_s:
            axes[i, -1].imshow(out["S"][i, 0].cpu().numpy(), cmap="magma")
        titles = ["input"] + [t for _, t in cols] + (["S (importance)"] if has_s else [])
        for c, title in enumerate(titles):
            axes[i, c].set_title(title if i == 0 else "", fontsize=8)
            axes[i, c].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=60)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/controlsketch.yaml")
    ap.add_argument("--model", choices=MODELS, default="multiresketch")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--init_checkpoint", default=None, help="initialise the weights from this checkpoint (Stage 2)")
    ap.add_argument("--subset", type=int, default=None, help="use only N training samples (val: N // 4, min 8)")
    ap.add_argument("--max_steps", type=int, default=None, help="stop after this many optimizer steps")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config entries, e.g. --set loss.w_ink=10 model.encoder=resnet34 seed=1")
    args = ap.parse_args()

    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    dcfg, mcfg, tcfg, ecfg = cfg["data"], cfg["model"], cfg["train"], cfg["eval"]
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or f"{args.model}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(cfg["log"]["out_dir"], run_name)
    os.makedirs(os.path.join(run_dir, "vis"), exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump({**cfg, "model_type": args.model, "cli": vars(args)}, f, sort_keys=False)

    train_ds, val_ds = build_datasets(cfg, args.subset)
    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=dcfg["batch_size"], shuffle=True, generator=g, drop_last=True,
                              num_workers=dcfg["num_workers"], pin_memory=device.type == "cuda",
                              persistent_workers=dcfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=max(1, dcfg["batch_size"] // 2), shuffle=False, num_workers=0)
    vis_idx = list(range(0, len(val_ds), max(1, len(val_ds) // ecfg["num_vis"])))[:ecfg["num_vis"]]
    vis_batch = next(iter(DataLoader(torch.utils.data.Subset(val_ds, vis_idx), batch_size=len(vis_idx))))
    print(f"device={device}  run_dir={run_dir}  train={len(train_ds)}  val={len(val_ds)}")

    model = build_model(args.model, mcfg).to(device)
    if args.init_checkpoint:
        init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        assert init["model_type"] == args.model, (init["model_type"], args.model)
        model.load_state_dict(init["model"])
        print(f"initialised from {args.init_checkpoint} (epoch {init['epoch']})")
    criterion = MultiLevelLoss(cfg["loss"]["w_ink"], cfg["loss"]["lambda_density"])

    log_path = os.path.join(run_dir, "log.csv")
    if os.path.exists(log_path):
        os.remove(log_path)
    step, epoch, best_f1, done = 0, 0, -1.0, False
    for stage, n_epochs, lr, freeze in [(1, tcfg["stage1_epochs"], tcfg["stage1_lr"], True),
                                        (2, tcfg["stage2_epochs"], tcfg["stage2_lr"], False)]:
        if done or n_epochs <= 0:
            continue
        model.freeze_encoder() if freeze else model.unfreeze_encoder()
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        scheduler = None
        if stage == 2 and tcfg.get("stage2_schedule", "cosine") == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs * len(train_loader))
        print(f"== stage {stage}: encoder {'frozen' if freeze else 'trainable'}, lr {lr}, {n_epochs} epochs")
        for _ in range(n_epochs):
            epoch += 1
            model.train()
            t0, train_loss, n_b = time.time(), 0.0, 0
            for batch in train_loader:
                batch = to_device(batch, device)
                loss, _ = criterion(model(batch["image"]), batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler:
                    scheduler.step()
                step, n_b, train_loss = step + 1, n_b + 1, train_loss + loss.item()
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break

            val = validate(model, val_loader, criterion, device, ecfg)
            row = {"epoch": epoch, "stage": stage, "step": step, "lr": optimizer.param_groups[0]["lr"],
                   "time_s": round(time.time() - t0, 1), "train_loss": train_loss / max(n_b, 1),
                   **{f"val_{k}": v for k, v in val.items()}}
            if hasattr(model, "thresholds"):
                row.update(dict(zip(("t_coarse", "t_intermediate", "T"), (float(x) for x in model.thresholds()))))
            with open(log_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
            print(f"epoch {epoch} (stage {stage}) train loss {row['train_loss']:.4f}  val F1 c/i/f "
                  f"{val['coarse_f1']:.3f}/{val['intermediate_f1']:.3f}/{val['fine_f1']:.3f}  mean {val['mean_f1']:.4f}",
                  flush=True)
            save_visuals(model, vis_batch, device, os.path.join(run_dir, "vis", f"epoch_{epoch:03d}.png"))
            ckpt = {"model": model.state_dict(), "model_type": args.model, "config": cfg, "epoch": epoch, "val": val}
            torch.save(ckpt, os.path.join(run_dir, "last.pt"))
            if val["mean_f1"] > best_f1:
                best_f1 = val["mean_f1"]
                torch.save(ckpt, os.path.join(run_dir, "best.pt"))
            if done:
                break
    print(f"finished: {step} steps, best val mean F1 {best_f1:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
