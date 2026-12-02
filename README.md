# MultiReSketch

We predict a detailed drawing and an importance map, then use the map to control how much detail to keep.

## Setup

Use Python 3.10+ and a PyTorch build for your machine. Run the commands below from this folder.

```bash
pip install -r requirements.txt
```

Data preparation also needs Cairo (`sudo apt-get install libcairo2` on Linux, or `brew install cairo` on macOS).

## Prepare data

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/download_photosketch.py
python scripts/prepare_photosketch.py
```

These download ControlSketch and Photo-Sketching and build the coarse, intermediate, and fine references under `data/`.

## Train

Train on ControlSketch first, then fine-tune on Photo-Sketching:

```bash
python train.py --config configs/controlsketch.yaml --run_name mrs_cnx_s42
python train.py --config configs/photosketch_finetune.yaml --run_name ft_mrs_cnx_s42 --init_checkpoint outputs/runs/mrs_cnx_s42/best.pt
```

For the three-head baseline:

```bash
python train.py --config configs/controlsketch.yaml --model baseline --run_name base_cnx_s42 --set loss.w_ink=10
```

Checkpoints and training logs go to `outputs/runs/`. Settings are in `configs/`.

## Evaluate

Use rank selection on ControlSketch and zero-shot photos, and learned thresholds after fine-tuning:

```bash
python evaluate.py --checkpoint outputs/runs/mrs_cnx_s42/best.pt --dataset controlsketch --select rank
python evaluate.py --checkpoint outputs/runs/mrs_cnx_s42/best.pt --dataset photosketch --select rank
python evaluate.py --checkpoint outputs/runs/ft_mrs_cnx_s42/best.pt --dataset photosketch --select model
```

Results go to `outputs/eval/`. The baseline uses `--select model`.

For the detail-control curve, run `python scripts/prepare_cumulative.py`, then `python evaluate_k.py --checkpoint outputs/runs/mrs_cnx_s42/best.pt`.

After preparing the k-stroke references, `bash scripts/run_all.sh` runs both models and encoders across three seeds. External methods have separate setup instructions in [scripts/external/README.md](scripts/external/README.md).
