#!/bin/bash
# Every training and test run behind the report, in order (3 seeds, both methods). Run from the repository root
# after the data preparation steps in the README. Each training run takes ~0.5-1 h on one modern GPU.
#
#   bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS="42 1 2"

for s in $SEEDS; do
  for enc in cnx r34; do
    E=$([ $enc = cnx ] && echo tu-convnext_tiny || echo resnet34)
    # Stage 1: ControlSketch (5 epochs frozen encoder + 30 epochs full network)
    $PY train.py --config configs/controlsketch.yaml --model multiresketch --run_name mrs_${enc}_s$s \
        --set model.encoder=$E seed=$s
    $PY train.py --config configs/controlsketch.yaml --model baseline --run_name base_${enc}_s$s \
        --set model.encoder=$E seed=$s loss.w_ink=10
  done
  # Stage 2: Photo-Sketching fine-tuning (ConvNeXt-T models), same recipe for both methods
  for m in mrs base; do
    model=$([ $m = mrs ] && echo multiresketch || echo baseline)
    $PY train.py --config configs/photosketch_finetune.yaml --model $model --run_name ft_${m}_cnx_s$s \
        --init_checkpoint outputs/runs/${m}_cnx_s$s/best.pt --set seed=$s
  done
done

# Test evaluation (once per final model)
for s in $SEEDS; do
  for enc in cnx r34; do
    for ds in controlsketch photosketch; do   # photosketch here = zero-shot transfer
      $PY evaluate.py --checkpoint outputs/runs/mrs_${enc}_s$s/best.pt  --dataset $ds --select rank --q cs
      $PY evaluate.py --checkpoint outputs/runs/base_${enc}_s$s/best.pt --dataset $ds --select model
    done
  done
  $PY evaluate.py --checkpoint outputs/runs/ft_mrs_cnx_s$s/best.pt  --dataset photosketch --select model
  $PY evaluate.py --checkpoint outputs/runs/ft_base_cnx_s$s/best.pt --dataset photosketch --select model
  # detail control across 11 stroke counts (Fig. 5)
  $PY evaluate_k.py --checkpoint outputs/runs/mrs_cnx_s$s/best.pt
  $PY evaluate_k.py --checkpoint outputs/runs/base_cnx_s$s/best.pt
done

$PY scripts/summarize.py      # -> outputs/results.md (Tables 1-3, Fig. 5 means)
$PY scripts/make_figures.py --ours outputs/runs/mrs_cnx_s42/best.pt --base outputs/runs/base_cnx_s42/best.pt \
    --ours_ft outputs/runs/ft_mrs_cnx_s42/best.pt --base_ft outputs/runs/ft_base_cnx_s42/best.pt
