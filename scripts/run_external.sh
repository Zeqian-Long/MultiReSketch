#!/bin/bash
# External baselines with released weights (Table 1): Photo-Sketching and Informative Drawings.
# Setup of the third-party code and weights: scripts/external/README.md. The binarisation threshold is chosen on
# validation (fine-level F1), then the test split is scored once with it.
#
#   bash scripts/run_external.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
L=scripts/external/lists
O=outputs/external
G="$(seq -s " " 0.05 0.05 0.95)"
for m in photosketch informative_drawings; do
  for ds in controlsketch photosketch; do
    for sp in val test; do
      $PY scripts/external/run_$m.py --inputs $L/${ds}_$sp.txt --out $O/$m/${ds}_$sp --skip_existing
    done
    $PY scripts/eval_external.py --name $m --dataset $ds --pred_dir $O/$m/${ds}_val --split val --thresh_grid $G
    t=$($PY -c "import json; print(json.load(open('$O/${m}_${ds}_thresh.json'))['thresh'])")
    $PY scripts/eval_external.py --name $m --dataset $ds --pred_dir $O/$m/${ds}_test --split test --thresh $t
  done
done
