# External baselines (released weights, no retraining)

Inference wrappers for the two released photo-to-line-drawing models in Table 1. They import the official model code
from `third_party/` (not modified) and reproduce the official test preprocessing. Output: one black-on-white PNG per
input image, same size as the input.

| script | method |
|---|---|
| `run_photosketch.py` | Photo-Sketching (Li et al., WACV 2019): pix2pix `resnet_9blocks`, input resized to 256 x 256 as in the official test code |
| `run_informative_drawings.py` | Informative Drawings (Chan et al., CVPR 2022), `contour_style`: shorter side 256, aspect ratio kept |

## Setup (from the repository root)

```bash
mkdir -p third_party && cd third_party
# Photo-Sketching code + pretrained generator
git clone https://github.com/mtli/PhotoSketch.git
mkdir -p PhotoSketch_weights && cd PhotoSketch_weights
gdown 1TQf-LyS8rRDDapdcTnEgWzYJllPgiXdj && unzip -o pretrained.zip && rm pretrained.zip   # -> latest_net_G.pth
cd ..
# Informative Drawings code + pretrained generators
git clone --depth 1 https://github.com/carolineec/informative-drawings.git
mkdir -p informative-drawings_weights && cd informative-drawings_weights
gdown 1MIdHzecxz-z0uY3ARL_R40DlKcuQxiDk && unzip -o model.zip && rm model.zip   # -> model/contour_style/netG_A_latest.pth
cd ../..
```

The weight links are the ones given in each project's README.

## Run

`bash scripts/run_external.sh` runs both models on the ControlSketch and Photo-Sketching val / test images
(`lists/*.txt`), picks the binarisation threshold on val (fine-level F1) and scores test once with
`scripts/eval_external.py`. Results: `outputs/external/{photosketch,informative_drawings}_{dataset}_test.json`.
The two methods output a single drawing, so they are compared with our fine level only.
