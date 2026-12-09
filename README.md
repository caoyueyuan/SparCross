# SparCross

SparCross is a LiDAR-based cooperative 3D object detector for OPV2V and V2V4Real. Motion-conditioned temporal query attention (MCTQA) integrates query history, and STAMP corrects the reported relative pose before cross-vehicle fusion.

## Environment

Use Linux, an NVIDIA GPU, CUDA Toolkit 11.8 with `nvcc`, a compatible C++ compiler and OpenBLAS development headers. The release smoke tests used Python 3.9, PyTorch 2.1.0+cu118 and MinkowskiEngine 0.5.4. Run these commands from the repository root in a fresh environment.

```bash
conda create -n sparcross python=3.9 -y
conda activate sparcross
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install torch-scatter==2.1.2+pt21cu118 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
git clone https://github.com/CiSong10/MinkowskiEngine.git /tmp/sparcross-minkowski
(cd /tmp/sparcross-minkowski && git checkout 829bf19859c650776f9466dd2b14b44a91eb1fa9 && python setup.py install --blas=openblas --force_cuda)
python -m pip install --no-build-isolation ./sparcross/ops
python -c 'import torch, cuda_ops, MinkowskiEngine; print(torch.cuda.is_available())'
```

## Data

Obtain the LiDAR point clouds and annotations from the dataset providers. The data root must contain `train/<scenario>/<agent>/` and `test/<scenario>/<agent>/`. Existing CoSense-format annotations can be passed directly using `--meta`. Each metadata directory contains one JSON file per scenario and a split list such as `train.txt` or `test.txt`. [OPV2V](https://mobility-lab.seas.ucla.edu/opv2v/) · [V2V4Real](https://mobility-lab.seas.ucla.edu/v2v4real/)

To convert raw YAML and point clouds, create a separate metadata directory per split. This preserves split-specific annotations even when scenario names recur. The converter accepts `.pcd` by default and supports `--extension bin` for four-channel binary point clouds.

```bash
python prepare_data.py opv2v train --data data/OPV2V --meta data/meta/opv2v-train
python prepare_data.py opv2v test --data data/OPV2V --meta data/meta/opv2v-test
python prepare_data.py v2v4real train --data data/V2V4Real --meta data/meta/v2v4real-train
python prepare_data.py v2v4real test --data data/V2V4Real --meta data/meta/v2v4real-test
```

## Train

Train SparCross from random initialization for **60 epochs** on either dataset. A single command runs the full schedule, including STAMP and motion-conditioned attention. The training log records the cumulative epoch from 1 to 60.

```bash
python run.py train opv2v --data data/OPV2V --meta data/meta/opv2v-train
python run.py train v2v4real --data data/V2V4Real --meta data/meta/v2v4real-train
```

Checkpoints are saved under `runs/<dataset>/`. Use `--output <directory>` to choose a different run directory. The per-dataset optimizer and module settings are in `configs/`.

## Evaluate

```bash
python run.py test opv2v --data data/OPV2V --meta data/meta/opv2v-test --noise 0.5
python run.py test v2v4real --data data/V2V4Real --meta data/meta/v2v4real-test --noise 0.5
```

Evaluation loads the model at the end of the 60-epoch schedule. Use `--checkpoint` for a relocated checkpoint. `--noise` gives the per-axis translation standard deviation in metres and the yaw standard deviation in degrees. Zero selects clean inputs. The test levels are 0, 0.25, 0.5, 0.75, 1 and 1.25. Perturbations are applied independently per collaborator and frame, with a clean ego pose. Use `--distribution laplace` for variance-matched Laplace noise. Read the **BEV Global Sorted** AP@50 and AP@70 values in the evaluation log.

The OPV2V evaluation selects 2,122 four-frame endpoints with selection seed 20260722. V2V4Real evaluates every endpoint in the supplied test split. The historical full V2V4Real metadata had 1,993 test frames, including 147 shared with training. Record the split used when reporting scores.

## Attribution

The detector, agent framework and CUDA operators build on work by Yunshuang Yuan and collaborators. The upstream MIT license and copyright notice are included in `LICENSE`. [CoSense3D](https://github.com/YuanYunshuang/CoSense3D) · [Upstream detector paper](https://arxiv.org/abs/2503.12982)
