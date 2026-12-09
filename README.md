# SparseCross

SparseCross is a LiDAR-based cooperative 3D object detector for OPV2V and V2V4Real. It shares sparse object queries between vehicles. The OPV2V model uses motion-conditioned temporal query attention (MCTQA) and STAMP to correct the relative pose before cross-vehicle fusion. This repository contains training, inference and data preparation code. All model weights are generated locally.

## Training schedule

Each dataset starts with **50 epochs of clean detector training from random initialization**. Each subsequent stage loads its predecessor's model parameters, initializes any new branch and starts a fresh optimizer. Stage lengths and frozen modules are defined in the dataset-specific YAML files under `configs/`.

| Stage | OPV2V | V2V4Real | Training objective |
| --- | ---: | ---: | --- |
| `detector` | 50 | 50 | Train the sparse detector using reported poses. |
| `b1` | 5 | 5 | Train the STAMP pose selection and reliability module on mixed clean/noisy inputs. |
| `b2` | 3 | 3 | Continue training with the cooperative fusion and detection head unfrozen. |
| `b3` | 1 | 1 | Fine-tune the same branches with the final-stage optimizer configuration. |
| `motion` | 1 | — | Train the temporal attention bias, with the other parameters frozen. |
| `evidence` | 9 | — | Replace the spatial gate and train its translation and yaw coefficients from matching evidence. |

OPV2V reaches the motion checkpoint after 60 epochs. The separate evidence-gate experiment takes the total to 69. The recorded V2V4Real experiment initialized B1 from detector epoch 55 and evaluated the B1 checkpoint with a single-coefficient spatial gate. The public schedule moves that handoff to epoch 50 and retains the B2 and B3 continuation, for 59 epochs in total. Scores from that historical checkpoint have not been re-established for the public initialization. The two-coefficient evidence gate has a recorded training recipe on OPV2V only.

## Environment

Use Linux, an NVIDIA GPU, CUDA Toolkit 11.8 with `nvcc`, a compatible C++ compiler and OpenBLAS development headers. The release smoke tests used Python 3.9, PyTorch 2.1.0+cu118 and MinkowskiEngine 0.5.4. Run these commands from the repository root in a fresh environment.

```bash
conda create -n sparsecross python=3.9 -y
conda activate sparsecross
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install torch-scatter==2.1.2+pt21cu118 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
git clone https://github.com/CiSong10/MinkowskiEngine.git /tmp/sparsecross-minkowski
(cd /tmp/sparsecross-minkowski && git checkout 829bf19859c650776f9466dd2b14b44a91eb1fa9 && python setup.py install --blas=openblas --force_cuda)
python -m pip install --no-build-isolation ./sparsecross/ops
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

```bash
python run.py plan opv2v
python run.py train opv2v --data data/OPV2V --meta data/meta/opv2v-train
python run.py train v2v4real --data data/V2V4Real --meta data/meta/v2v4real-train
```

Each command runs the stages in order and writes the resulting checkpoint links under `runs/<dataset>/`. Use `--stage motion` on OPV2V to stop after epoch 60. To run the nine-epoch gate experiment later, use the same output directory and pass `--start-at evidence`. An interrupted stage can be retrained from its completed predecessor using `--start-at <stage>`. Use `--output <directory>` for an independent run.

## Evaluate

```bash
python run.py test opv2v --stage motion --data data/OPV2V --meta data/meta/opv2v-test --noise 0.5
python run.py test opv2v --stage evidence --data data/OPV2V --meta data/meta/opv2v-test --noise 0.5
python run.py test v2v4real --stage b1 --data data/V2V4Real --meta data/meta/v2v4real-test --noise 0.5
```

The examples use the corresponding training output. Use `--checkpoint` for a relocated checkpoint. `--noise` gives the per-axis translation standard deviation in metres and the yaw standard deviation in degrees. Zero selects clean inputs. The test levels are 0, 0.25, 0.5, 0.75, 1 and 1.25. Perturbations are applied independently per collaborator and frame, with a clean ego pose. Use `--distribution laplace` for variance-matched Laplace noise. Read the **BEV Global Sorted** AP@50 and AP@70 values in the evaluation log.

The OPV2V evaluation selects 2,122 four-frame endpoints with selection seed 20260722. V2V4Real evaluates every endpoint in the supplied test split. The historical full V2V4Real metadata had 1,993 test frames, including 147 shared with training. Record the split used when reporting scores.

## Attribution

The detector, agent framework and CUDA operators build on work by Yunshuang Yuan and collaborators. The upstream MIT license and copyright notice are included in `LICENSE`. [CoSense3D](https://github.com/YuanYunshuang/CoSense3D) · [Upstream detector paper](https://arxiv.org/abs/2503.12982)
