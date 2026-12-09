# SparCross: Adaptive Relative Pose Correction for Sparse Cooperative 3D Detection

SparCross detects vehicles in 3D by sharing sparse LiDAR queries across vehicles. Moving objects can shift between frames, so motion-compensated temporal query attention (MCTQA) uses predicted velocities to account for that displacement when weighting historical queries. Before cross-vehicle fusion, sparse target association and modulation for pose calibration (STAMP) matches detections across vehicles and uses the geometry of those matches to scale translation and yaw corrections separately.

![SparCross framework showing how each vehicle encodes LiDAR point clouds into sparse queries, MCTQA incorporates query history, and STAMP aligns the cooperating vehicle’s queries for fusion and 3D detection.](assets/framework.png)

- **MCTQA** — [Temporal query attention and motion compensation](sparcross/modules/fusion/temporal_fusion_v2.py)
- **STAMP** — [Cross-vehicle matching](sparcross/modules/fusion/stamp_v2/matching.py) and [pose correction modulation](sparcross/modules/fusion/stamp_v2/evidence_gate.py)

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

Train SparCross from random initialization for **60 epochs** on either dataset. Each command runs the full training schedule with MCTQA and STAMP.

```bash
python run.py train opv2v --data data/OPV2V --meta data/meta/opv2v-train
python run.py train v2v4real --data data/V2V4Real --meta data/meta/v2v4real-train
```

Checkpoints are saved under `runs/<dataset>/`. Use `--output <directory>` to choose a different run directory. The per-dataset optimizer and module settings are in `configs/`.

## Evaluate

```bash
python run.py test opv2v --data data/OPV2V --meta data/meta/opv2v-test --noise 1.25
python run.py test v2v4real --data data/V2V4Real --meta data/meta/v2v4real-test --noise 1.25
```

Evaluation loads the model at the end of the 60-epoch schedule. Use `--checkpoint` for a relocated checkpoint. `--noise` gives the per-axis translation standard deviation in metres and the yaw standard deviation in degrees. Zero selects clean inputs. The test levels are 0, 0.25, 0.5, 0.75, 1 and 1.25. Perturbations are applied independently per collaborator and frame, with a clean ego pose. Use `--distribution laplace` for variance-matched Laplace noise. Read the **BEV Global Sorted** AP@50 and AP@70 values in the evaluation log.

The OPV2V evaluation selects 2,122 four-frame endpoints with selection seed 20260722. V2V4Real evaluates every endpoint in the supplied test split. The full test split used here contains 1,993 frames.

The paper reports the following **BEV AP@0.7** values (`AP@70` in the evaluation log). The commands above use Gaussian noise with standard deviations of 1.25 m per translation axis and 1.25° in yaw. Use `--noise 0` for the clean column.

| Dataset | Clean (`--noise 0`) | Gaussian (`--noise 1.25`) |
| --- | ---: | ---: |
| OPV2V | 0.910 | 0.755 |
| V2V4Real | 0.446 | 0.411 |
