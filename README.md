# D2Q-MoE: A Detector with Depth-Aware Mixture-of-Experts Fusion and Semantic-Relational Query Modulation for Substation Inspection Images

![Overall network architecture](assets/architecture.png)

[View the original architecture figure (PDF)](assets/architecture.pdf)

## Environment

The dependency snapshot in `requirements.txt` is taken from the experimental WSL `dfine` environment (Python 3.10.19, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128). Use a compatible NVIDIA CUDA environment. The snapshot includes other packages installed in that environment. Some packages were installed from local wheels, including `causal-conv1d`, `mamba-ssm` and `selective_scan`. The experimental custom `pycocoeval==1.1.0` package (including `pycocoeval.yoloeval`) must be installed separately from its source or matching wheel; it is not available on the queried package index. Install these packages from compatible distributions before using the snapshot.

```bash
conda create -n d2q-moe python=3.10.19 -y
conda activate d2q-moe
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The network takes RGB and aligned pseudo-depth inputs.

## Dataset configuration

The full-model configurations support the Substation and Gomes datasets. Prepare COCO-format detection annotations and image folders, for example:

```text
data/substation/
  images/{train,val}/
  depth/{train,val}/
  annotations/data_train.json
  annotations/data_val.json
```

Use the equivalent directory layout under `data/gomes/` for Gomes. Edit `dataset/substation/rgbd.yml` or `dataset/gomes/rgbd.yml` to set `train_dataloader.dataset.img_folder`, `val_dataloader.dataset.img_folder`, and their corresponding `ann_file` fields. Each config defaults to 15 classes. For a custom dataset set `num_classes` and use consecutive COCO category IDs starting at 0 (`remap_mscoco_category: false`).
For each RGB image such as `sample.jpg`, supply a spatially aligned single-channel pseudo-depth array (H×W) such as `sample.npy` or `sample.npz` with the same filename stem in the corresponding depth directory. An NPZ must contain one array or the key `arr_0`. The paper uses Depth Anything 3 pseudo-depth. Set `npy_folder` for both splits.


## Training

Run commands from the repository root. Both configurations train the final D2Q-MoE model with AFSS disabled (140 epochs).

```bash
python train.py -c configs/standard_training/d2q-moe/substation.yml --seed 0 --device cuda:0
python train.py -c configs/standard_training/d2q-moe/gomes.yml --seed 0 --device cuda:0
```

To run on multiple GPUs:

```bash
torchrun --nproc_per_node=2 train.py -c configs/standard_training/d2q-moe/substation.yml --seed 0
```

## Testing

Set the validation dataset paths to your test split when evaluating held-out test data. Replace `path/to/checkpoint.pth` with the trained checkpoint.

```bash
python train.py -c configs/standard_training/d2q-moe/substation.yml --resume path/to/checkpoint.pth --test-only --device cuda:0
python train.py -c configs/standard_training/d2q-moe/gomes.yml --resume path/to/checkpoint.pth --test-only --device cuda:0
```

The YAML files define output directories. Use `--output-dir` to override them.

## Acknowledgements

This implementation builds upon DEIM, D-FINE and HGNetv2. See [LICENSE](LICENSE) and the source headers for licensing information.
