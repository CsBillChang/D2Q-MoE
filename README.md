# D2Q-MoE: A Detector with Depth-Aware Mixture-of-Experts Fusion and Semantic-Relational Query Modulation for Substation Inspection Images

![Overall network architecture](assets/architecture.png)

## Environment

```bash
conda create -n d2q-moe python=3.10.19 -y
conda activate d2q-moe
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Dataset

[dataset/example.yml](dataset/example.yml)

```text
data/
  images/{train,val}/
  depth/{train,val}/
  annotations/data_train.json
  annotations/data_val.json
```

## Training and Testing

```bash
python train.py -c configs/models/d2q-moe.yml --seed 0 --device cuda:0
python train.py -c configs/models/d2q-moe.yml --resume path/to/checkpoint.pth --test-only --device cuda:0
```
