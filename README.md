# Paper Replications

PyTorch implementations of deep learning papers.

| Paper | Dataset / Task | Folder |
|---|---|---|
| [AlexNet](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf) (2012) | CIFAR-10 | [`AlexNet/`](./AlexNet) |
| [ResNet-34](https://arxiv.org/abs/1512.03385) (2015) | Imagenette | [`ResNet/`](./ResNet) |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | Seq2Seq translation | [`attention_is_all_you_need/`](./attention_is_all_you_need) |

## Setup

Requires Python 3.8+, PyTorch, and TorchVision:

```bash
pip install torch torchvision
```

## Usage

### AlexNet

Trains AlexNet on CIFAR-10 (downloads automatically):

```bash
cd AlexNet
python train.py
```

Override defaults with `--epochs`, `--batch-size`, or `--lr` (run `python train.py --help` for all options). There is also a notebook in [`alexnet.ipynb`](./AlexNet/alexnet.ipynb).

### ResNet

ResNet-34 (`BasicBlock`) trained on Imagenette at 224x224 (downloads automatically). A GPU is strongly recommended.

- **Colab:** Open [`run_on_colab.ipynb`](./ResNet/run_on_colab.ipynb), switch the runtime to GPU, and run all cells.
- **Local:**
  ```bash
  cd ResNet
  python train_resnet.py
  ```
  Edit the constants at the top of [`train_resnet.py`](./ResNet/train_resnet.py) to adjust epochs, batch size, or learning rate.

### Attention Is All You Need

Encoder-decoder Transformer built from scratch in [`model/`](./attention_is_all_you_need/model). Runs on a small built-in English-French dataset by default:

```bash
cd attention_is_all_you_need
python train.py
```

Use `--preset paper` for the full paper configuration (`d_model=512`, 6 layers, 8 heads), or pass your own line-aligned files with `--src-file` and `--trg-file` (run `python train.py --help` for all options).
