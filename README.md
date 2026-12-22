# DL-project

This repository collects four sets of PyTorch experiments. Start with
[1.py](1.py) to train a convolutional network on handwritten digits.
It downloads MNIST automatically and works on CPU or CUDA.

## Run the MNIST experiment

From the repository root, run these commands in a macOS or Linux shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision scikit-learn wandb
WANDB_MODE=offline python 1.py --lr 0.001 --name mnist-cnn
```

The first run needs internet access to download MNIST into `data/MNIST/`.
Training takes 10 epochs with a batch size of 64. The script prints the
average loss every 100 batches, then reports training and test accuracy.
The offline setting keeps Weights & Biases logs in `wandb/` on your machine.

## Other experiments

These scripts use paths from the original training machines. Update the
input and output paths in the script you choose before running it.

| Task | Scripts | Data to prepare |
| --- | --- | --- |
| Image classification | [2.py](2.py) | Separate train and test directories, each with a subdirectory per class for `ImageFolder`. |
| Chinese poetry modeling | [3.py](3.py), [32.py](32.py), [33.py](33.py), [34.py](34.py), [35.py](35.py) | Point the dataset path at the included [data/tang.npz](data/tang.npz). |
| Chinese comment classification | [4.py](4.py), [41.py](41.py), [43.py](43.py), [44.py](44.py) | Supply `train.txt`, `validation.txt`, `test.txt` and `wiki_word2vec_50.bin` separately. |

The installation commands above cover the MNIST example. The other
experiments may require additional packages. The [shell scripts](script/)
record the original learning-rate sweeps and also contain machine-specific paths.
