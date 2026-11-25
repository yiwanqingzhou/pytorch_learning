# build env

## install CUDA

```bash
# add ppa
sudo add-apt-repository ppa:graphics-drivers/ppa -y
sudo apt update

# check available version
ubuntu-drivers devices

# select one version to install
sudo apt install nvidia-driver-595

# confirm
sudo reboot
nvidia-smi
```

## create env via conda

```bash
conda create -n pytorch_learn python=3.10 -y # latest pytorch may need 3.11
conda activate pytorch_learn
```

## install PyTorch

```bash
# check CUDA Version
nvidia-smi

# open https://pytorch.org/get-started/locally/ to get install command
pip3 install torch torchvision
```

## test in python

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
```
