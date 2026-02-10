# pix2pix (image-to-image translation)

This repository implements a minimal pix2pix conditional GAN using PyTorch.

Usage
- Prepare a dataset of paired images where input and target are concatenated side-by-side (left|right). Place them in `data/train/`.
- Install requirements:

```
pip install -r requirements.txt
```

- Train:

```
python train.py --data_root data --epochs 100 --batch_size 4
```

Outputs
- Samples are written to `samples/` and checkpoints to `checkpoints/`.

Notes
- The dataset loader expects each training image to be a single image with the input on the left and the target on the right (common pix2pix datasets).
- Models are simple U-Net generator and PatchGAN discriminator. Adjust hyperparameters for your GPU and dataset.
