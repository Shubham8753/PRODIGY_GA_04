import os
import torch
import torchvision.utils as vutils


def denormalize(tensor):
    return (tensor + 1) / 2


def save_sample(input_tensor, target_tensor, generated_tensor, out_path, nrow=3):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # concatenate inputs, targets, outputs horizontally per example
    inp = denormalize(input_tensor)
    tgt = denormalize(target_tensor)
    gen = denormalize(generated_tensor)
    # stack as grid: [A, B, G]
    combined = torch.cat([inp, tgt, gen], 0)
    vutils.save_image(combined, out_path, nrow=nrow)
