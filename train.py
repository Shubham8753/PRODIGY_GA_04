import os
import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset import PairedImageDataset
from models import GeneratorUNet, Discriminator, weights_init
from utils import save_sample


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    dataset = PairedImageDataset(args.data_root, mode='train', image_size=args.img_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    G = GeneratorUNet().to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    criterion_GAN = nn.BCEWithLogitsLoss().to(device)
    criterion_L1 = nn.L1Loss().to(device)

    optimizer_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    real_label = 1.0
    fake_label = 0.0

    for epoch in range(args.epochs):
        epoch_start = time.time()
        for i, (A, B) in enumerate(dataloader):
            A = A.to(device)
            B = B.to(device)

            # Train Discriminator
            optimizer_D.zero_grad()
            pred_real = D(A, B)
            valid = torch.full_like(pred_real, real_label, device=device)
            loss_D_real = criterion_GAN(pred_real, valid)

            fake_B = G(A)
            pred_fake = D(A, fake_B.detach())
            fake = torch.full_like(pred_fake, fake_label, device=device)
            loss_D_fake = criterion_GAN(pred_fake, fake)

            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            optimizer_D.step()

            # Train Generator
            optimizer_G.zero_grad()
            pred_fake_for_G = D(A, fake_B)
            loss_GAN = criterion_GAN(pred_fake_for_G, valid)
            loss_L1 = criterion_L1(fake_B, B) * args.lambda_l1
            loss_G = loss_GAN + loss_L1
            loss_G.backward()
            optimizer_G.step()

            if i % args.log_interval == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {loss_D.item():.4f} Loss_G: {loss_G.item():.4f} L1: {loss_L1.item():.4f}")

            if i % args.sample_interval == 0:
                sample_path = os.path.join(args.sample_dir, f"epoch{epoch+1:03d}_batch{i:04d}.png")
                save_sample(A.cpu(), B.cpu(), fake_B.cpu(), sample_path, nrow=A.size(0))

        print(f"Epoch {epoch+1} finished in {time.time()-epoch_start:.1f}s")
        # save checkpoint
        torch.save({'G_state': G.state_dict(), 'D_state': D.state_dict()}, os.path.join(args.checkpoint_dir, f'ckpt_epoch_{epoch+1}.pth'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data', help='root directory for images (expects train/ subfolder)')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--lambda_l1', type=float, default=100.0)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--sample_dir', type=str, default='samples')
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--sample_interval', type=int, default=100)
    parser.add_argument('--no_cuda', action='store_true')
    args = parser.parse_args()
    train(args)
