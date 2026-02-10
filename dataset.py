import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class PairedImageDataset(Dataset):
    """Loads images where input and target are concatenated side-by-side (left|right)."""
    def __init__(self, root, mode='train', transform=None, image_size=256):
        if mode:
            self.root = os.path.join(root, mode)
        else:
            self.root = root
        self.files = sorted([os.path.join(self.root, f) for f in os.listdir(self.root) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.transform = transform
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size * 2)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        img = Image.open(img_path).convert('RGB')
        # expecting concatenated image: left is input A, right is target B
        w, h = img.size
        w2 = int(w / 2)
        img_A = img.crop((0, 0, w2, h))
        img_B = img.crop((w2, 0, w, h))
        # apply same transform separately; transform resizes combined so we already resized to (H, 2W)
        # but to keep API simple, use transform on concatenation then split
        concatenated = Image.new('RGB', (w2 * 2, h))
        concatenated.paste(img_A, (0, 0))
        concatenated.paste(img_B, (w2, 0))
        tensor = self.transform(concatenated)
        c, H, W = tensor.shape
        mid = int(W / 2)
        A = tensor[:, :, :mid]
        B = tensor[:, :, mid:]
        return A, B
