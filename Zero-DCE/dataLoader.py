import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import numpy as np

class LowLightLoader(Dataset):
  def __init__(self, images_path, size=256):
    self.size = size
    self.images_path = Path(images_path)
    self.files = sorted([
      f for f in self.images_path.iterdir()
      if f.is_file() and not f.name.startswith('.')
    ])
    if not self.files:
      raise RuntimeError(f'No input file found in {images_path}, make sure you put your images there')

    print(f'Created dataset with {len(self.files)} examples (lazy loading)')

  def __len__(self):
    return len(self.files)

  def __getitem__(self, idx):
    file_path = self.files[idx]
    with Image.open(file_path) as img:
      img = img.convert('RGB').resize((self.size, self.size), Image.BILINEAR)
      arr = np.asarray(img, dtype=np.uint8).transpose((2, 0, 1))
    return torch.from_numpy(arr.copy()).float().div_(255.0)