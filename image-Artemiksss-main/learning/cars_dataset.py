import csv
import os
from PIL import Image

from torch.utils.data import Dataset


class CarsDataset(Dataset):
    def __init__(self, csv_file, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []

        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_name = row['Image']
                label = row['Label']
                self.samples.append((img_name, label))

        self.classes = sorted(list(set([s[1] for s in self.samples])))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, label = self.samples[idx]
        img_path = os.path.join(self.data_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.class_to_idx[label]
