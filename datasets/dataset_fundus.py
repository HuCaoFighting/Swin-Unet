import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy import ndimage


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=1, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if np.random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif np.random.random() > 0.5:
            image, label = random_rotate(image, label)
        image = torch.from_numpy(image.astype(
            np.float32)).permute(2, 0, 1)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample
    

class ValGenerator(object):
    def __init__(self, output_size=None):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1) / 255.0
        label = torch.from_numpy(label.astype(np.float32))
        
        sample = {'image': image, 'label': label.long()}
        return sample


class FundusDataset(Dataset):
    def __init__(self, base_dir, split, transform=None):
        self.transform = transform
        self.split = split
        self.image_dir = os.path.join(base_dir, split, 'images')
        self.mask_dir = os.path.join(base_dir, split, 'masks')
        txt_path = os.path.join(base_dir, split, f"{split}.txt")
        with open(txt_path, 'r', encoding='utf-8') as f:
            self.sample_list = [line.strip() for line in f.readlines() if line.strip()]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        img_name = self.sample_list[idx]
        image = np.array(Image.open(os.path.join(
            self.image_dir, img_name)).convert('RGB'))
        mask = np.array(Image.open(os.path.join(
            self.mask_dir, img_name)).convert('L'))
        mask = (mask > 128).astype(np.float32)

        sample = {'image': image, 'label': mask}
        if self.transform:
            sample = self.transform(sample)
            
        sample['case_name'] = img_name
        return sample
