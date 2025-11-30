from dataset.transform import *
import os
import random
import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from einops import repeat
import math
from copy import deepcopy

def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label

def unlabel_random_rot_flip(image, aug_image, ignore_mask, cutmix_box):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    aug_image = np.rot90(aug_image, k)
    ignore_mask = np.rot90(ignore_mask, k)
    cutmix_box =  np.rot90(cutmix_box, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    aug_image = np.flip(aug_image, axis=axis).copy()
    ignore_mask = np.flip(ignore_mask, axis=axis).copy()
    cutmix_box = np.flip(cutmix_box, axis=axis).copy()
    return image, aug_image, ignore_mask, cutmix_box


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label

def unlabel_random_rotate(image):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    return image


class RandomGenerator(object):
    def __init__(self, output_size, low_res):
        self.output_size = output_size
        self.low_res = low_res

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() >= 0.5:
            image, label = random_rotate(image, label)
        elif random.random() < 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.low_res[0] / x, self.low_res[1] / y), order=0)
        label_h, label_w = label.shape
        low_res_label = zoom(label, (self.output_size[0] / label_h, self.output_size[1] / label_w), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        image = repeat(image, 'c h w -> (repeat c) h w', repeat=3)
        low_res_label = torch.from_numpy(low_res_label.astype(np.float32))
        sample = {'image': image, 'label': low_res_label.long()}
        return sample


class UnlabelRandomGenerator(object):
    def __init__(self, output_size, low_res):
        self.output_size = output_size
        self.low_res = low_res

    def __call__(self, sample):
        image = sample['image']

        if random.random() >= 0.5:
            image = unlabel_random_rotate(image)
        elif random.random() < 0.5:
            image = unlabel_random_rotate(image)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        image = repeat(image, 'c h w -> (repeat c) h w', repeat=3)
        sample = {'image': image}
        return sample

class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, size=None, nsample=None, transform=None):
        self.transform = transform
        self.size = size
        self.split = split
        self.data_dir = base_dir

        if split == 'labeled' or split == 'unlabeled' or split == 'val' or split == 'test':
            with open(list_dir, 'r') as f:
                self.sample_list = f.readlines()
                random.shuffle(self.sample_list)
            if split == 'labeled' and nsample is not None:
                self.sample_list *= math.ceil(nsample / (len(self.sample_list)))
                random.shuffle(self.sample_list)
                self.sample_list = self.sample_list[:nsample]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "labeled":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            data = np.load(data_path)
            image, mask = data['image'], data['label']
            sample = {'image': image, 'label': mask}


        elif self.split == "unlabeled":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name + '.npz')
            data = np.load(data_path)
            image = data['image']
            sample = {'image': image}

        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, mask = data['image'][:], data['label'][:]
            sample = {'image': image, 'label': mask}

        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample
