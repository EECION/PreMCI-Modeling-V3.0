# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import random
from PIL import Image
import numpy as np


class DualModalTransform:

    def __init__(self, structure_transform, dynamics_transform, shared_geometric=True):
        self.structure_transform = structure_transform
        self.dynamics_transform = dynamics_transform
        self.shared_geometric = shared_geometric

    def __call__(self, structure_img, dynamics_img):
        if self.shared_geometric:
            seed = random.randint(0, 2**32 - 1)
            random.seed(seed)
            torch.manual_seed(seed)
            structure_transformed = self.structure_transform(structure_img)
            random.seed(seed)
            torch.manual_seed(seed)
            dynamics_transformed = self.dynamics_transform(dynamics_img)
        else:
            structure_transformed = self.structure_transform(structure_img)
            dynamics_transformed = self.dynamics_transform(dynamics_img)
        return structure_transformed, dynamics_transformed


class RandomHorizontalFlipDual:

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, structure_img, dynamics_img):
        if random.random() < self.p:
            structure_img = F.hflip(structure_img)
            dynamics_img = F.hflip(dynamics_img)
        return structure_img, dynamics_img


class RandomRotationDual:

    def __init__(self, degrees):
        self.degrees = degrees

    def __call__(self, structure_img, dynamics_img):
        angle = random.uniform(-self.degrees, self.degrees)
        structure_img = F.rotate(structure_img, angle)
        dynamics_img = F.rotate(dynamics_img, angle)
        return structure_img, dynamics_img


def get_transforms(train=True, image_size=224, modality='dynamics'):
    if train:
        if modality == 'structure':
            transform_list = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
                transforms.ColorJitter(brightness=0.1, contrast=0.3, saturation=0.1, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]
        else:
            transform_list = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]
    else:
        transform_list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
    return transforms.Compose(transform_list)
