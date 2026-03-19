#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
from collections import defaultdict

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

class CIRLDataset(Dataset):
    
    def __init__(self, data_root: str, split: str = 'train', 
                 modality: str = 'both', transform=None, 
                 class_names: List[str] = None, test_class: str = None,
                 use_leave_one_out: bool = True, image_size: int = 224,
                 use_fourier_aug: bool = False, tau: float = 0.4, 
                 fourier_prob: float = 0.5):
        
        self.data_root = Path(data_root)
        self.split = split
        self.modality = modality
        self.transform = transform
        self.class_names = class_names or []
        self.test_class = test_class
        self.use_leave_one_out = use_leave_one_out
        self.image_size = image_size
        self.use_fourier_aug = use_fourier_aug
        self.tau = tau
        self.fourier_prob = fourier_prob
        
        self.data_items = []
        self._load_data()
        
        if len(self.data_items) == 0:
            print(f"Warning: No data loaded for {split} split")
    
    def _load_data(self):
        
        if self.use_leave_one_out and self.test_class:
            self._load_leave_one_out_data()
        else:
            self._load_standard_data()
        
        print(f"Loaded {len(self.data_items)} items for {self.split} split")
    
    def _load_leave_one_out_data(self):
        dynamics_dir = self.data_root / 'Dynamics'
        structure_dir = self.data_root / 'Structure'
        if not dynamics_dir.exists() or not structure_dir.exists():
            print(f"Structure or Dynamics directory not found in {self.data_root}")
            return
        all_classes = [d.name for d in dynamics_dir.iterdir() if d.is_dir()]
        if self.test_class not in all_classes:
            print(f"Test class {self.test_class} not found in available classes: {all_classes}")
            return
        if self.split == 'train':
            train_classes = [cls for cls in all_classes if cls != self.test_class]
            for class_name in train_classes:
                self._load_class_data(class_name, dynamics_dir, structure_dir)
        else:
            self._load_class_data(self.test_class, dynamics_dir, structure_dir)
    
    def _load_standard_data(self):
        
        data_dir = self.data_root / self.split
        if data_dir.exists():
            for class_dir in data_dir.iterdir():
                if class_dir.is_dir():
                    self._load_class_files(class_dir.name, class_dir)
    
    def _load_class_data(self, class_name: str, dynamics_dir: Path, structure_dir: Path):
        dynamics_class_dir = dynamics_dir / class_name
        structure_class_dir = structure_dir / class_name
        if dynamics_class_dir.exists():
            for img_file in dynamics_class_dir.iterdir():
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.data_items.append({
                        'path': str(img_file),
                        'class_name': class_name,
                        'modality': 'dynamics'
                    })
        if structure_class_dir.exists():
            for img_file in structure_class_dir.iterdir():
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.data_items.append({
                        'path': str(img_file),
                        'class_name': class_name,
                        'modality': 'structure'
                    })
    
    def _load_class_files(self, class_name: str, class_dir: Path):
        
        for img_file in class_dir.iterdir():
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                self.data_items.append({
                    'path': str(img_file),
                    'class_name': class_name,
                    'modality': 'image'
                })
    
    def __len__(self) -> int:
        return len(self.data_items)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        
        item = self.data_items[idx]
        
        try:
            image = Image.open(item['path']).convert('RGB')
        except Exception as e:
            print(f"Error loading image {item['path']}: {e}")
            image = Image.new('RGB', (224, 224), (255, 255, 255))
        
        if self.transform:
            image = self.transform(image)
        
        if self.use_fourier_aug and random.random() < self.fourier_prob:
            image = self._apply_fourier_augmentation(image)
        
        class_idx = self.class_names.index(item['class_name']) if item['class_name'] in self.class_names else 0
        
        return image, class_idx
    
    def _apply_fourier_augmentation(self, image: torch.Tensor) -> torch.Tensor:
        
        if len(image.shape) != 3 or image.shape[0] != 3:
            return image
            
        try:
            fft_img = torch.fft.fft2(image, dim=(-2, -1))
            amplitude = torch.abs(fft_img)
            phase = torch.angle(fft_img)
            
            noise_amplitude = torch.randn_like(amplitude) * self.tau * amplitude.std()
            augmented_amplitude = amplitude + noise_amplitude
            
            augmented_fft = augmented_amplitude * torch.exp(1j * phase)
            augmented_img = torch.fft.ifft2(augmented_fft, dim=(-2, -1)).real
            
            return torch.clamp(augmented_img, 0, 1)
        except Exception as e:
            print(f"Fourier augmentation failed: {e}")
            return image
    
    def get_class_distribution(self) -> Dict[str, int]:
        
        distribution = defaultdict(int)
        for item in self.data_items:
            distribution[item['class_name']] += 1
        return dict(distribution)

class DataTransforms:
    
    @staticmethod
    def get_train_transforms(image_size: int = 224, 
                           horizontal_flip: bool = True,
                           rotation_degrees: int = 10,
                           color_jitter: bool = True) -> transforms.Compose:
        
        transform_list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ]
        
        if horizontal_flip:
            transform_list.insert(-2, transforms.RandomHorizontalFlip())
        
        if rotation_degrees > 0:
            transform_list.insert(-2, transforms.RandomRotation(rotation_degrees))
        
        if color_jitter:
            transform_list.insert(-2, transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ))
        
        return transforms.Compose(transform_list)
    
    @staticmethod
    def get_val_transforms(image_size: int = 224) -> transforms.Compose:
        
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    @staticmethod
    def get_test_transforms(image_size: int = 224) -> transforms.Compose:
        
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

class DataUtils:
    
    @staticmethod
    def get_data_transforms(split: str = 'train', 
                          image_size: int = 224,
                          modality: str = 'image') -> transforms.Compose:
        
        if split == 'train':
            return DataTransforms.get_train_transforms(image_size)
        elif split == 'val':
            return DataTransforms.get_val_transforms(image_size)
        else:
            return DataTransforms.get_test_transforms(image_size)
    
    @staticmethod
    def create_data_loader(dataset: Dataset, 
                          batch_size: int = 32,
                          shuffle: bool = True,
                          num_workers: int = 4,
                          pin_memory: bool = True) -> DataLoader:
        
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

def load_datasets(data_root: str) -> Dict[str, Dataset]:
    
    datasets = {
        'train': CIRLDataset(
            data_root=data_root,
            split='train',
            transform=DataTransforms.get_train_transforms()
        ),
        'val': CIRLDataset(
            data_root=data_root,
            split='val',
            transform=DataTransforms.get_val_transforms()
        ),
        'test': CIRLDataset(
            data_root=data_root,
            split='test',
            transform=DataTransforms.get_test_transforms()
        )
    }
    
    return datasets

def get_dataset_statistics(data_root: str) -> Dict[str, Any]:
    
    temp_dataset = CIRLDataset(
        data_root=data_root,
        split='train',
        transform=None
    )
    
    class_distribution = temp_dataset.get_class_distribution()
    
    return {
        'num_classes': len(class_distribution),
        'num_samples': len(temp_dataset),
        'class_distribution': class_distribution
    }

def create_leave_one_out_datasets(data_root: str, test_class: str, 
                                image_size: int = 224, 
                                config: dict = None) -> Dict[str, Dataset]:
    
    datasets = {}
    
    all_classes = []
    dynamics_dir = Path(data_root) / 'Dynamics'
    if dynamics_dir.exists():
        all_classes = [d.name for d in dynamics_dir.iterdir() if d.is_dir()]
    
    train_dataset = CIRLDataset(
        data_root=data_root,
        split='train',
        test_class=test_class,
        use_leave_one_out=True,
        class_names=all_classes,
        transform=DataTransforms.get_train_transforms(image_size),
        image_size=image_size
    )
    
    val_dataset = CIRLDataset(
        data_root=data_root,
        split='val',
        test_class=test_class,
        use_leave_one_out=True,
        class_names=all_classes,
        transform=DataTransforms.get_val_transforms(image_size),
        image_size=image_size
    )
    
    datasets['train'] = train_dataset
    datasets['val'] = val_dataset
    
    return datasets

if __name__ == "__main__":
    pass