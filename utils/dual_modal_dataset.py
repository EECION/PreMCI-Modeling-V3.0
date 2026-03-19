import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict


class CIRLDualModalDataset(Dataset):

    def __init__(self, data_root: str, split: str = 'train',
                 structure_transform=None, dynamics_transform=None,
                 image_size: int = 224, fold_idx: int = 0, total_folds: int = 8,
                 pairing_strategy: str = 'balanced', validation_mode: str = 'classification',
                 structure_dir: str = 'Structure', dynamics_dir: str = 'Dynamics'):
        self.data_root = Path(data_root)
        self.split = split
        self.structure_transform = structure_transform
        self.dynamics_transform = dynamics_transform
        self.image_size = image_size
        self.fold_idx = fold_idx
        self.total_folds = total_folds
        self.pairing_strategy = pairing_strategy
        self.validation_mode = validation_mode
        self.structure_dir = structure_dir
        self.dynamics_dir = dynamics_dir

        self.classes = self._get_all_classes()
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)

        if self.split == 'train':
            self.paired_data = self._load_paired_data()
        else:
            self.paired_data = []

        self.data_list = self._split_data_for_fold()

        if self.split in ['val', 'test'] and len(self.data_list) == 0:
            self.data_list = self._load_validation_data_directly()

        print(f"Loaded {len(self.data_list)} samples for {split} (fold {fold_idx})")

    def _get_all_classes(self) -> List[str]:
        classes = set()
        for data_dir in [self.data_root / self.structure_dir, self.data_root / self.dynamics_dir]:
            if data_dir.exists():
                for class_dir in data_dir.iterdir():
                    if class_dir.is_dir():
                        classes.add(class_dir.name)
        return sorted(list(classes))

    def _load_paired_data(self) -> List[Dict[str, Any]]:
        paired_data = []
        structure_path = self.data_root / self.structure_dir
        dynamics_path = self.data_root / self.dynamics_dir

        if not structure_path.exists() or not dynamics_path.exists():
            raise ValueError(f"Structure or Dynamics directory not found in {self.data_root}")

        for class_name in self.classes:
            structure_class_dir = structure_path / class_name
            dynamics_class_dir = dynamics_path / class_name

            if not structure_class_dir.exists() or not dynamics_class_dir.exists():
                continue

            structure_files = list(structure_class_dir.glob('*.jpg')) + list(structure_class_dir.glob('*.png'))
            dynamics_files = list(dynamics_class_dir.glob('*.jpg')) + list(dynamics_class_dir.glob('*.png'))

            if not structure_files or not dynamics_files:
                continue

            if self.pairing_strategy == 'balanced':
                min_samples = min(len(structure_files), len(dynamics_files))
                for i in range(min_samples):
                    paired_data.append({
                        'structure_path': str(structure_files[i % len(structure_files)]),
                        'dynamics_path': str(dynamics_files[i % len(dynamics_files)]),
                        'class_name': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })
                print(f"Class {class_name}: {min_samples} pairs")

            elif self.pairing_strategy == 'full':
                for sf in structure_files:
                    for df in dynamics_files:
                        paired_data.append({
                            'structure_path': str(sf),
                            'dynamics_path': str(df),
                            'class_name': class_name,
                            'class_idx': self.class_to_idx[class_name]
                        })

            else:
                max_pairs = 1000
                for i in range(min(len(structure_files), len(dynamics_files), max_pairs)):
                    paired_data.append({
                        'structure_path': str(structure_files[i % len(structure_files)]),
                        'dynamics_path': str(dynamics_files[i % len(dynamics_files)]),
                        'class_name': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })

        return paired_data

    def _split_data_for_fold(self) -> List[Dict[str, Any]]:
        if self.total_folds == 1:
            return self.paired_data

        class_data = defaultdict(list)
        for item in self.paired_data:
            class_data[item['class_name']].append(item)

        sorted_classes = sorted(class_data.keys())
        if len(sorted_classes) != 8:
            print(f"Warning: Expected 8 classes, found {len(sorted_classes)}")

        split_data = []

        if self.split == 'train':
            for i, class_name in enumerate(sorted_classes):
                if i != self.fold_idx:
                    split_data.extend(class_data[class_name])

        elif self.split in ['val', 'test']:
            if self.validation_mode == 'classification' and self.fold_idx < len(sorted_classes):
                test_class = sorted_classes[self.fold_idx]
                split_data.extend(class_data[test_class])
                print(f"Validation: class '{test_class}', {len(split_data)} samples")

        return split_data

    def _load_validation_data_directly(self) -> List[Dict[str, Any]]:
        if self.validation_mode != 'classification':
            return []
        if self.fold_idx >= len(self.classes):
            return []

        test_class = self.classes[self.fold_idx]
        structure_path = self.data_root / self.structure_dir
        dynamics_path = self.data_root / self.dynamics_dir
        structure_class_dir = structure_path / test_class
        dynamics_class_dir = dynamics_path / test_class

        data_list = []
        if structure_class_dir.exists() and dynamics_class_dir.exists():
            structure_files = list(structure_class_dir.glob('*.png')) + list(structure_class_dir.glob('*.jpg'))
            dynamics_files = list(dynamics_class_dir.glob('*.jpg')) + list(dynamics_class_dir.glob('*.png'))
            n = min(len(structure_files), len(dynamics_files))
            for i in range(n):
                data_list.append({
                    'structure_path': str(structure_files[i % len(structure_files)]),
                    'dynamics_path': str(dynamics_files[i % len(dynamics_files)]),
                    'class_name': test_class,
                    'class_idx': self.class_to_idx[test_class]
                })
        print(f"Validation loaded: {len(data_list)} samples")
        return data_list

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        item = self.data_list[idx]
        try:
            structure_image = Image.open(item['structure_path']).convert('RGB')
        except Exception as e:
            print(f"Failed to load Structure image: {item['structure_path']}, error: {e}")
            structure_image = Image.new('RGB', (self.image_size, self.image_size), (255, 255, 255))
        try:
            dynamics_image = Image.open(item['dynamics_path']).convert('RGB')
        except Exception as e:
            print(f"Failed to load Dynamics image: {item['dynamics_path']}, error: {e}")
            dynamics_image = Image.new('RGB', (self.image_size, self.image_size), (255, 255, 255))

        if self.structure_transform:
            structure_image = self.structure_transform(structure_image)
        if self.dynamics_transform:
            dynamics_image = self.dynamics_transform(dynamics_image)

        data_dict = {'structure': structure_image, 'dynamics': dynamics_image}
        targets = torch.tensor(item['class_idx'], dtype=torch.long)
        return data_dict, targets

    def get_class_distribution(self) -> Dict[str, int]:
        distribution = defaultdict(int)
        for item in self.data_list:
            distribution[item['class_name']] += 1
        return dict(distribution)

    def get_dataset_info(self) -> Dict[str, Any]:
        return {
            'num_classes': self.num_classes,
            'num_samples': len(self.data_list),
            'classes': self.classes,
            'split': self.split,
            'fold_idx': self.fold_idx,
            'total_folds': self.total_folds,
            'class_distribution': self.get_class_distribution()
        }
