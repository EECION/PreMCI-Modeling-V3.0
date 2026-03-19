#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, asdict, field
import logging
from datetime import datetime
from .premci_classes import get_class_names

@dataclass
class ModelConfig:
    backbone: str = 'resnet50'
    feature_dim: int = 512
    num_classes: int = 8
    pretrained: bool = True
    dropout_rate: float = 0.1
    cgie_enabled: bool = True
    cgie_alpha: float = 0.1
    cgie_beta: float = 0.1
    pooling_type: str = 'avg'
    normalize_features: bool = True

@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-4
    weight_decay: float = 5e-4
    momentum: float = 0.9
    optimizer: str = 'AdamW'
    scheduler: str = 'CosineAnnealingLR'
    scheduler_params: Dict[str, Any] = field(default_factory=lambda: {
        'step_size': 20, 'gamma': 0.1, 'eta_min': 0, 'factor': 0.1, 'patience': 10
    })
    lambda_in: float = 1.0
    lambda_cross: float = 1.0
    lambda_causal: float = 1.0
    lambda_fourier: float = 1.0
    lambda_semantic: float = 1.0
    use_fourier_aug: bool = True
    tau: float = 0.4
    fourier_prob: float = 0.5
    early_stopping: bool = True
    patience: int = 20
    save_interval: int = 10
    val_interval: int = 1
    grad_clip: float = 1.0
    accumulate_grad_batches: int = 1

@dataclass
class DataConfig:
    data_root: str = ''
    image_size: int = 224
    num_workers: int = 4
    pin_memory: bool = True
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    use_leave_one_out: bool = True
    test_class: str = 'Normal Control'
    class_names: List[str] = field(default_factory=get_class_names)
    horizontal_flip: bool = True
    rotation_degrees: int = 10
    color_jitter: bool = True

@dataclass
class ExperimentConfig:
    name: str = ''
    description: str = ''
    output_dir: str = ''
    seed: int = 42
    device: str = 'auto'
    log_level: str = 'INFO'
    log_interval: int = 10
    save_plots: bool = True
    plot_interval: int = 10
    ablation_study: bool = False
    ablation_components: List[str] = field(default_factory=list)
    
@dataclass
class CIRLConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    version: str = '1.0.0'
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
class ConfigManager:
    """
    Configuration Manager
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
    def create_default_config(self) -> CIRLConfig:
        return CIRLConfig()
    
    def get_default_config(self) -> CIRLConfig:
        return self.create_default_config()
        
    def load_config(self, config_path: str) -> CIRLConfig:
        """
        Load configuration file
        
        Args:
            config_path: Configuration file path
            
        Returns:
            Configuration object
        """
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
            
        try:
            if config_path.suffix.lower() == '.json':
                with open(config_path, 'r', encoding='utf-8') as f:
                    config_dict = json.load(f)
            elif config_path.suffix.lower() in ['.yaml', '.yml']:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config_dict = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
                
            config = self._dict_to_config(config_dict)
            
            config.updated_at = datetime.now().isoformat()
            
            self.logger.info(f"Successfully loaded configuration file: {config_path}")
            return config
            
        except Exception as e:
            self.logger.error(f"Failed to load configuration file: {e}")
            raise
            
    def save_config(self, config: CIRLConfig, config_path: str, format: str = 'json'):
        """
        Save configuration file
        
        Args:
            config: Configuration object
            config_path: Save path
            format: Save format ('json', 'yaml')
        """
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        config.updated_at = datetime.now().isoformat()
        
        config_dict = asdict(config)
        
        try:
            if format.lower() == 'json':
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config_dict, f, indent=2, ensure_ascii=False)
            elif format.lower() in ['yaml', 'yml']:
                with open(config_path, 'w', encoding='utf-8') as f:
                    yaml.dump(config_dict, f, default_flow_style=False, 
                             allow_unicode=True, indent=2)
            else:
                raise ValueError(f"Unsupported save format: {format}")
                
            self.logger.info(f"Configuration saved to: {config_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save configuration file: {e}")
            raise
            
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> CIRLConfig:
        """
        Convert dictionary to configuration object
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            Configuration object
        """
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))
        
        config = CIRLConfig(
            model=model_config,
            training=training_config,
            data=data_config,
            experiment=experiment_config
        )
        
        if 'version' in config_dict:
            config.version = config_dict['version']
        if 'created_at' in config_dict:
            config.created_at = config_dict['created_at']
        if 'updated_at' in config_dict:
            config.updated_at = config_dict['updated_at']
            
        return config
        
    def validate_config(self, config: CIRLConfig) -> Dict[str, List[str]]:
        """
        Validate configuration validity
        
        Args:
            config: Configuration object
            
        Returns:
            Validation result dictionary {'errors': [...], 'warnings': [...]}
        """
        errors = []
        warnings = []
        
        if config.model.feature_dim <= 0:
            errors.append("Feature dimension must be greater than 0")
            
        if config.model.num_classes <= 0:
            errors.append("Number of classes must be greater than 0")
            
        if not 0 <= config.model.dropout_rate <= 1:
            errors.append("Dropout rate must be between 0-1")
            
        if config.training.epochs <= 0:
            errors.append("Number of epochs must be greater than 0")
            
        if config.training.batch_size <= 0:
            errors.append("Batch size must be greater than 0")
            
        if config.training.learning_rate <= 0:
            errors.append("Learning rate must be greater than 0")
            
        loss_weights = [
            config.training.lambda_in,
            config.training.lambda_cross,
            config.training.lambda_causal,
            config.training.lambda_fourier,
            config.training.lambda_semantic
        ]
        
        if all(w == 0 for w in loss_weights):
            errors.append("At least one loss function must be enabled")
            
        if any(w < 0 for w in loss_weights):
            errors.append("Loss weights cannot be negative")
            
        if config.data.data_root and not Path(config.data.data_root).exists():
            warnings.append(f"Data root directory does not exist: {config.data.data_root}")
            
        if config.data.image_size <= 0:
            errors.append("Image size must be greater than 0")
            
        if config.data.num_workers < 0:
            errors.append("Number of workers cannot be negative")
            
        total_split = config.data.train_split + config.data.val_split + config.data.test_split
        if abs(total_split - 1.0) > 1e-6:
            warnings.append(f"Data split ratios do not sum to 1.0: {total_split}")
            
        if not config.experiment.name:
            warnings.append("Recommend setting experiment name")
            
        if config.experiment.output_dir and not Path(config.experiment.output_dir).parent.exists():
            warnings.append(f"Parent directory of output directory does not exist: {config.experiment.output_dir}")
            
        return {'errors': errors, 'warnings': warnings}
        
    def create_experiment_config(self, base_config: CIRLConfig, 
                               experiment_name: str,
                               test_class: str = None,
                               ablation_components: List[str] = None) -> CIRLConfig:
        """
        Create experiment configuration
        
        Args:
            base_config: Base configuration
            experiment_name: Experiment name
            test_class: Test class (leave-one-out)
            ablation_components: Ablation study components
            
        Returns:
            Experiment configuration
        """
        import copy
        exp_config = copy.deepcopy(base_config)
        
        exp_config.experiment.name = experiment_name
        exp_config.experiment.description = f"CIRL Experiment: {experiment_name}"
        
        if not exp_config.experiment.output_dir:
            exp_config.experiment.output_dir = f"./experiments/{experiment_name}"
            
        if test_class:
            exp_config.data.test_class = test_class
            exp_config.data.use_leave_one_out = True
            
        if ablation_components:
            exp_config.experiment.ablation_study = True
            exp_config.experiment.ablation_components = ablation_components
            
            if 'cgie' in ablation_components:
                exp_config.model.cgie_enabled = False
                exp_config.training.lambda_causal = 0.0
                
            if 'fourier' in ablation_components:
                exp_config.training.use_fourier_aug = False
                exp_config.training.lambda_fourier = 0.0
                
            if 'cross_modal' in ablation_components:
                exp_config.training.lambda_cross = 0.0
                
            if 'semantic' in ablation_components:
                exp_config.training.lambda_semantic = 0.0
                
        exp_config.created_at = datetime.now().isoformat()
        exp_config.updated_at = datetime.now().isoformat()
        
        return exp_config
        
    def get_config_summary(self, config: CIRLConfig) -> str:
        """
        Get configuration summary
        
        Args:
            config: Configuration object
            
        Returns:
            Configuration summary string
        """
        summary = f"""
Configuration Summary:
========================================
Experiment Name: {config.experiment.name}
Experiment Description: {config.experiment.description}

Model Configuration:
- Backbone: {config.model.backbone}
- Feature Dimension: {config.model.feature_dim}
- Number of Classes: {config.model.num_classes}
- CGIE Module: {'Enabled' if config.model.cgie_enabled else 'Disabled'}

Training Configuration:
- Epochs: {config.training.epochs}
- Batch Size: {config.training.batch_size}
- Learning Rate: {config.training.learning_rate}
- Optimizer: {config.training.optimizer}
- Scheduler: {config.training.scheduler}

Loss Weights:
- Intra-modal Loss: {config.training.lambda_in}
- Cross-modal Loss: {config.training.lambda_cross}
- Causal Loss: {config.training.lambda_causal}
- Fourier Loss: {config.training.lambda_fourier}
- Semantic Loss: {config.training.lambda_semantic}

Data Configuration:
- Data Root: {config.data.data_root}
- Image Size: {config.data.image_size}
- Leave-one-out: {'Enabled' if config.data.use_leave_one_out else 'Disabled'}
- Test Class: {config.data.test_class}

Experiment Configuration:
- Output Directory: {config.experiment.output_dir}
- Random Seed: {config.experiment.seed}
- Device: {config.experiment.device}
- Ablation Study: {'Enabled' if config.experiment.ablation_study else 'Disabled'}

Created At: {config.created_at}
Updated At: {config.updated_at}
========================================
        """
        return summary.strip()
        
class ConfigTemplates:
    """
    Configuration Templates
    """
    
    @staticmethod
    def get_quick_test_config() -> CIRLConfig:
        config = CIRLConfig()
        config.training.epochs = 10
        config.training.batch_size = 32           # Reduced for quick test but maintain reasonable size
        config.training.save_interval = 5
        config.training.val_interval = 2
        config.experiment.name = "quick_test"
        config.experiment.description = "Quick test configuration"
        return config
        
    @staticmethod
    def get_full_training_config() -> CIRLConfig:
        config = CIRLConfig()
        config.training.epochs = 200
        config.training.batch_size = 128          # Paper requirement: batch size = 128
        config.training.learning_rate = 1e-4      # Paper requirement: initial learning rate = 1e-4
        config.training.early_stopping = True
        config.training.patience = 30
        config.experiment.name = "full_training"
        config.experiment.description = "Full training configuration"
        return config
        
    @staticmethod
    def get_ablation_config() -> CIRLConfig:
        config = CIRLConfig()
        config.experiment.ablation_study = True
        config.experiment.ablation_components = ['cgie', 'fourier']
        config.experiment.name = "ablation_study"
        config.experiment.description = "Ablation study configuration"
        return config
        
if __name__ == "__main__":
    config_manager = ConfigManager()
    
    config = config_manager.create_default_config()
    config.experiment.name = "test_experiment"
    config.data.data_root = "./data"
    
    validation_result = config_manager.validate_config(config)
    print("Validation result:")
    print(f"Errors: {validation_result['errors']}")
    print(f"Warnings: {validation_result['warnings']}")
    
    config_manager.save_config(config, "./test_config.json")
    
    loaded_config = config_manager.load_config("./test_config.json")
    
    print("\n" + config_manager.get_config_summary(loaded_config))
    
    quick_config = ConfigTemplates.get_quick_test_config()
    print(f"\nQuick test configuration: {quick_config.experiment.name}")