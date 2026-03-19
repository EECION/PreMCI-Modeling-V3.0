# -*- coding: utf-8 -*-

import os
import json
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
import logging

class CheckpointManager:

    def __init__(self):
        self.logger = self._setup_logger()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger('CheckpointManager')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        return logger
    
    def save_checkpoint(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                       scheduler: Optional[Any], epoch: int, loss: float,
                       metrics: Dict[str, float], save_path: str,
                       config: Dict[str, Any] = None) -> bool:
        try:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            
            model_config = {}
            if hasattr(model, 'get_config'):
                model_config = model.get_config()
            elif hasattr(model, 'lambda_weights'):
                model_config = {
                    'lambda_weights': model.lambda_weights,
                    'tau': getattr(model, 'tau', 0.4),
                    'gamma': getattr(model, 'gamma', 256),
                    'backbone': getattr(model, 'backbone_name', 'resnet50'),
                    'num_classes': getattr(model, 'num_classes', 8),
                    'feature_dim': getattr(model, 'feature_dim', 512)
                }
            
            if isinstance(model, torch.nn.DataParallel):
                model_state_dict = model.module.state_dict()
                is_data_parallel = True
            else:
                model_state_dict = model.state_dict()
                is_data_parallel = False
                
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
                'metrics': metrics,
                'timestamp': datetime.now().isoformat(),
                'device': str(self.device),
                'model_config': model_config,  # Save model-specific configuration
                'is_data_parallel': is_data_parallel  # 记录是否使用了DataParallel
            }
            
            if scheduler is not None:
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
                
            if config is not None:
                checkpoint['config'] = config
                
            torch.save(checkpoint, save_path)
            
            config_path = save_path.replace('.pth', '_config.json')
            self._save_config_file({
                'config': config,
                'epoch': epoch,
                'metrics': metrics,
                'timestamp': checkpoint['timestamp']
            }, config_path)
            
            if model_config:
                model_config_path = save_path.replace('.pth', '_model_config.json')
                self._save_config_file(model_config, model_config_path)
            
            self.logger.info(f"Checkpoint saved: {save_path}")
            self.logger.info(f"Model configuration saved with loss weights: {model_config.get('lambda_weights', {})}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            return False
    
    def load_checkpoint(self, checkpoint_path: str, model: torch.nn.Module = None,
                       optimizer: torch.optim.Optimizer = None,
                       scheduler: Optional[Any] = None,
                       map_location: str = None) -> Dict[str, Any]:
        try:
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")
                
            if map_location is None:
                map_location = self.device
                
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
            
            if model is not None and 'model_state_dict' in checkpoint:
                if isinstance(model, torch.nn.DataParallel):
                    model.module.load_state_dict(checkpoint['model_state_dict'])
                else:
                    try:
                        model.load_state_dict(checkpoint['model_state_dict'])
                    except RuntimeError as e:
                        if "Missing key(s) in state_dict" in str(e) and "module." in str(e):
                            state_dict = checkpoint['model_state_dict']
                            new_state_dict = {}
                            for k, v in state_dict.items():
                                if k.startswith('module.'):
                                    new_state_dict[k[7:]] = v
                                else:
                                    new_state_dict[k] = v
                            model.load_state_dict(new_state_dict)
                        else:
                            raise e
                
            if model is not None and 'model_config' in checkpoint and checkpoint['model_config']:
                model_config = checkpoint['model_config']
                
                if 'lambda_weights' in model_config and hasattr(model, 'lambda_weights'):
                    model.lambda_weights.update(model_config['lambda_weights'])
                    self.logger.info(f"Restored model loss weights: {model.lambda_weights}")
                    
                if 'tau' in model_config and hasattr(model, 'tau'):
                    model.tau = model_config['tau']
                if 'gamma' in model_config and hasattr(model, 'gamma'):
                    model.gamma = model_config['gamma']
                
            if optimizer is not None and 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                
            if scheduler is not None and 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                
            self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
            
            return {
                'epoch': checkpoint.get('epoch', 0),
                'loss': checkpoint.get('loss', 0.0),
                'metrics': checkpoint.get('metrics', {}),
                'config': checkpoint.get('config', {}),
                'model_config': checkpoint.get('model_config', {}),
                'timestamp': checkpoint.get('timestamp', ''),
                'device': checkpoint.get('device', str(self.device))
            }
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            return {}
    
    def get_checkpoint_info(self, checkpoint_path: str) -> str:
        try:
            if not os.path.exists(checkpoint_path):
                return "File does not exist"
                
            file_stat = os.stat(checkpoint_path)
            file_size = file_stat.st_size / (1024 * 1024)  # MB
            modified_time = datetime.fromtimestamp(file_stat.st_mtime)
            
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                info_lines = [
                    f"File size: {file_size:.2f} MB",
                    f"Modified time: {modified_time.strftime('%Y-%m-%d %H:%M:%S')}",
                    f"Training epoch: {checkpoint.get('epoch', 'N/A')}",
                    f"Loss value: {checkpoint.get('loss', 'N/A'):.6f}" if isinstance(checkpoint.get('loss'), (int, float)) else f"Loss value: {checkpoint.get('loss', 'N/A')}",
                ]
                
                metrics = checkpoint.get('metrics', {})
                if metrics:
                    info_lines.append("Evaluation metrics:")
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            info_lines.append(f"  {key}: {value:.4f}")
                        else:
                            info_lines.append(f"  {key}: {value}")
                
                config = checkpoint.get('config', {})
                if config:
                    info_lines.extend([
                        "Configuration:",
                        f"  Backbone: {config.get('backbone', 'N/A')}",
                        f"  Test class: {config.get('test_class', 'N/A')}",
                        f"  Batch size: {config.get('batch_size', 'N/A')}",
                        f"  Learning rate: {config.get('lr', 'N/A')}"
                    ])
                
                return "\n".join(info_lines)
                
            except Exception as e:
                return f"Unable to read checkpoint content: {str(e)}"
                
        except Exception as e:
            return f"Failed to get file information: {str(e)}"
    
    def load_checkpoint_config(self, checkpoint_path: str) -> Dict[str, Any]:
        try:
            checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
            return checkpoint.get('config', {})
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint configuration: {e}")
            return {}
    
    def get_checkpoint_list(self, checkpoint_dir: str) -> List[Dict[str, Any]]:
        checkpoint_list = []
        checkpoint_dir = Path(checkpoint_dir)
        
        if not checkpoint_dir.exists():
            return checkpoint_list
            
        for checkpoint_file in checkpoint_dir.glob('*.pth'):
            try:
                file_stat = checkpoint_file.stat()
                
                checkpoint_info = {
                    'path': str(checkpoint_file),
                    'filename': checkpoint_file.name,
                    'size_mb': file_stat.st_size / (1024 * 1024),
                    'modified_time': datetime.fromtimestamp(file_stat.st_mtime).isoformat(),
                    'epoch': 0,
                    'loss': 0.0,
                    'metrics': {}
                }
                
                try:
                    checkpoint = torch.load(checkpoint_file, map_location=torch.device('cpu'))
                    checkpoint_info.update({
                        'epoch': checkpoint.get('epoch', 0),
                        'loss': checkpoint.get('loss', 0.0),
                        'metrics': checkpoint.get('metrics', {}),
                        'config': checkpoint.get('config', {})
                    })
                except Exception:
                    pass
                    
                checkpoint_list.append(checkpoint_info)
                
            except Exception as e:
                self.logger.warning(f"Failed to process checkpoint file {checkpoint_file}: {e}")
                
        checkpoint_list.sort(key=lambda x: x['modified_time'], reverse=True)
        return checkpoint_list
    
    def cleanup_checkpoints(self, checkpoint_dir: str, keep_last: int = 5,
                           keep_best: bool = True, metric_name: str = 'val_map') -> int:
        checkpoint_list = self.get_checkpoint_list(checkpoint_dir)
        
        if len(checkpoint_list) <= keep_last:
            return 0
            
        checkpoint_list.sort(key=lambda x: x['modified_time'], reverse=True)
        to_keep = set()
        
        for i in range(min(keep_last, len(checkpoint_list))):
            to_keep.add(checkpoint_list[i]['path'])
            
        if keep_best and metric_name:
            best_checkpoint = None
            best_metric = -1
            
            for checkpoint in checkpoint_list:
                metric_value = checkpoint['metrics'].get(metric_name, 0)
                if isinstance(metric_value, (int, float)) and metric_value > best_metric:
                    best_metric = metric_value
                    best_checkpoint = checkpoint
                    
            if best_checkpoint:
                to_keep.add(best_checkpoint['path'])
                
        deleted_count = 0
        for checkpoint in checkpoint_list:
            if checkpoint['path'] not in to_keep:
                try:
                    os.remove(checkpoint['path'])
                    config_path = checkpoint['path'].replace('.pth', '_config.json')
                    if os.path.exists(config_path):
                        os.remove(config_path)
                    deleted_count += 1
                    self.logger.info(f"Deleted checkpoint: {checkpoint['path']}")
                except Exception as e:
                    self.logger.error(f"Failed to delete checkpoint file: {e}")
                    
        return deleted_count
    
    def _save_config_file(self, config_data: Dict[str, Any], config_path: str):
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            self.logger.warning(f"Failed to save configuration file: {e}")


if __name__ == "__main__":
    manager = CheckpointManager()
    
    test_dir = "./checkpoints"
    if os.path.exists(test_dir):
        checkpoints = manager.get_checkpoint_list(test_dir)
        print(f"Found {len(checkpoints)} checkpoint files")
        
        for checkpoint in checkpoints[:3]:  # Show first 3
            print(f"File: {checkpoint['filename']}")
            print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.6f}")
            print("-" * 50)
    else:
        print(f"Test directory does not exist: {test_dir}")