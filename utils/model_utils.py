#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIRL Trainer Model Utilities
Provides model loading, saving, evaluation and other functions
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import OrderedDict
import time
from datetime import datetime
import urllib.request
import urllib.error

class ModelUtils:
    """
    Model Utilities Class
    Provides various model-related functions
    """
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
            
            
    def save_model_only(self, model: nn.Module, save_path: str,
                       model_config: Dict[str, Any] = None) -> bool:
        """
        Save only model weights
        
        Args:
            model: Model
            save_path: Save path
            model_config: Model configuration
            
        Returns:
            Whether save was successful
        """
        try:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            
            torch.save(model.state_dict(), save_path)
            
            if model_config is not None:
                config_path = save_path.replace('.pth', '_config.json')
                self._save_config(model_config, config_path)
                
            return True
            
        except Exception as e:
            print(f"Failed to save model: {e}")
            return False
            
    def load_model_weights(self, model: nn.Module, weights_path: str,
                          strict: bool = True, map_location: Optional[Union[str, torch.device]] = None) -> bool:
        """
        Load model weights
        
        Args:
            model: Model
            weights_path: Weights path
            strict: Whether to strictly match
            map_location: Device mapping
            
        Returns:
            Whether loading was successful
        """
        try:
            if map_location is None:
                map_location = self.device
                
            state_dict = torch.load(weights_path, map_location=map_location)
            
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
                
            model.load_state_dict(state_dict, strict=strict)
            
            return True
            
        except Exception as e:
            print(f"Failed to load model weights: {e}")
            return False
    
    def download_pretrained_weights(self, backbone: str, weights_dir: str = "weights") -> str:
        """
        Download pretrained weights
        
        Args:
            backbone: Backbone network name
            weights_dir: Weights save directory
            
        Returns:
            Weights file path
        """
        os.makedirs(weights_dir, exist_ok=True)
        
        pretrained_urls = {
            "ResNet50-64": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
            "ResNet50-512": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
            "ViT-B-768": "https://download.pytorch.org/models/vit_b_16-c867db91.pth",
            "Swin-T-768": "https://download.pytorch.org/models/swin_t-704ceda3.pth"
        }
        
        if backbone not in pretrained_urls:
            raise ValueError(f"Unsupported backbone network: {backbone}")
            
        url = pretrained_urls[backbone]
        filename = f"{backbone.lower().replace('-', '_')}_imagenet.pth"
        filepath = os.path.join(weights_dir, filename)
        
        if os.path.exists(filepath):
            print(f"Pretrained weights already exist: {filepath}")
            return filepath
            
        try:
            print(f"Downloading pretrained weights: {backbone}...")
            urllib.request.urlretrieve(url, filepath)
            print(f"Download completed: {filepath}")
            return filepath
            
        except urllib.error.URLError as e:
            print(f"Failed to download pretrained weights: {e}")
            raise
    
    def load_pretrained_weights(self, model: nn.Module, backbone: str, 
                               weights_path: str = None, weights_dir: str = "weights") -> bool:
        """
        Load pretrained weights to model
        
        Args:
            model: Model
            backbone: Backbone network name
            weights_path: Specified weights path (optional)
            weights_dir: Weights directory
            
        Returns:
            Whether loading was successful
        """
        try:
            if not weights_path:
                weights_path = self.download_pretrained_weights(backbone, weights_dir)
            
            if not os.path.exists(weights_path):
                print(f"Weights file does not exist: {weights_path}")
                return False
                
            pretrained_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
            
            model_dict = model.state_dict()
            
            filtered_dict = {}
            for k, v in pretrained_dict.items():
                if k in model_dict and model_dict[k].shape == v.shape:
                    filtered_dict[k] = v
                elif k.startswith('layer'):
                    try:
                        layer_part = k.split('.')
                        layer_num = int(layer_part[0][5:])  # 从 'layer1' 提取 1

                        layer_mapping = {
                            1: 4,   # layer1 -> backbone.4
                            2: 5,   # layer2 -> backbone.5
                            3: 6,   # layer3 -> backbone.6
                            4: 7,   # layer4 -> backbone.7
                        }

                        if layer_num in layer_mapping:
                            backbone_start = layer_mapping[layer_num]
                            if len(layer_part) >= 3:
                                remaining_parts = '.'.join(layer_part[1:])
                                backbone_key = f'backbone.{backbone_start}.{remaining_parts}'
                            else:
                                backbone_key = f'backbone.{backbone_start}'

                            cirl_key = f'backbone_sketch.{backbone_key}'
                            if ciim_key in model_dict and model_dict[ciim_key].shape == v.shape:
                                filtered_dict[ciim_key] = v
                                print(f"✅ 映射成功: {k} -> {ciim_key}")
                            else:
                                print(f"⚠️ 形状不匹配: {k} -> {ciim_key}")
                        else:
                            print(f"❓ 未知层: {k}")
                    except (ValueError, IndexError) as e:
                        print(f"❌ 解析层键失败 {k}: {e}")
                elif k == 'conv1.weight':
                    ciim_key = 'backbone_sketch.backbone.0.weight'
                    if ciim_key in model_dict and model_dict[ciim_key].shape == v.shape:
                        filtered_dict[ciim_key] = v
                        print(f"✅ 映射成功: conv1.weight -> {ciim_key}")
                    else:
                        print(f"⚠️ conv1.weight 形状不匹配")
                elif k.startswith('bn1.'):
                    bn_part = k.split('.')[1]  # weight, bias, running_mean, running_var
                    ciim_key = f'backbone_sketch.backbone.1.{bn_part}'
                    if ciim_key in model_dict and model_dict[ciim_key].shape == v.shape:
                        filtered_dict[ciim_key] = v
                        print(f"✅ 映射成功: {k} -> {ciim_key}")
                    else:
                        print(f"⚠️ bn1 参数不匹配: {k}")
                elif k in ['fc.weight', 'fc.bias']:
                    print(f"ℹ️ 跳过全连接层: {k} (CIRL使用自定义分类器)")
                else:
                    print(f"Skipping unmatched weights: {k}")
            
            model_dict.update(filtered_dict)
            model.load_state_dict(model_dict)
            
            print(f"✅ 预训练权重加载成功: {len(filtered_dict)}/{len(model_dict)} 层匹配")
            return True
            
        except Exception as e:
            print(f"❌ 预训练权重加载失败: {e}")
            return False
            
    def get_model_info(self, model: nn.Module) -> Dict[str, Any]:
        """
        Get model information
        
        Args:
            model: Model
            
        Returns:
            Model information dictionary
        """
        info = {
            'model_name': model.__class__.__name__,
            'total_params': 0,
            'trainable_params': 0,
            'non_trainable_params': 0,
            'model_size_mb': 0.0,
            'layers': []
        }
        
        for name, param in model.named_parameters():
            num_params = param.numel()
            info['total_params'] += num_params
            
            if param.requires_grad:
                info['trainable_params'] += num_params
            else:
                info['non_trainable_params'] += num_params
                
            info['layers'].append({
                'name': name,
                'shape': list(param.shape),
                'params': num_params,
                'trainable': param.requires_grad
            })
            
        info['model_size_mb'] = info['total_params'] * 4 / (1024 * 1024)  # Assume float32
        
        return info
        
    def compare_models(self, model1: nn.Module, model2: nn.Module) -> Dict[str, Any]:
        """
        Compare two models
        
        Args:
            model1: Model 1
            model2: Model 2
            
        Returns:
            Comparison result
        """
        info1 = self.get_model_info(model1)
        info2 = self.get_model_info(model2)
        
        comparison = {
            'model1_name': info1['model_name'],
            'model2_name': info2['model_name'],
            'param_diff': info2['total_params'] - info1['total_params'],
            'size_diff_mb': info2['model_size_mb'] - info1['model_size_mb'],
            'architecture_same': info1['model_name'] == info2['model_name'],
            'param_count_same': info1['total_params'] == info2['total_params']
        }
        
        return comparison
        
    def evaluate_model(self, model: nn.Module, dataloader, criterion,
                      device: str = None) -> Dict[str, float]:
        """
        Evaluate model
        
        Args:
            model: Model
            dataloader: Data loader
            criterion: Loss function
            device: Device
            
        Returns:
            Evaluation result
        """
        if device is None:
            device = self.device
            
        model.eval()
        total_loss = 0.0
        total_samples = 0
        correct_predictions = 0
        
        with torch.no_grad():
            for batch_idx, (data, targets, _) in enumerate(dataloader):
                data, targets = data.to(device), targets.to(device)
                
                outputs = model(data)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)
                
                if hasattr(outputs, 'argmax'):
                    predictions = outputs.argmax(dim=1)
                    correct_predictions += (predictions == targets).sum().item()
                    
        avg_loss = total_loss / total_samples
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'total_samples': total_samples
        }
        
    def calculate_flops(self, model: nn.Module, input_shape: Tuple[int, ...]) -> int:
        """
        Calculate model FLOPs (requires thop library)
        
        Args:
            model: Model
            input_shape: Input shape
            
        Returns:
            FLOPs count
        """
        try:
            from thop import profile
            
            dummy_input = torch.randn(1, *input_shape).to(self.device)
            
            flops, params = profile(model, inputs=(dummy_input,), verbose=False)
            
            return int(flops)
            
        except ImportError:
            print("Need to install thop library to calculate FLOPs: pip install thop")
            return 0
        except Exception as e:
            print(f"Failed to calculate FLOPs: {e}")
            return 0
            
    def benchmark_model(self, model: nn.Module, input_shape: Tuple[int, ...],
                       batch_size: int = 1, num_runs: int = 100) -> Dict[str, float]:
        """
        Model performance benchmark
        
        Args:
            model: Model
            input_shape: Input shape
            batch_size: Batch size
            num_runs: Number of runs
            
        Returns:
            Performance metrics
        """
        model.eval()
        
        dummy_input = torch.randn(batch_size, *input_shape).to(self.device)
        
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
                
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
            
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = time.time()
                _ = model(dummy_input)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                    
                end_time = time.time()
                times.append(end_time - start_time)
                
        times = np.array(times)
        
        return {
            'avg_inference_time': float(np.mean(times)),
            'std_inference_time': float(np.std(times)),
            'min_inference_time': float(np.min(times)),
            'max_inference_time': float(np.max(times)),
            'fps': float(batch_size / np.mean(times)),
            'throughput': float(batch_size * num_runs / np.sum(times))
        }
        
    def export_onnx(self, model: nn.Module, input_shape: Tuple[int, ...],
                   export_path: str, opset_version: int = 11) -> bool:
        """
        Export ONNX model
        
        Args:
            model: Model
            input_shape: Input shape
            export_path: Export path
            opset_version: ONNX opset version
            
        Returns:
            Whether export was successful
        """
        try:
            export_dir = Path(export_path).parent
            export_dir.mkdir(parents=True, exist_ok=True)
            
            dummy_input = torch.randn(1, *input_shape).to(self.device)
            
            torch.onnx.export(
                model,
                dummy_input,
                export_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            return True
            
        except Exception as e:
            print(f"Failed to export ONNX: {e}")
            return False
            
    def _save_config(self, config: Dict[str, Any], config_path: str):
        """
        Save configuration file
        
        Args:
            config: Configuration dictionary
            config_path: Configuration file path
        """
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            print(f"Failed to save configuration file: {e}")
            
    def load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load configuration file
        
        Args:
            config_path: Configuration file path
            
        Returns:
            Configuration dictionary
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Failed to load configuration file: {e}")
            return {}
            


if __name__ == "__main__":
    model_utils = ModelUtils()
    
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)
            
        def forward(self, x):
            return self.fc(x)
            
    model = SimpleModel()
    
    model_info = model_utils.get_model_info(model)
    print("Model Information:")
    print(f"Total parameters: {model_info['total_params']}")
    print(f"Trainable parameters: {model_info['trainable_params']}")
    print(f"Model size: {model_info['model_size_mb']:.2f} MB")
    
    benchmark_results = model_utils.benchmark_model(model, (10,), batch_size=1, num_runs=10)
    print(f"\nPerformance Benchmark:")
    print(f"Average inference time: {benchmark_results['avg_inference_time']:.4f}s")
    print(f"FPS: {benchmark_results['fps']:.2f}")