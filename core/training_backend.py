#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from PyQt5.QtCore import QThread, pyqtSignal, QTimer

import sys
import traceback

try:
    from ..utils.data_utils import CIRLDataset
    from ..utils.dual_modal_dataset import CIRLDualModalDataset
    from ..utils.training_utils import TrainingUtils, MetricsCalculator
    from ..utils.model_utils import ModelUtils
    from ..models.cirl_model import CIRLModel
    from ..utils.logger import get_logger, LogLevel
    IMPORTS_AVAILABLE = True
except ImportError as e:
    print(f"错误: 无法导入GUI训练器模块: {e}")
    print("请确保GUI训练器结构正确")
    print(f"当前Python路径: {sys.path}")
    traceback.print_exc()
    IMPORTS_AVAILABLE = False



def calculate_metrics(outputs, targets):
    with torch.no_grad():
        if isinstance(outputs, dict):
            logits = outputs.get('logits', outputs.get('predictions', outputs))
        else:
            logits = outputs
            
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == targets).float().mean().item()
        
        return {
            'accuracy': accuracy,
            'loss': F.cross_entropy(logits, targets).item()
        }

def setup_logger(name='CIRL_Training'):
    import logging
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


from .checkpoint_manager import CheckpointManager

class TrainingWorker(QThread):
    

    epoch_finished = pyqtSignal(int, dict)  # Epoch finished signal (epoch, metrics)
    training_finished = pyqtSignal(dict)    # Training finished signal (final_metrics)
    error_occurred = pyqtSignal(str)        # Error signal
    progress_updated = pyqtSignal(int, int, str)  # Progress update (current, total, message)
    log_message = pyqtSignal(str)           # Log message
    
    def __init__(self, config: Dict, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = get_logger()  # 使用统一日志管理器

        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

        self.train_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'loss_components': {}
        }
        self.epoch_records = []

        self.is_running = False
        self.should_stop = False
        self.stop_timeout_timer = None

        self.checkpoint_manager = CheckpointManager()

        
    def setup_model(self):
        """Setup model"""
        try:
            if not IMPORTS_AVAILABLE:
                raise ImportError("必要的训练模块导入失败，无法创建模型")

            self.logger.info("开始创建模型...", "TrainingWorker")

            self.logger.info(f"正在创建CIRL模型，骨干网络: {self.config['backbone']}", "TrainingWorker")
            self.model = CIRLModel(
                backbone=self.config['backbone'],
                num_classes=8,  # 8-class task
                lambda_in=self.config['lambda_in'],
                lambda_cross=self.config['lambda_cross'],
                lambda_hybrid=self.config['lambda_hybrid'],
                lambda_single=self.config['lambda_single'],
                lambda_causal=self.config['lambda_causal'],
                gamma=self.config['gamma'],
                tau=self.config['tau']
            )

            self.logger.info(f"正在将模型移动到设备: {self.device}", "TrainingWorker")
            self.model = self.model.to(self.device)

            if self.config.get('use_pretrained', True):
                self.logger.info("开始加载预训练权重...", "TrainingWorker")
                from ..utils.model_utils import ModelUtils
                model_utils = ModelUtils()

                weights_path = self.config.get('weights_path', '')
                if weights_path and os.path.exists(weights_path):
                    self.logger.info(f"使用指定权重文件: {weights_path}", "TrainingWorker")
                    success = model_utils.load_pretrained_weights(
                        self.model,
                        self.config['backbone'],
                        weights_path=weights_path
                    )
                else:
                    self.logger.info("自动下载预训练权重...", "TrainingWorker")
                    success = model_utils.load_pretrained_weights(
                        self.model,
                        self.config['backbone'],
                        weights_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'weights')
                    )

                if success:
                    self.logger.success("✅ 预训练权重加载成功", "TrainingWorker")
                else:
                    self.logger.warning("⚠️ 预训练权重加载失败，使用随机初始化", "TrainingWorker")
            else:
                self.logger.info("跳过预训练权重，使用随机初始化", "TrainingWorker")

            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                self.logger.info(f"检测到{torch.cuda.device_count()}个GPU，启用DataParallel", "TrainingWorker")
                self.model = nn.DataParallel(self.model)
                self.is_data_parallel = True
                
                gpu_info = []
                for i in range(torch.cuda.device_count()):
                    gpu_name = torch.cuda.get_device_name(i)
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                    gpu_info.append(f"GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
                self.logger.info(f"多GPU配置: {', '.join(gpu_info)}", "TrainingWorker")
            else:
                self.is_data_parallel = False
                if torch.cuda.is_available():
                    self.logger.info(f"使用单GPU: {torch.cuda.get_device_name(0)}", "TrainingWorker")
                else:
                    self.logger.info("使用CPU训练", "TrainingWorker")

        except Exception as e:
            self.logger.error(f"模型创建失败: {str(e)}", "TrainingWorker")
            self._cleanup_resources()
            raise RuntimeError(f"Failed to create model: {str(e)}")
            
    def setup_data(self):
        """Setup data loaders"""
        try:
            if not IMPORTS_AVAILABLE:
                raise ImportError("必要的训练模块导入失败，无法创建数据加载器")

            self.logger.info("开始设置数据加载器...", "TrainingWorker")

            from torchvision import transforms

            self.logger.info("创建数据预处理变换...", "TrainingWorker")
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            val_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            self.logger.success("数据预处理变换创建完成", "TrainingWorker")

            from ..utils.premci_classes import get_class_names
            premci_classes = get_class_names()
            test_class = self.config.get('test_class', 'Normal Control')
            if isinstance(test_class, str):
                if test_class in premci_classes:
                    fold_idx = premci_classes.index(test_class)
                else:
                    fold_idx = 0
                self.logger.info(f"测试类别映射: {test_class} -> fold {fold_idx}", "TrainingWorker")
            else:
                fold_idx = int(test_class)

            structure_dir = self.config.get('structure_dir', 'Structure')
            dynamics_dir = self.config.get('dynamics_dir', 'Dynamics')
            self.logger.info(f"创建训练数据集，测试类别: {test_class}, fold: {fold_idx}", "TrainingWorker")
            train_dataset = CIRLDualModalDataset(
                data_root=self.config.get('data_path', './data'),
                split='train',
                structure_transform=train_transform,
                dynamics_transform=train_transform,
                fold_idx=fold_idx,
                total_folds=8,
                image_size=224,
                pairing_strategy='balanced',
                validation_mode='classification',
                structure_dir=structure_dir,
                dynamics_dir=dynamics_dir
            )

            self.logger.success(f"训练数据集创建完成，样本数量: {len(train_dataset)}", "TrainingWorker")

            self.logger.info("创建验证数据集...", "TrainingWorker")
            val_dataset = CIRLDualModalDataset(
                data_root=self.config.get('data_path', './data'),
                split='val',
                structure_transform=val_transform,
                dynamics_transform=val_transform,
                fold_idx=fold_idx,
                total_folds=8,
                image_size=224,
                pairing_strategy='simple',
                validation_mode='classification',
                structure_dir=structure_dir,
                dynamics_dir=dynamics_dir
            )

            self.logger.success(f"验证数据集创建完成，样本数量: {len(val_dataset)}", "TrainingWorker")

            if len(val_dataset) == 0:
                self.logger.warning("验证集为空，使用训练集的一部分作为验证集", "TrainingWorker")
                from torch.utils.data import Subset
                import numpy as np

                train_size = len(train_dataset)
                val_size = max(100, int(train_size * 0.2))  # 至少100个样本
                indices = np.random.permutation(train_size)[:val_size]
                val_dataset = Subset(train_dataset, indices)
                self.logger.success(f"创建备用验证集，样本数量: {len(val_dataset)}", "TrainingWorker")

            self.logger.info(f"创建DataLoader，批量大小: {self.config['batch_size']}", "TrainingWorker")
            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.config['batch_size'],
                shuffle=True,
                num_workers=0,  # 使用0个worker避免GUI环境下多进程问题
                pin_memory=False,  # 在Windows环境下禁用pin_memory
                persistent_workers=False  # 避免跨epoch残留worker导致阻塞
            )

            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['batch_size'],
                shuffle=False,
                num_workers=0,  # 使用0个worker避免GUI环境下多进程问题
                pin_memory=False,  # 在Windows环境下禁用pin_memory
                persistent_workers=False  # 避免跨epoch残留worker导致阻塞
            )

            self.logger.success(f"数据加载器创建完成 - 训练样本: {len(train_dataset)}, 验证样本: {len(val_dataset)}", "TrainingWorker")

        except Exception as e:
            self.logger.error(f"数据加载器创建失败: {str(e)}", "TrainingWorker")
            self._cleanup_resources()
            raise RuntimeError(f"Failed to create data loaders: {str(e)}")
            
    def setup_optimizer(self):
        """Setup optimizer and scheduler according to paper requirements"""
        try:
            self.logger.info("开始设置优化器...", "TrainingWorker")

            self.logger.info("准备参数组...", "TrainingWorker")
            param_groups = self._get_parameter_groups()

            optimizer_type = self.config.get('optimizer', 'AdamW')
            lr = self.config.get('lr', 1e-4)  # Paper default: 1e-4
            weight_decay = self.config.get('weight_decay', 5e-4)  # Paper default: 5e-4

            self.logger.info(f"创建优化器: {optimizer_type}, 学习率: {lr}, 权重衰减: {weight_decay}", "TrainingWorker")

            if optimizer_type == 'Adam':
                self.optimizer = optim.Adam(
                    param_groups,
                    lr=lr,
                    weight_decay=weight_decay
                )
            elif optimizer_type == 'SGD':
                self.optimizer = optim.SGD(
                    param_groups,
                    lr=lr,
                    momentum=0.9,
                    weight_decay=weight_decay
                )
            elif optimizer_type == 'AdamW':
                self.optimizer = optim.AdamW(
                    param_groups,
                    lr=lr,
                    weight_decay=weight_decay
                )
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer_type}")

            self.logger.success(f"优化器创建完成: {optimizer_type}", "TrainingWorker")

            scheduler_type = self.config.get('scheduler', 'CosineAnnealingLR')
            epochs = self.config.get('epochs', 100)
            scheduler_params = self.config.get('scheduler_params', {})

            self.logger.info(f"创建学习率调度器: {scheduler_type}", "TrainingWorker")

            if scheduler_type == 'StepLR':
                step_size = scheduler_params.get('step_size', 20)  # Recommended: 20
                gamma = scheduler_params.get('gamma', 0.1)
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=step_size,
                    gamma=gamma
                )
            elif scheduler_type == 'CosineAnnealingLR':
                eta_min = scheduler_params.get('eta_min', 0)
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=epochs,
                    eta_min=eta_min  # Decay to 0 as mentioned in paper
                )
            elif scheduler_type == 'ReduceLROnPlateau':
                factor = scheduler_params.get('factor', 0.1)
                patience = scheduler_params.get('patience', self.config.get('patience', 10))
                self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode='max',
                    factor=factor,
                    patience=patience // 2,
                    verbose=True
                )
            else:
                self.scheduler = None
                
            self.logger.success(f"优化器配置完成: {optimizer_type} (lr={lr}, weight_decay={weight_decay})", "TrainingWorker")
            self.logger.success(f"学习率调度器创建完成: {scheduler_type}", "TrainingWorker")
            self.logger.success(f"参数组配置完成: {len(param_groups)} 个组", "TrainingWorker")
            
        except Exception as e:
            self.logger.error(f"优化器创建失败: {str(e)}", "TrainingWorker")
            self._cleanup_resources()
            raise RuntimeError(f"Failed to create optimizer: {str(e)}")
            
    def _get_parameter_groups(self):
        """Get parameter groups with different weight decay strategies"""
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            if len(param.shape) == 1 or name.endswith('.bias') or 'norm' in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {
                'params': decay_params,
                'weight_decay': self.config.get('weight_decay', 5e-4)
            },
            {
                'params': no_decay_params,
                'weight_decay': 0.0
            }
        ]
        
        return param_groups
            
    def load_checkpoint(self):
        """Load checkpoint"""
        base_dir = self.config.get('checkpoint_path', './checkpoints')
        try:
            self._ensure_artifact_dirs()
            check_dir = getattr(self, '_artifact_dirs', {}).get('Checkpoints', base_dir)
        except Exception:
            check_dir = base_dir
        ck_file = self.config.get('checkpoint_file')
        if ck_file:
            checkpoint_path = os.path.join(check_dir, ck_file)
        else:
            cand = os.path.join(check_dir, 'latest.pth')
            if not os.path.exists(cand):
                cand = os.path.join(base_dir, 'latest.pth')
            checkpoint_path = cand

        if os.path.exists(checkpoint_path):
                try:
                    checkpoint_info = self.checkpoint_manager.load_checkpoint(
                        checkpoint_path=checkpoint_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        map_location=str(self.device)
                    )
                    
                    if checkpoint_info:
                        self.current_epoch = checkpoint_info.get('epoch', 0)
                        metrics = checkpoint_info.get('metrics', {})
                        self.best_val_acc = metrics.get('val_acc', 0.0)
                        self.best_epoch = metrics.get('best_epoch', 0)
                        
                        model_config = checkpoint_info.get('model_config', {})
                        if model_config:
                            self.logger.info(f"Model configuration restored: {model_config}", "TrainingWorker")
                            if 'lambda_weights' in model_config:
                                self.logger.info(f"Loss weights restored: {model_config['lambda_weights']}", "TrainingWorker")

                        self.logger.info(f"Checkpoint loaded: {checkpoint_path}", "TrainingWorker")
                        self.logger.info(f"Resuming training from epoch {self.current_epoch + 1}", "TrainingWorker")
                    else:
                        self.logger.error(f"Failed to load checkpoint: {checkpoint_path}", "TrainingWorker")
                        
                except Exception as e:
                    self.logger.error(f"Failed to load checkpoint: {str(e)}", "TrainingWorker")
                    
    def train_epoch(self) -> Dict:
        """Train one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        if torch.cuda.is_available():
            if hasattr(self, 'is_data_parallel') and self.is_data_parallel:
                gpu_memory_info = []
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1024**3
                    reserved = torch.cuda.memory_reserved(i) / 1024**3
                    gpu_memory_info.append(f"GPU{i}: {allocated:.1f}/{reserved:.1f}GB")
                self.logger.info(f"💾 训练开始显存使用: {', '.join(gpu_memory_info)}", "TrainingWorker")
            else:
                memory_allocated = torch.cuda.memory_allocated() / 1024**3
                memory_reserved = torch.cuda.memory_reserved() / 1024**3
                self.logger.info(f"💾 训练开始显存使用: 已分配 {memory_allocated:.1f}GB, 预留 {memory_reserved:.1f}GB", "TrainingWorker")
        
        loss_components = {
            'in_modal': 0.0,
            'cross_modal': 0.0,
            'hybrid': 0.0,
            'single': 0.0,
            'causal': 0.0
        }
        fine_loss_sums = {
            'loss_in': 0.0,
            'loss_cross_m1': 0.0,
            'loss_cross_m2': 0.0,
            'loss_hybrid': 0.0,
            'loss_single_m1': 0.0,
            'loss_single_m2': 0.0,
            'loss_causal_m1': 0.0,
            'loss_causal_m2': 0.0
        }

        last_progress_batch = 0
        import time
        last_progress_time = time.time()
        processed_batches = 0
        seen_batches = 0
        self._train_stall_count = 0

        num_batches = len(self.train_loader)

        self.accumulation_steps = int(self.config.get('accumulation_steps', 4))  # 支持配置，默认累积4个批次
        self.grad_scale_factor = 1.0 / self.accumulation_steps

        if num_batches == 0:
            self.logger.warning("训练数据加载器为空，跳过本轮训练", "TrainingWorker")
            try:
                if hasattr(self, 'optimizer') and self.optimizer is not None:
                    self.optimizer.zero_grad()
            except Exception as e:
                self.logger.error(f"清理梯度状态失败: {str(e)}", "TrainingWorker")

            default_loss_components = {k: 0.0 for k in loss_components.keys()}
            return {
                'loss': 0.0,
                'accuracy': 0.0,
                'loss_components': default_loss_components
            }
        
        try:
            self.optimizer.zero_grad()
        except Exception:
            pass
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            if self.should_stop:
                remaining_batches = (batch_idx + 1) % self.accumulation_steps
                if remaining_batches != 0:
                    self.logger.info(f"⏹️ 训练停止，处理剩余 {remaining_batches} 个累积批次", "TrainingWorker")
                    try:
                        if self.config['grad_clip'] > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        self.logger.info("✅ 停止时梯度更新完成")
                    except Exception as e:
                        self.logger.error(f"停止时梯度更新失败: {str(e)}")
                        self.optimizer.zero_grad()
                break
                
            try:
                now_ts = time.time()
                if now_ts - last_progress_time > 60:
                    self._train_stall_count = getattr(self, "_train_stall_count", 0) + 1
                    self.logger.info(
                        f"⏳ 训练批次等待超过 {int(now_ts - last_progress_time)} 秒，可能卡在数据加载或IO... "
                        f"(batch_idx≈{batch_idx}, 连续超时次数={self._train_stall_count})",
                        "TrainingWorker"
                    )
                    last_progress_time = now_ts
                    if self._train_stall_count >= 2:
                        self.logger.warning("⚠️ 训练阶段连续超时，提前结束本轮训练，使用已累积数据计算指标", "TrainingWorker")
                        break
            except Exception:
                pass

            try:
                if isinstance(data, dict):
                    data = {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in data.items()}
                elif hasattr(data, 'to'):
                    data = data.to(self.device)
                else:
                    if isinstance(data, (list, tuple)):
                        data = torch.stack(data).to(self.device) if all(hasattr(item, 'to') for item in data) else data
                targets = targets.to(self.device)
            except Exception as e:
                self.logger.error(f"数据移动到设备失败: {str(e)}", "TrainingWorker")
                continue
            
            
            if isinstance(data, dict) and ('structure' in data or 'sketch' in data) and ('dynamics' in data or 'natural' in data):
                data_dict = {
                    'structure': data.get('structure', data.get('sketch')),
                    'dynamics': data.get('dynamics', data.get('natural'))
                }
                model_output = self.model(data_dict, targets)
                outputs = model_output['logits']
                losses = {k: v for k, v in model_output.items() if k.startswith('loss')}
                total_loss_batch = sum(losses.values())

                if torch.isnan(total_loss_batch).any() or torch.isinf(total_loss_batch).any():
                    self.logger.warning(f"检测到不稳定的损失值: {total_loss_batch}，跳过该批次", "TrainingWorker")
                    try:
                        if hasattr(self, 'optimizer') and self.optimizer is not None:
                            self.optimizer.zero_grad()
                    except Exception as e:
                        self.logger.error(f"不稳定损失处理时清理梯度失败: {str(e)}", "TrainingWorker")
                    continue
            else:
                if isinstance(data, dict):
                    input_data = data.get('structure', data.get('sketch', data.get('image', list(data.values())[0])))
                else:
                    input_data = data
                model_output = self.model(input_data)
                outputs = model_output['logits']
                losses = {'classification': F.cross_entropy(outputs, targets)}
                total_loss_batch = losses['classification']

            raw_total_loss = total_loss_batch.mean() if (total_loss_batch.dim() > 0 and total_loss_batch.numel() > 1) else total_loss_batch

            loss_cap = self.config.get('loss_cap', 10.0)
            enable_loss_cap = self.config.get('enable_loss_cap', True)

            total_loss_batch = raw_total_loss
            if enable_loss_cap and total_loss_batch.item() > loss_cap:
                scale_factor = loss_cap / total_loss_batch.item()
                total_loss_batch = total_loss_batch * scale_factor
                self.logger.debug(f"损失缩放: {scale_factor:.4f}", "TrainingWorker")

            try:
                if not total_loss_batch.requires_grad:
                    raise RuntimeError("损失张量不具有梯度，无法进行反向传播")
                
                scaled_loss = total_loss_batch * self.grad_scale_factor
                scaled_loss.backward()

                if (batch_idx + 1) % self.accumulation_steps == 0:
                        if self.config['grad_clip'] > 0:
                            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
                            grad_norm_item = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                            if math.isnan(grad_norm_item) or math.isinf(grad_norm_item) or grad_norm_item > 200.0:
                                self.logger.warning(f"检测到异常梯度范数: {grad_norm_item:.2f}, 跳过此批次更新", "TrainingWorker")
                                try:
                                    self.optimizer.zero_grad()
                                except Exception as e:
                                    self.logger.error(f"梯度清理失败: {str(e)}", "TrainingWorker")
                            elif grad_norm_item > 10.0:
                                self.logger.info(f"检测到较大梯度范数: {grad_norm_item:.2f}, 进行梯度缩放", "TrainingWorker")

                            if grad_norm_item > 1.0:
                                if grad_norm_item > 50.0:
                                    scale_factor = 0.01  # 极大梯度的强力缩放
                                elif grad_norm_item > 20.0:
                                    scale_factor = 0.05  # 大梯度的中等缩放
                                elif grad_norm_item > 10.0:
                                    scale_factor = 0.1  # 中等梯度的轻度缩放
                                else:
                                    scale_factor = min(1.0 / grad_norm_item, 0.2)  # 正常缩放

                                for param in self.model.parameters():
                                    if param.grad is not None:
                                        param.grad.mul_(scale_factor)

                        try:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                        except RuntimeError as e:
                            self.logger.error(f"优化器步骤失败: {str(e)}", "TrainingWorker")
                            self.optimizer.zero_grad()

            except RuntimeError as e:
                self.logger.error(f"反向传播失败: {str(e)}", "TrainingWorker")
                self.optimizer.zero_grad()
            
            total_loss += (raw_total_loss.item() if hasattr(raw_total_loss, 'item') else float(raw_total_loss))
            seen_batches += 1
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            batch_loss_vals = {}
            for k, v in losses.items():
                if hasattr(v, 'dim') and v.dim() > 0 and v.numel() > 1:
                    batch_loss_vals[k] = v.mean().item()
                else:
                    try:
                        batch_loss_vals[k] = float(v.item())
                    except Exception:
                        batch_loss_vals[k] = float(v)

            for fine_key in fine_loss_sums.keys():
                if fine_key in batch_loss_vals:
                    fine_loss_sums[fine_key] += batch_loss_vals[fine_key]

            if 'loss_in' in batch_loss_vals:
                loss_components['in_modal'] += batch_loss_vals['loss_in']
            cross_vals = [batch_loss_vals[k] for k in ('loss_cross_m1', 'loss_cross_m2') if k in batch_loss_vals]
            if cross_vals:
                loss_components['cross_modal'] += sum(cross_vals) / len(cross_vals)
            if 'loss_hybrid' in batch_loss_vals:
                loss_components['hybrid'] += batch_loss_vals['loss_hybrid']
            single_vals = [batch_loss_vals[k] for k in ('loss_single_m1', 'loss_single_m2') if k in batch_loss_vals]
            if single_vals:
                loss_components['single'] += sum(single_vals) / len(single_vals)
            causal_vals = [batch_loss_vals[k] for k in ('loss_causal_m1', 'loss_causal_m2') if k in batch_loss_vals]
            if causal_vals:
                loss_components['causal'] += sum(causal_vals) / len(causal_vals)

            force_output = (batch_idx + 1 - last_progress_batch) >= 50 or (batch_idx + 1) == num_batches

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == num_batches or (batch_idx + 1) % self.accumulation_steps == 0 or force_output:
                batch_acc = 100.0 * predicted.eq(targets).sum().item() / targets.size(0)
                grad_info = f" [GradAccum Step {(batch_idx + 1) % self.accumulation_steps}/{self.accumulation_steps}]" if (batch_idx + 1) % self.accumulation_steps != 0 else " [Optimizer Step]"
                batch_loss_msg = f"Epoch {self.current_epoch + 1}, Batch {batch_idx + 1}/{num_batches}{grad_info}: "
                if raw_total_loss.dim() > 0 and raw_total_loss.numel() > 1:
                    display_loss = raw_total_loss.mean().item()
                else:
                    display_loss = raw_total_loss.item()
                batch_loss_msg += f"Loss={display_loss:.4f}, Acc={batch_acc:.2f}%"

                if torch.cuda.is_available() and (batch_idx + 1) % 20 == 0:
                    if hasattr(self, 'is_data_parallel') and self.is_data_parallel:
                        gpu_memory_info = []
                        for i in range(torch.cuda.device_count()):
                            allocated = torch.cuda.memory_allocated(i) / 1024**3
                            reserved = torch.cuda.memory_reserved(i) / 1024**3
                            gpu_memory_info.append(f"GPU{i}: {allocated:.1f}/{reserved:.1f}GB")
                        batch_loss_msg += f" [{', '.join(gpu_memory_info)}]"
                    else:
                        memory_allocated = torch.cuda.memory_allocated() / 1024**3
                        memory_reserved = torch.cuda.memory_reserved() / 1024**3
                        batch_loss_msg += f" [GPU: {memory_allocated:.1f}GB/{memory_reserved:.1f}GB]"

                if len(losses) > 1:
                    loss_details = []
                    for k, v in losses.items():
                        if v.dim() > 0 and v.numel() > 1:
                            loss_val = v.mean().item()
                        else:
                            loss_val = v.item()
                        loss_details.append(f"{k}={loss_val:.4f}")
                    batch_loss_msg += f" ({', '.join(loss_details)})"

                self.logger.info(batch_loss_msg, "TrainingWorker")
                last_progress_batch = batch_idx + 1  # Update last progress output
                processed_batches += 1
                try:
                    last_progress_time = time.time()
                    self._train_stall_count = 0
                except Exception:
                    pass

            progress = int((batch_idx + 1) / num_batches * 100)
            message = f"Training epoch {self.current_epoch + 1}: {batch_idx + 1}/{num_batches} ({progress}%)"
            self.progress_updated.emit(batch_idx + 1, num_batches, message)
            
        if (num_batches % self.accumulation_steps) != 0:
            self.logger.info(f"🔄 处理梯度累积的最后 {num_batches % self.accumulation_steps} 个批次", "TrainingWorker")

            if self.config['grad_clip'] > 0:
                try:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
                    grad_norm_item = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                    if math.isnan(grad_norm_item) or math.isinf(grad_norm_item) or grad_norm_item > 200.0:
                        self.logger.warning(f"最终梯度异常: {grad_norm_item:.2f}, 跳过更新", "TrainingWorker")
                        try:
                            self.optimizer.zero_grad()
                        except Exception as e:
                            self.logger.error(f"最终梯度清理失败: {str(e)}", "TrainingWorker")
                    else:
                        try:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            self.logger.info("✅ 梯度累积最终更新完成", "TrainingWorker")
                        except RuntimeError as e:
                            self.logger.error(f"最终优化器步骤失败: {str(e)}", "TrainingWorker")
                            try:
                                self.optimizer.zero_grad()
                            except Exception as cleanup_error:
                                self.logger.error(f"最终梯度清理失败: {str(cleanup_error)}", "TrainingWorker")
                except Exception as e:
                    self.logger.error(f"最终梯度处理异常: {str(e)}", "TrainingWorker")
                    try:
                        self.optimizer.zero_grad()
                    except Exception as cleanup_error:
                        self.logger.error(f"最终梯度清理失败: {str(cleanup_error)}", "TrainingWorker")
            else:
                try:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.logger.info("✅ 梯度累积最终更新完成（无裁剪）", "TrainingWorker")
                except RuntimeError as e:
                    self.logger.error(f"最终优化器步骤失败: {str(e)}", "TrainingWorker")
                    self.optimizer.zero_grad()

        denom = max(1, seen_batches)
        avg_loss = total_loss / denom
        accuracy = 100.0 * correct / total if total > 0 else 0.0

        for key in loss_components:
            loss_components[key] /= denom

        fine_loss_avg = {k: (v / denom) for k, v in fine_loss_sums.items()}

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'loss_components': loss_components,
            'loss_components_fine': fine_loss_avg
        }
        
    def validate_epoch(self) -> Dict:
        """Validate one epoch"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        val_seen_batches = 0
        
        import time
        last_progress_time = time.time()
        total_val_batches = len(self.val_loader)
        val_start_time = time.time()
        last_log_time = val_start_time
        log_every_batches = max(10, max(1, total_val_batches // 20))
        all_logits = []
        all_predictions = []
        all_targets = []

        if len(self.val_loader) == 0:
            self.logger.warning("验证数据加载器为空，跳过本轮验证", "TrainingWorker")
            default_metrics = {'accuracy': 0.0, 'loss': 0.0, 'ACC': 0.0, 'AUC': 0.0, 'SPE': 0.0, 'SEN': 0.0}
            return {
                'loss': 0.0,
                'accuracy': 0.0,
                'predictions': [],
                'targets': [],
                'detailed_metrics': default_metrics,
                'structure_features': torch.empty(0, 0),
                'dynamics_features': torch.empty(0, 0),
                'structure_labels': np.array([], dtype=np.int64),
                'dynamics_labels': np.array([], dtype=np.int64)
            }

        from ..utils.training_utils import MetricsCalculator
        metrics_calculator = MetricsCalculator()
        num_classes = 8
        
        with torch.no_grad():
            val_timeout_sec = int(self.config.get('val_timeout_sec', 60))
            val_max_stall = int(self.config.get('val_max_stall', 2))
            for batch_idx, (data, targets) in enumerate(self.val_loader):
                if self.should_stop:
                    break
                    
                try:
                    now_ts = time.time()
                    if now_ts - last_progress_time > val_timeout_sec:
                        if not hasattr(self, "_val_stall_count"):
                            self._val_stall_count = 0
                        self._val_stall_count += 1
                        self.logger.info(
                            f"⏳ 验证批次等待超过 {int(now_ts - last_progress_time)} 秒，可能卡在数据加载或IO... "
                            f"(batch_idx≈{batch_idx}, 连续超时次数={self._val_stall_count})",
                            "TrainingWorker"
                        )
                        last_progress_time = now_ts
                        if self._val_stall_count >= val_max_stall:
                            self.logger.warning("⚠️ 验证阶段连续超时，提前结束本轮验证，使用已累积数据计算指标", "TrainingWorker")
                            break
                except Exception:
                    pass

                try:
                    if isinstance(data, dict):
                        data = {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in data.items()}
                    elif hasattr(data, 'to'):
                        data = data.to(self.device)
                    else:
                        if isinstance(data, (list, tuple)):
                            data = torch.stack(data).to(self.device) if all(hasattr(item, 'to') for item in data) else data
                    targets = targets.to(self.device)
                except Exception as e:
                    self.logger.error(f"验证数据移动到设备失败: {str(e)}", "TrainingWorker")
                    continue
                
                if isinstance(data, dict) and 'sketch' in data and 'natural' in data:
                    data_dict = {'sketch': data['sketch'], 'natural': data['natural']}
                    model_output = self.model(data_dict, targets)
                    outputs = model_output['logits']
                    losses = {k: v for k, v in model_output.items() if k.startswith('loss')}
                    total_loss_batch = sum(losses.values())
                else:
                    if isinstance(data, dict):
                        input_data = data.get('structure', data.get('sketch', data.get('image', list(data.values())[0])))
                    else:
                        input_data = data
                    model_output = self.model(input_data)
                    outputs = model_output['logits']
                    losses = {'classification': F.cross_entropy(outputs, targets)}
                    total_loss_batch = losses['classification']

                loss_scalar = total_loss_batch.mean().item() if (total_loss_batch.dim() > 0 and total_loss_batch.numel() > 1) else total_loss_batch.item()
                total_loss += loss_scalar
                val_seen_batches += 1

                try:
                    if (batch_idx + 1) % log_every_batches == 0 or (batch_idx + 1) == total_val_batches:
                        elapsed = time.time() - val_start_time
                        pct = (batch_idx + 1) / max(1, total_val_batches) * 100.0
                        speed = (batch_idx + 1) / max(elapsed, 1e-6)
                        remaining_batches = max(0, total_val_batches - (batch_idx + 1))
                        eta_sec = remaining_batches / max(speed, 1e-6)
                        self.logger.info(
                            f"🧪 验证进度: {batch_idx + 1}/{total_val_batches} ({pct:.1f}%), "
                            f"速度: {speed:.2f} batch/s, 预计剩余: {eta_sec:.1f}s",
                            "TrainingWorker"
                        )
                        last_log_time = time.time()
                except Exception:
                    pass
                
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_logits.append(outputs.detach().cpu())
                all_predictions.extend(predicted.cpu().numpy())  # keep for quick acc and external metrics
                all_targets.extend(targets.cpu().numpy())
                
        denom = max(1, val_seen_batches)
        avg_loss = total_loss / denom
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        
        detailed_metrics = {'accuracy': accuracy, 'loss': avg_loss}
        structure_features = torch.empty(0, 0)
        dynamics_features = torch.empty(0, 0)
        structure_labels_np = np.array([], dtype=np.int64)
        dynamics_labels_np = np.array([], dtype=np.int64)

        if all_logits:
            try:
                logits_tensor = torch.cat(all_logits, dim=0)
            except Exception as e:
                self.logger.error(f"拼接验证logits失败: {str(e)}", "TrainingWorker")
                logits_tensor = torch.vstack([t for t in all_logits if t.ndim == 2]) if all_logits else torch.empty(0, 0)
            targets_tensor = torch.as_tensor(all_targets)
            if logits_tensor.numel() > 0 and targets_tensor.numel() > 0:
                metrics_calculator.update(predictions=logits_tensor, targets=targets_tensor)
                cls_metrics = metrics_calculator.get_all_metrics(num_classes)
                detailed_metrics['ACC'] = cls_metrics.get('ACC', 0.0)
                detailed_metrics['AUC'] = cls_metrics.get('AUC', 0.0)
                detailed_metrics['SPE'] = cls_metrics.get('SPE', 0.0)
                detailed_metrics['SEN'] = cls_metrics.get('SEN', 0.0)
        
        try:
            total_time = time.time() - val_start_time
            covered_pct = (val_seen_batches / max(1, total_val_batches)) * 100.0
            self.logger.info(
                f"🧪 验证完成: 已处理批次 {val_seen_batches}/{total_val_batches} ({covered_pct:.1f}%), "
                f"耗时: {total_time:.1f}s",
                "TrainingWorker"
            )
        except Exception:
            pass

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'predictions': all_predictions,
            'targets': all_targets,
            'detailed_metrics': detailed_metrics,
            'structure_features': structure_features,
            'dynamics_features': dynamics_features,
            'structure_labels': structure_labels_np,
            'dynamics_labels': dynamics_labels_np
        }
        
    def save_checkpoint(self, is_best: bool = False):
        if not self.config.get('auto_save', True):
            return
            
        checkpoint_dir = self.config.get('checkpoint_path', './checkpoints')
        try:
            self._ensure_artifact_dirs()
            check_dir = getattr(self, '_artifact_dirs', {}).get('Checkpoints', checkpoint_dir)
            os.makedirs(check_dir, exist_ok=True)
        except Exception:
            check_dir = checkpoint_dir
        
        metrics = {
            'val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch
        }
        
        latest_path = os.path.join(check_dir, 'latest.pth')
        success = self.checkpoint_manager.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=self.current_epoch,
            loss=self.train_history['train_loss'][-1] if self.train_history['train_loss'] else 0.0,
            metrics=metrics,
            save_path=latest_path,
            config=self.config
        )
        
        if success:
            if is_best:
                bb_code = self._map_backbone_code(self.config.get('backbone'))
                lam_code = self._map_lambda_code()
                best_path = os.path.join(check_dir, f"{bb_code}_{lam_code}_e{self.current_epoch + 1}_best.pth")
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=self.current_epoch,
                    loss=self.train_history['train_loss'][-1] if self.train_history['train_loss'] else 0.0,
                    metrics=metrics,
                    save_path=best_path,
                    config=self.config
                )
                self.logger.success(f"Best model saved: {best_path}", "TrainingWorker")
                
            if (self.current_epoch + 1) % self.config.get('save_interval', 10) == 0:
                bb_code = self._map_backbone_code(self.config.get('backbone'))
                lam_code = self._map_lambda_code()
                epoch_path = os.path.join(check_dir, f"{bb_code}_{lam_code}_e{self.current_epoch + 1}_last.pth")
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=self.current_epoch,
                    loss=self.train_history['train_loss'][-1] if self.train_history['train_loss'] else 0.0,
                    metrics=metrics,
                    save_path=epoch_path,
                    config=self.config
                )
            
    def run(self):
        """Run training"""
        try:
            self.is_running = True
            self.should_stop = False

            self.logger.info("🚀 开始初始化训练环境...", "TrainingWorker")
            print("[DEBUG] TrainingWorker.run: 初始化训练环境开始")

            self.logger.info("📋 第1步: 创建模型...", "TrainingWorker")
            self.setup_model()
            try:
                g = self.config.get('gamma')
                bb = self.config.get('backbone')
                ep = self.config.get('epochs')
                bs = self.config.get('batch_size')
                gc = self.config.get('grad_clip')
                self.logger.info(f"[Config] Model setup done | backbone={bb} | gamma={g} | epochs={ep} | batch_size={bs} | grad_clip={gc}", "TrainingWorker")
            except Exception:
                pass
            try:
                print(f"[DEBUG] setup_model 完成 | backbone={self.config.get('backbone')} "
                      f"| gamma={self.config.get('gamma')} | epochs={self.config.get('epochs')} "
                      f"| batch_size={self.config.get('batch_size')} | grad_clip={self.config.get('grad_clip')}")
            except Exception as _e:
                print(f"[WARN] 打印配置时出错: {_e}")

            self.logger.info("📋 第2步: 设置数据加载器...", "TrainingWorker")
            self.setup_data()

            self.logger.info("📋 第3步: 配置优化器...", "TrainingWorker")
            self.setup_optimizer()

            self.logger.info("📋 第4步: 检查检查点...", "TrainingWorker")
            self.load_checkpoint()

            self.logger.success("✅ 训练环境初始化完成，开始训练...", "TrainingWorker")
            try:
                self._ensure_artifact_dirs()
            except Exception as _e:
                self.logger.warning(f"训练产物目录初始化失败（已回退至checkpoint_path）: {_e}", "TrainingWorker")

            
            start_time = time.time()
            patience_counter = 0
            
            for epoch in range(self.current_epoch, self.config['epochs']):
                if self.should_stop:
                    break

                self.current_epoch = epoch
                epoch_start_time = time.time()

                self.logger.info(f"🔄 开始第 {epoch + 1}/{self.config['epochs']} 轮训练...", "TrainingWorker")
                self.logger.info(f"📊 训练配置: lr={self.config.get('lr', 'N/A')}, batch_size={self.config.get('batch_size', 'N/A')}, grad_clip={self.config.get('grad_clip', 'N/A')}", "TrainingWorker")
                self.logger.info(f"🔄 梯度累积: 4步累积模式", "TrainingWorker")

                self.logger.info(f"📈 开始训练阶段...", "TrainingWorker")
                train_metrics = self.train_epoch()

                val_metrics = self.validate_epoch()
                try:
                    self._last_val_payload = val_metrics
                except Exception:
                    pass

                if self.scheduler:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics['accuracy'])
                    else:
                        self.scheduler.step()
                        
                detailed = val_metrics.get('detailed_metrics', {}) if isinstance(val_metrics, dict) else {}
                acc_val = detailed.get('ACC')
                if acc_val is not None:
                    effective_val_acc = float(acc_val)
                else:
                    raw = val_metrics.get('accuracy', 0.0)
                    effective_val_acc = raw / 100.0 if isinstance(raw, (int, float)) and raw > 1 else (raw if isinstance(raw, (int, float)) else 0.0)

                self.train_history['train_loss'].append(train_metrics['loss'])
                self.train_history['val_loss'].append(val_metrics['loss'])
                self.train_history['train_acc'].append(train_metrics['accuracy'])
                self.train_history['val_acc'].append(effective_val_acc)
                
                for key, value in train_metrics['loss_components'].items():
                    if key not in self.train_history['loss_components']:
                        self.train_history['loss_components'][key] = []
                    self.train_history['loss_components'][key].append(value)
                    
                is_best = effective_val_acc > self.best_val_acc
                if is_best:
                    self.best_val_acc = effective_val_acc
                    self.best_epoch = epoch
                    patience_counter = 0
                    self.logger.success(f"  🏆 新的最佳模型! 验证准确率: {effective_val_acc:.2f}%", "TrainingWorker")
                else:
                    patience_counter += 1

                self.save_checkpoint(is_best)

                epoch_time = time.time() - epoch_start_time

                self.logger.info(
                    f"  ✅ 第 {epoch + 1} 轮完成 - "
                    f"训练损失: {train_metrics['loss']:.4f}, "
                    f"验证准确率: {effective_val_acc:.2f}%, "
                    f"用时: {epoch_time:.1f}s"
                , "TrainingWorker")

                detailed = val_metrics.get('detailed_metrics', {}) if isinstance(val_metrics, dict) else {}
                val_auc = detailed.get('AUC')
                val_spe = detailed.get('SPE')
                val_sen = detailed.get('SEN')

                epoch_metrics = {
                    'epoch': epoch + 1,
                    'train_loss': train_metrics['loss'],
                    'val_loss': val_metrics['loss'],
                    'train_acc': train_metrics['accuracy'],
                    'val_acc': effective_val_acc,
                    'val_auc': val_auc,
                    'val_spe': val_spe,
                    'val_sen': val_sen,
                    'lr': self.optimizer.param_groups[0]['lr'],
                    'epoch_time': epoch_time,
                    'is_best': is_best,
                    'loss_components': train_metrics['loss_components'],
                    'loss_components_fine': train_metrics.get('loss_components_fine')
                }

                try:
                    self.epoch_records.append(epoch_metrics)
                except Exception:
                    pass
                self.epoch_finished.emit(epoch + 1, epoch_metrics)
                try:
                    if (epoch + 1) % 5 == 0:
                        self._export_tsne_plot(getattr(self, '_last_val_payload', {}) or {}, epoch_label=f"e{epoch + 1}")
                except Exception as _e:
                    self.logger.warning(f"t-SNE 导出失败（已跳过）: {_e}", "TrainingWorker")

                if patience_counter >= self.config['patience']:
                    self.logger.info(f"⏹️ 早停触发，在第 {epoch + 1} 轮停止训练", "TrainingWorker")
                    break
                    
            total_time = time.time() - start_time

            final_metrics = {
                'total_epochs': self.current_epoch + 1,
                'best_val_acc': self.best_val_acc,
                'best_epoch': self.best_epoch + 1,
                'total_time': total_time,
                'avg_epoch_time': total_time / (self.current_epoch + 1),
                'train_history': self.train_history
            }

            print("[DEBUG] Emitting training_finished 信号")
            self.training_finished.emit(final_metrics)
            try:
                self._export_tsne_plot(getattr(self, '_last_val_payload', {}) or {}, epoch_label="last")
            except Exception as _e:
                self.logger.warning(f"最后一轮 t-SNE 导出失败（已跳过）: {_e}", "TrainingWorker")

            try:
                import csv as _csv
                save_dir = self.config.get('checkpoint_path', './checkpoints')
                if not save_dir:
                    save_dir = './checkpoints'
                os.makedirs(save_dir, exist_ok=True)
                try:
                    self._ensure_artifact_dirs()
                    run_dirs = getattr(self, '_artifact_dirs', {})
                    logs_dir = run_dirs.get('Logs_CSV', save_dir)
                    os.makedirs(logs_dir, exist_ok=True)
                    class_code = self._map_class_code(self.config.get('test_class'))
                    bb_code = self._map_backbone_code(self.config.get('backbone'))
                    lam_code = self._map_lambda_code()
                    ts = getattr(self, '_artifact_ts', time.strftime("%Y%m%d_%H%M"))
                    csv_path = os.path.join(logs_dir, f"{class_code}_{bb_code}_{lam_code}_train_log_{ts}.csv")
                except Exception:
                    csv_path = os.path.join(save_dir, 'training_metrics_all_epochs.csv')
                fieldnames = [
                    'epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc',
                    'val_auc', 'val_spe', 'val_sen', 'lr', 'epoch_time', 'is_best',
                    'in_modal', 'cross_modal', 'hybrid', 'single', 'causal',
                    'loss_in', 'loss_cross_m1', 'loss_cross_m2', 'loss_hybrid',
                    'loss_single_m1', 'loss_single_m2', 'loss_causal_m1', 'loss_causal_m2'
                ]
                with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                    w = _csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    for rec in getattr(self, 'epoch_records', []) or []:
                        row = {
                            'epoch': rec.get('epoch'),
                            'train_loss': rec.get('train_loss'),
                            'val_loss': rec.get('val_loss'),
                            'train_acc': rec.get('train_acc'),
                            'val_acc': rec.get('val_acc'),
                            'val_auc': rec.get('val_auc'),
                            'val_spe': rec.get('val_spe'),
                            'val_sen': rec.get('val_sen'),
                            'lr': rec.get('lr'),
                            'epoch_time': rec.get('epoch_time'),
                            'is_best': rec.get('is_best'),
                            'in_modal': (rec.get('loss_components') or {}).get('in_modal'),
                            'cross_modal': (rec.get('loss_components') or {}).get('cross_modal'),
                            'hybrid': (rec.get('loss_components') or {}).get('hybrid'),
                            'single': (rec.get('loss_components') or {}).get('single'),
                            'causal': (rec.get('loss_components') or {}).get('causal'),
                        }
                        lcf = rec.get('loss_components_fine') or {}
                        row.update({
                            'loss_in': lcf.get('loss_in'),
                            'loss_cross_m1': lcf.get('loss_cross_m1'),
                            'loss_cross_m2': lcf.get('loss_cross_m2'),
                            'loss_hybrid': lcf.get('loss_hybrid'),
                            'loss_single_m1': lcf.get('loss_single_m1'),
                            'loss_single_m2': lcf.get('loss_single_m2'),
                            'loss_causal_m1': lcf.get('loss_causal_m1'),
                            'loss_causal_m2': lcf.get('loss_causal_m2'),
                        })
                        w.writerow(row)
                self.logger.success(f"训练全轮次指标已导出: {csv_path}", "TrainingWorker")
            except Exception as e:
                self.logger.warning(f"导出训练 CSV 失败（已跳过）：{e}", "TrainingWorker")

            try:
                payload = getattr(self, '_last_val_payload', {}) or {}
                skf = payload.get('structure_features', payload.get('sketch_features', None))
                naf = payload.get('dynamics_features', payload.get('natural_features', None))
                skl = payload.get('structure_labels', payload.get('sketch_labels', np.array([], dtype=np.int64)))
                nal = payload.get('dynamics_labels', payload.get('natural_labels', np.array([], dtype=np.int64)))
                if skf is not None and naf is not None and hasattr(skf, 'numel') and hasattr(naf, 'numel') and skf.numel() > 0 and naf.numel() > 0:
                    nat_feats = naf.detach().cpu().numpy()
                    nat_labels = np.array(nal, dtype=np.int64)
                    sk_labels = np.array(skl, dtype=np.int64)
                    centers = {}
                    if nat_labels.size > 0:
                        for c in np.unique(nat_labels):
                            centers[int(c)] = nat_feats[nat_labels == c].mean(axis=0)
                    else:
                        centers[0] = nat_feats.mean(axis=0)

                    if isinstance(self.config.get('test_class'), int):
                        test_cls = int(self.config.get('test_class'))
                    else:
                        test_cls = int(np.bincount(sk_labels).argmax()) if sk_labels.size > 0 else 0

                    sk_feats = skf.detach().cpu().numpy()
                    if sk_labels.size > 0 and (sk_labels == test_cls).any():
                        sk_mean = sk_feats[sk_labels == test_cls].mean(axis=0)
                    else:
                        sk_mean = sk_feats.mean(axis=0)

                    def _cos(a, b):
                        denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

                    row = []
                    for cid in range(8):
                        row.append(_cos(sk_mean, centers[cid]) if cid in centers else float('nan'))

                    try:
                        self._ensure_artifact_dirs()
                        run_dirs = getattr(self, '_artifact_dirs', {})
                        heat_dir = run_dirs.get('Heatmaps', self.config.get('checkpoint_path', './checkpoints'))
                        os.makedirs(heat_dir, exist_ok=True)
                        class_code = self._map_class_code(self.config.get('test_class'))
                        bb_code = self._map_backbone_code(self.config.get('backbone'))
                        lam_code = self._map_lambda_code()
                        csv2 = os.path.join(heat_dir, f"{class_code}_{bb_code}_{lam_code}_heatmap.csv")
                    except Exception:
                        csv2 = os.path.join(self.config.get('checkpoint_path', './checkpoints'), 'confusion_vector_1x8.csv')
                    with open(csv2, 'w', newline='', encoding='utf-8') as f:
                        import csv as _csv2
                        w = _csv2.writer(f)
                        w.writerow([f"class_{i}" for i in range(8)])
                        w.writerow(row)
                    self.logger.success(f"1×8 相似度向量已导出: {csv2}", "TrainingWorker")
                else:
                    self.logger.warning("混淆向量导出跳过：未收集到成对特征", "TrainingWorker")
            except Exception as e:
                self.logger.warning(f"导出混淆 CSV 失败（已跳过）：{e}", "TrainingWorker")

            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            seconds = int(total_time % 60)

            self.logger.success("🎉 训练完成!", "TrainingWorker")
            self.logger.info(f"  📊 总轮数: {self.current_epoch + 1}", "TrainingWorker")
            self.logger.success(f"  🏆 最佳验证准确率: {self.best_val_acc:.2f}% (第 {self.best_epoch + 1} 轮)", "TrainingWorker")
            self.logger.info(f"  ⏱️ 总训练时间: {hours:02d}:{minutes:02d}:{seconds:02d}", "TrainingWorker")
            self.logger.info(f"  ⚡ 平均每轮时间: {total_time / (self.current_epoch + 1):.1f}秒", "TrainingWorker")
            
        except Exception as e:
            try:
                import traceback as _tb
                print(f"[FATAL] TrainingWorker.run 捕获异常: {e}")
                print("[FATAL] Traceback (last 2k chars):")
                print(_tb.format_exc()[-2000:])
            except Exception:
                pass
            self.error_occurred.emit(str(e))
            self.logger.error(f"训练过程中发生异常: {str(e)}", "TrainingWorker")
            import traceback
            self.logger.error(f"异常详情: {traceback.format_exc()}", "TrainingWorker")

        finally:
            self.is_running = False
            print("[INFO] TrainingWorker.run finally: 开始清理资源，GUI 应保持激活")
            self.logger.info("🧹 训练结束，开始清理资源...", "TrainingWorker")
            self._cleanup_resources()
            print("[INFO] TrainingWorker.run finally: 资源清理完成")
            
    def stop_training(self):
        """改进的训练停止方法"""
        self.should_stop = True
        self.logger.info("⏹️ 正在停止训练...", "TrainingWorker")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.stop_timeout_timer = QTimer()
        self.stop_timeout_timer.timeout.connect(self.force_stop)
        self.stop_timeout_timer.start(10000)  # 10秒后强制停止

        self.logger.info("⏹️ 停止信号已发送，等待训练循环结束...", "TrainingWorker")

    def force_stop(self):
        """强制停止训练"""
        self.logger.warning("⚠️ 强制停止训练", "TrainingWorker")
        self.terminate()
        self.wait()

    def _cleanup_resources(self):
        """清理训练资源"""
        try:
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                del self.optimizer
                self.optimizer = None

            if hasattr(self, 'model') and self.model is not None:
                del self.model
                self.model = None

            if hasattr(self, 'scheduler') and self.scheduler is not None:
                del self.scheduler
                self.scheduler = None

            if hasattr(self, 'train_loader') and self.train_loader is not None:
                del self.train_loader
                self.train_loader = None

            if hasattr(self, 'val_loader') and self.val_loader is not None:
                del self.val_loader
                self.val_loader = None

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()
                
                gpu_count = torch.cuda.device_count()
                if gpu_count > 1:
                    self.logger.info(f"✅ 已清理所有 {gpu_count} 个GPU的内存", "TrainingWorker")
                else:
                    self.logger.info("✅ 已清理GPU内存", "TrainingWorker")

            self.logger.info("✅ 训练资源清理完成", "TrainingWorker")

        except Exception as e:
            self.logger.error(f"❌ 清理资源时出错: {str(e)}", "TrainingWorker")


    def _map_backbone_code(self, backbone: str) -> str:
        try:
            if not backbone:
                return "BK"
            b = backbone.lower()
            if "resnet50" in b or (b.startswith("resnet") and "50" in b):
                return "R50"
            if b.startswith("vit"):
                import re
                m = re.search(r"(\d{3,4})", b)
                return f"V{m.group(1)}" if m else "VIT"
            if "swin" in b:
                import re
                m = re.search(r"(\d{3,4})", b)
                return f"S{m.group(1)}" if m else "SWIN"
            return backbone[:2].upper()
        except Exception:
            return "BK"

    def _map_lambda_code(self) -> str:
        try:
            l1 = float(self.config.get('lambda_in', 1.0))
            l2 = float(self.config.get('lambda_cross', 1.0))
            l3 = float(self.config.get('lambda_hybrid', 1.0))
            l4 = float(self.config.get('lambda_single', 1.0))
            l5 = float(self.config.get('lambda_causal', 1.0))
            if abs(l1-1.0)<1e-6 and abs(l2-1.0)<1e-6 and abs(l3-1.0)<1e-6 and abs(l4-1.0)<1e-6 and abs(l5-1.0)<1e-6:
                return "LAll1"
            return "LCustom"
        except Exception:
            return "LAll1"

    def _map_class_code(self, test_class) -> str:
        try:
            if isinstance(test_class, str):
                code = test_class.strip()
                return code if len(code) <= 4 else code[:4]
            if isinstance(test_class, int):
                idx = int(test_class)
                from ..utils.premci_classes import get_class_names
                default = get_class_names()
                if 0 <= idx < len(default):
                    return default[idx][:4] if len(default[idx]) > 4 else default[idx]
                return f"C{idx}"
            return "NC"
        except Exception:
            return "NC"

    def _ensure_artifact_dirs(self):
        base_root = self.config.get('checkpoint_path', './checkpoints')
        try:
            bb_code = self._map_backbone_code(self.config.get('backbone'))
            lam_code = self._map_lambda_code()
            ts = time.strftime("%Y%m%d_%H%M")
            self._artifact_ts = ts
            task_dir = os.path.join(base_root, "Task_8CV")
            run_dir = os.path.join(task_dir, f"{bb_code}_{lam_code}_{ts}")
            dirs = {
                'root': run_dir,
                'Checkpoints': os.path.join(run_dir, "Checkpoints"),
                'Logs_CSV': os.path.join(run_dir, "Logs_CSV"),
                'TSNE_Plots': os.path.join(run_dir, "TSNE_Plots"),
                'Heatmaps': os.path.join(run_dir, "Heatmaps"),
            }
            for d in dirs.values():
                os.makedirs(d, exist_ok=True)
            self._artifact_dirs = dirs
            self.logger.info(f"产物目录: {run_dir}", "TrainingWorker")
        except Exception as e:
            self._artifact_dirs = {
                'root': base_root,
                'Checkpoints': base_root,
                'Logs_CSV': base_root,
                'TSNE_Plots': base_root,
                'Heatmaps': base_root,
            }
            self.logger.warning(f"产物目录创建失败，回退至 {base_root}: {e}", "TrainingWorker")

    def _export_tsne_plot(self, val_payload: dict, epoch_label: str = "last"):
        try:
            import numpy as _np
            from sklearn.manifold import TSNE
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            skf = val_payload.get('structure_features', val_payload.get('sketch_features', None))
            naf = val_payload.get('dynamics_features', val_payload.get('natural_features', None))
            skl = val_payload.get('structure_labels', val_payload.get('sketch_labels', _np.array([], dtype=_np.int64)))
            nal = val_payload.get('dynamics_labels', val_payload.get('natural_labels', _np.array([], dtype=_np.int64)))

            if skf is None or naf is None or not hasattr(skf, 'numel') or not hasattr(naf, 'numel') or skf.numel() == 0 or naf.numel() == 0:
                self.logger.warning("t-SNE 跳过：未收集到成对特征", "TrainingWorker")
                return

            Xs = skf.detach().cpu().numpy()
            Xn = naf.detach().cpu().numpy()
            ys = _np.array(skl, dtype=_np.int64) if skl is not None else _np.zeros((Xs.shape[0],), dtype=_np.int64)
            yn = _np.array(nal, dtype=_np.int64) if nal is not None else _np.zeros((Xn.shape[0],), dtype=_np.int64)

            rng = _np.random.default_rng(42)
            def sample_by_class(X, y, max_per_cls=100):
                sel_idx = []
                for cls in _np.unique(y):
                    idxs = _np.where(y == cls)[0]
                    if len(idxs) > max_per_cls:
                        idxs = rng.choice(idxs, size=max_per_cls, replace=False)
                    sel_idx.extend(list(idxs))
                sel_idx = _np.array(sel_idx, dtype=_np.int64)
                return X[sel_idx], y[sel_idx]

            Xs_s, ys_s = sample_by_class(Xs, ys, 100)
            Xn_s, yn_s = sample_by_class(Xn, yn, 100)

            try:
                if isinstance(self.config.get('test_class'), int):
                    test_cls = int(self.config.get('test_class'))
                else:
                    test_cls = int(np.bincount(ys_s).argmax()) if (hasattr(np, 'bincount') and ys_s.size > 0) else 0
            except Exception:
                test_cls = 0
            mask_test = (ys_s == test_cls)
            if mask_test.any():
                Xs_s, ys_s = Xs_s[mask_test], ys_s[mask_test]

            X_all = _np.vstack([Xs_s, Xn_s])
            tsne = TSNE(n_components=2, random_state=42, init='pca', perplexity=30)
            Z = tsne.fit_transform(X_all)

            Zmin = Z.min(axis=0, keepdims=True)
            Zmax = Z.max(axis=0, keepdims=True)
            Znorm = (Z - Zmin) / _np.maximum(Zmax - Zmin, 1e-12)

            n_s = Xs_s.shape[0]
            Zs = Znorm[:n_s]
            Zn = Znorm[n_s:]

            palette = _np.array([
                (255,107,107),
                (107,174,255),
                (107,255,181),
                (255,214,107),
                (214,107,255),
                (107,255,255),
                (255,107,181),
                (181,255,107)
            ]) / 255.0

            class_code = self._map_class_code(self.config.get('test_class'))

            plt.figure(figsize=(8,6), dpi=120)
            for cls in _np.unique(yn_s):
                mask = (yn_s == cls)
                color = palette[int(cls) % 8]
                plt.scatter(Zn[mask, 0], Zn[mask, 1], s=60, c=[color], alpha=0.6, edgecolors='none', label=f"G{int(cls)}")
            plt.scatter(Zs[:, 0], Zs[:, 1], s=80, marker='^', c=palette[int(_np.bincount(ys_s).argmax()) % 8].reshape(1,-1), edgecolors='k', linewidths=0.3, label="Structure")
            plt.xticks([]); plt.yticks([])
            plt.legend(loc='best', fontsize=8)
            plt.tight_layout()

            self._ensure_artifact_dirs()
            tsne_dir = getattr(self, '_artifact_dirs', {}).get('TSNE_Plots', self.config.get('checkpoint_path', './checkpoints'))
            os.makedirs(tsne_dir, exist_ok=True)
            png_path = os.path.join(tsne_dir, f"{class_code}_{epoch_label}_tsne.png")
            pdf_path = os.path.join(tsne_dir, f"{class_code}_{epoch_label}_tsne.pdf")
            plt.savefig(png_path)
            plt.savefig(pdf_path)
            plt.close()
            self.logger.success(f"t-SNE 导出完成: {png_path}", "TrainingWorker")
        except Exception as e:
            self.logger.warning(f"t-SNE 导出失败: {e}", "TrainingWorker")

class TrainingBackend:

    def __init__(self):
        from ..utils.logger import get_logger
        self.logger = get_logger()
        self.worker = None
        self.is_training = False
        
    def start_training(self, config: Dict, callbacks: Dict[str, Callable] = None):
        if self.is_training:
            raise RuntimeError("Training is already in progress")
            
        self.worker = TrainingWorker(config)
        
        if callbacks:
            if 'epoch_finished' in callbacks:
                self.worker.epoch_finished.connect(callbacks['epoch_finished'])
            if 'training_finished' in callbacks:
                self.worker.training_finished.connect(callbacks['training_finished'])
            if 'error_occurred' in callbacks:
                self.worker.error_occurred.connect(callbacks['error_occurred'])
            if 'progress_updated' in callbacks:
                self.worker.progress_updated.connect(callbacks['progress_updated'])
            if 'log_message' in callbacks:
                self.worker.log_message.connect(callbacks['log_message'])
                
        self.worker.start()
        self.is_training = True
        try:
            cfg = config
            self.logger.info(
                f"[Config] Training start | backbone={cfg.get('backbone')} | test_class={cfg.get('test_class')} | epochs={cfg.get('epochs')} "
                f"| batch_size={cfg.get('batch_size')} | lr={cfg.get('lr')} | weight_decay={cfg.get('weight_decay')} "
                f"| gamma={cfg.get('gamma')} | tau={cfg.get('tau')} | grad_clip={cfg.get('grad_clip')} | patience={cfg.get('patience')}",
                "TrainingBackend"
            )
        except Exception:
            pass
        try:
            cfg = config
            print(f"[DEBUG] TrainingBackend.start_training 启动 | "
                  f"backbone={cfg.get('backbone')} | test_class={cfg.get('test_class')} | epochs={cfg.get('epochs')} "
                  f"| batch_size={cfg.get('batch_size')} | lr={cfg.get('lr')} | weight_decay={cfg.get('weight_decay')} "
                  f"| gamma={cfg.get('gamma')} | tau={cfg.get('tau')} | grad_clip={cfg.get('grad_clip')} | patience={cfg.get('patience')}")
        except Exception as _e:
            print(f"[WARN] 启动打印配置失败: {_e}")
        
    def stop_training(self):
        """改进的训练停止方法"""
        if self.worker and self.is_training:
            self.logger.info("开始停止训练...", "TrainingBackend")

            try:
                self.worker.stop_training()

                if self.worker.wait(20000):  # 20秒超时
                    self.logger.success("训练已正常停止", "TrainingBackend")
                else:
                    self.logger.warning("训练停止超时，强制终止", "TrainingBackend")
                    try:
                        self.worker.terminate()
                        self.worker.wait(5000)  # 给强制终止5秒时间
                    except Exception as e:
                        self.logger.error(f"强制终止失败: {str(e)}")

            except Exception as e:
                self.logger.error(f"停止训练时发生错误: {str(e)}")
                try:
                    self.worker.terminate()
                    self.worker.wait(3000)
                except:
                    pass

            finally:
                self.is_training = False

                self.worker = None

                try:
                    if torch.cuda.is_available():
                        for i in range(torch.cuda.device_count()):
                            with torch.cuda.device(i):
                                torch.cuda.empty_cache()
                        
                        gpu_count = torch.cuda.device_count()
                        if gpu_count > 1:
                            self.logger.info(f"所有 {gpu_count} 个GPU内存已清理", "TrainingBackend")
                        else:
                            self.logger.info("GPU内存已清理", "TrainingBackend")
                except Exception as e:
                    self.logger.warning(f"清理GPU内存失败: {str(e)}")

        else:
            self.logger.info("没有正在进行的训练", "TrainingBackend")
            
    def is_training_active(self) -> bool:
        """Check if training is in progress"""
        return self.is_training and self.worker and self.worker.is_running


if __name__ == "__main__":
    test_config = {
        'backbone': 'resnet50',
        'test_class': 'class_1',
        'batch_size': 128,          # Paper requirement: batch size = 128
        'lr': 5e-6,                 # 针对gamma=256使用极低学习率
        'weight_decay': 5e-4,       # Paper requirement: weight decay = 5e-4
        'epochs': 100,
        'gamma': 256.0,            # 恢复论文要求的gamma值
        'tau': 0.4,
        'optimizer': 'Adam',
        'scheduler': 'StepLR',
        'grad_clip': 1.0,  # 回到更严格的梯度裁剪
        'patience': 10,
        'auto_save': True,
        'save_interval': 10,
        'lambda_in': 1.0,
        'lambda_cross': 1.0,
        'lambda_hybrid': 1.0,
        'lambda_single': 1.0,
        'lambda_causal': 1.0
    }
    
    backend = TrainingBackend()
    
    print("Training backend test completed!")