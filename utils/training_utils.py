# -*- coding: utf-8 -*-

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import defaultdict
import logging
from datetime import datetime

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None


class MetricsCalculator:

    def __init__(self):
        self.reset()

    def reset(self):
        self.predictions = []
        self.targets = []

    def update(self, predictions: torch.Tensor = None, targets: torch.Tensor = None, **kwargs):
        if predictions is not None:
            self.predictions.append(predictions.detach().cpu())
        if targets is not None:
            self.targets.append(targets.detach().cpu())

    def compute_accuracy(self) -> float:
        if not self.predictions or not self.targets:
            return 0.0
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        if all_predictions.dim() == 2 and all_predictions.size(1) > 1:
            predicted_labels = torch.argmax(all_predictions, dim=1)
        else:
            predicted_labels = (all_predictions > 0.5).long().squeeze()
        correct = (predicted_labels == all_targets).float()
        return correct.mean().item()

    def compute_auc(self, num_classes: int) -> float:
        if not self.predictions or not self.targets or roc_auc_score is None:
            return 0.0
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0).numpy()
        if all_predictions.dim() != 2 or all_predictions.size(1) < 2:
            return 0.0
        proba = F.softmax(all_predictions, dim=1).numpy()
        try:
            return float(roc_auc_score(all_targets, proba, multi_class='ovr', average='macro'))
        except Exception:
            return 0.0

    def compute_sensitivity(self, num_classes: int) -> float:
        if not self.predictions or not self.targets:
            return 0.0
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        if all_predictions.dim() == 2 and all_predictions.size(1) > 1:
            pred_labels = torch.argmax(all_predictions, dim=1)
        else:
            pred_labels = (all_predictions > 0.5).long().squeeze()
        pred_np = pred_labels.numpy()
        tgt_np = all_targets.numpy()
        sens = []
        for c in range(num_classes):
            tp = ((pred_np == c) & (tgt_np == c)).sum()
            fn = ((pred_np != c) & (tgt_np == c)).sum()
            denom = tp + fn
            if denom > 0:
                sens.append(tp / denom)
            else:
                sens.append(0.0)
        return float(np.mean(sens)) if sens else 0.0

    def compute_specificity(self, num_classes: int) -> float:
        if not self.predictions or not self.targets:
            return 0.0
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        if all_predictions.dim() == 2 and all_predictions.size(1) > 1:
            pred_labels = torch.argmax(all_predictions, dim=1)
        else:
            pred_labels = (all_predictions > 0.5).long().squeeze()
        pred_np = pred_labels.numpy()
        tgt_np = all_targets.numpy()
        spec = []
        for c in range(num_classes):
            tn = ((pred_np != c) & (tgt_np != c)).sum()
            fp = ((pred_np == c) & (tgt_np != c)).sum()
            denom = tn + fp
            if denom > 0:
                spec.append(tn / denom)
            else:
                spec.append(0.0)
        return float(np.mean(spec)) if spec else 0.0

    def get_all_metrics(self, num_classes: int = 8) -> dict:
        metrics = {}
        if self.predictions and self.targets:
            metrics['ACC'] = self.compute_accuracy()
            metrics['AUC'] = self.compute_auc(num_classes)
            metrics['SEN'] = self.compute_sensitivity(num_classes)
            metrics['SPE'] = self.compute_specificity(num_classes)
        return metrics


class TrainingUtils:

    def __init__(self, device: str = None):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger('CIRL_Training')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        return logger

    def train_epoch(self, model: nn.Module, dataloader: DataLoader,
                   criterion: nn.Module, optimizer: torch.optim.Optimizer,
                   epoch: int, total_epochs: int,
                   progress_callback: Callable = None,
                   log_interval: int = 10) -> Dict[str, float]:
        model.train()
        if hasattr(dataloader, '__len__') and len(dataloader) == 0:
            self.logger.warning("Train dataloader is empty, skipping epoch.")
            return {'loss': 0.0, 'epoch_time': 0.0, 'avg_batch_time': 0.0, 'samples_per_sec': 0.0}
        running_loss = 0.0
        running_losses = defaultdict(float)
        total_samples = 0
        batch_times = []
        start_time = time.time()
        for batch_idx, batch_data in enumerate(dataloader):
            batch_start_time = time.time()
            if isinstance(batch_data, (list, tuple)):
                data, targets = batch_data[:2]
            else:
                data, targets = batch_data, None
            data = data.to(self.device)
            if targets is not None:
                targets = targets.to(self.device)
            optimizer.zero_grad()
            outputs = model(data)
            if isinstance(criterion, dict):
                total_loss = 0
                for loss_name, loss_fn in criterion.items():
                    if loss_name == 'total':
                        continue
                    loss_value = loss_fn(outputs, targets)
                    total_loss += loss_value
                    running_losses[loss_name] += loss_value.item() * data.size(0)
                loss = total_loss
                running_losses['total'] += total_loss.item() * data.size(0)
            else:
                loss = criterion(outputs, targets)
                running_losses['total'] += loss.item() * data.size(0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * data.size(0)
            total_samples += data.size(0)
            batch_times.append(time.time() - batch_start_time)
            if progress_callback and batch_idx % log_interval == 0:
                progress_callback({'epoch': epoch, 'batch': batch_idx + 1, 'total_batches': len(dataloader),
                                   'progress': (batch_idx + 1) / len(dataloader), 'loss': loss.item()})
        epoch_time = time.time() - start_time
        metrics = {'loss': running_loss / total_samples, 'epoch_time': epoch_time,
                   'avg_batch_time': np.mean(batch_times), 'samples_per_sec': total_samples / epoch_time}
        for loss_name, loss_value in running_losses.items():
            metrics[f'{loss_name}_loss'] = loss_value / total_samples
        return metrics

    def validate_epoch(self, model: nn.Module, dataloader: DataLoader,
                      criterion: nn.Module = None, compute_metrics: bool = True,
                      num_classes: int = 8) -> Dict[str, float]:
        model.eval()
        if hasattr(dataloader, '__len__') and len(dataloader) == 0:
            m = {'val_time': 0.0, 'samples_per_sec': 0.0}
            if criterion is not None:
                m['val_loss'] = 0.0
            if compute_metrics:
                m.update({'val_acc': 0.0, 'val_auc': 0.0, 'val_sen': 0.0, 'val_spe': 0.0})
            return m
        running_loss = 0.0
        total_samples = 0
        calc = MetricsCalculator()
        start_time = time.time()
        with torch.no_grad():
            for batch_data in dataloader:
                if isinstance(batch_data, (list, tuple)):
                    data, targets = batch_data[:2]
                else:
                    data, targets = batch_data, None
                data = data.to(self.device)
                if targets is not None:
                    targets = targets.to(self.device)
                outputs = model(data)
                if criterion is not None and targets is not None:
                    if isinstance(criterion, dict):
                        loss = sum(loss_fn(outputs, targets) for name, loss_fn in criterion.items() if name != 'total')
                    else:
                        loss = criterion(outputs, targets)
                    running_loss += loss.item() * data.size(0)
                if compute_metrics and targets is not None:
                    out = outputs.get('logits', outputs) if isinstance(outputs, dict) else outputs
                    calc.update(out, targets)
                total_samples += data.size(0)
        val_time = time.time() - start_time
        metrics = {'val_time': val_time, 'samples_per_sec': total_samples / val_time if val_time > 0 else 0}
        if criterion is not None and total_samples > 0:
            metrics['val_loss'] = running_loss / total_samples
        if compute_metrics:
            m = calc.get_all_metrics(num_classes)
            metrics['val_acc'] = m.get('ACC', 0.0)
            metrics['val_auc'] = m.get('AUC', 0.0)
            metrics['val_sen'] = m.get('SEN', 0.0)
            metrics['val_spe'] = m.get('SPE', 0.0)
        return metrics

    def train_model(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                   criterion: nn.Module, optimizer: torch.optim.Optimizer,
                   scheduler: torch.optim.lr_scheduler._LRScheduler = None,
                   num_epochs: int = 100, save_dir: str = None, save_interval: int = 10,
                   val_interval: int = 1, early_stopping_patience: int = None,
                   progress_callback: Callable = None, checkpoint_callback: Callable = None,
                   num_classes: int = 8) -> Dict[str, List[float]]:
        history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_auc': [], 'val_sen': [], 'val_spe': [],
                   'learning_rates': [], 'epoch_times': []}
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_epoch(model, train_loader, criterion, optimizer, epoch, num_epochs, progress_callback)
            history['train_loss'].append(train_metrics['loss'])
            history['epoch_times'].append(train_metrics['epoch_time'])
            history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            val_metrics = {}
            if epoch % val_interval == 0:
                val_metrics = self.validate_epoch(model, val_loader, criterion, True, num_classes)
                history['val_loss'].append(val_metrics.get('val_loss', 0.0))
                history['val_acc'].append(val_metrics.get('val_acc', 0.0))
                history['val_auc'].append(val_metrics.get('val_auc', 0.0))
                history['val_sen'].append(val_metrics.get('val_sen', 0.0))
                history['val_spe'].append(val_metrics.get('val_spe', 0.0))
                if val_metrics.get('val_acc', 0) > best_val_acc:
                    best_val_acc = val_metrics['val_acc']
                    best_model_state = model.state_dict().copy()
                    patience_counter = 0
                    if save_dir:
                        torch.save({'epoch': epoch, 'model_state_dict': best_model_state, 'optimizer_state_dict': optimizer.state_dict(),
                                    'val_acc': best_val_acc, 'history': history}, os.path.join(save_dir, 'best_model.pth'))
                elif early_stopping_patience is not None:
                    patience_counter += 1
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics.get('val_loss', train_metrics['loss']))
                else:
                    scheduler.step()
            if save_dir and epoch % save_interval == 0:
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict() if scheduler else None, 'history': history},
                           os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth'))
            if checkpoint_callback and val_metrics:
                checkpoint_callback({'epoch': epoch, 'train_metrics': train_metrics, 'val_metrics': val_metrics, 'history': history, 'best_val_acc': best_val_acc})
            if early_stopping_patience is not None and patience_counter >= early_stopping_patience:
                break
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        return history

    def compute_class_weights(self, targets: List[int], num_classes: int) -> torch.Tensor:
        class_counts = torch.zeros(num_classes)
        for t in targets:
            class_counts[t] += 1
        total = len(targets)
        w = total / (num_classes * class_counts)
        w[class_counts == 0] = 0
        return w

    def save_training_log(self, history: Dict[str, List[float]], log_path: str, config: Dict[str, Any] = None):
        import json
        log_data = {'timestamp': datetime.now().isoformat(), 'history': history, 'config': config or {},
                    'final_metrics': {'best_val_acc': max(history.get('val_acc', [0])),
                                     'final_train_loss': history.get('train_loss', [0])[-1] if history.get('train_loss') else 0,
                                     'total_epochs': len(history.get('train_loss', [])),
                                     'total_training_time': sum(history.get('epoch_times', []))}}
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
