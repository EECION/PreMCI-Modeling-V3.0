# -*- coding: utf-8 -*-

import os
import time
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QPushButton, QComboBox,
    QScrollArea, QSplitter, QTabWidget, QMessageBox,
    QProgressBar, QCheckBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QPixmap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns
from sklearn.metrics import confusion_matrix

from ..utils.visualization_utils import VisualizationManager, TrainingVisualizer, FeatureVisualizer

class VisualizationWindow(QWidget):

    def __init__(self):
        super().__init__()
        self.viz_manager = VisualizationManager("./visualizations")
        self.training_visualizer = TrainingVisualizer()
        self.feature_visualizer = FeatureVisualizer()
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'val_auc': [],
            'val_spe': [],
            'val_sen': [],
            'loss_components': {
                'loss_in': [],
                'loss_cross_m1': [],
                'loss_cross_m2': [],
                'loss_hybrid': [],
                'loss_single_m1': [],
                'loss_single_m2': [],
                'loss_causal_m1': [],
                'loss_causal_m2': []
            }
        }
        
        self.current_charts = {
            'training_curves': None,
            'confusion_matrix': None,
            'tsne_plot': None,
            'training_summary': None
        }
        
        self.init_ui()
        
    def init_ui(self):
        """Initialize user interface"""
        layout = QVBoxLayout()
        
        progress_panel = self.create_progress_panel()
        layout.addWidget(progress_panel)
        
        self.tab_widget = QTabWidget()
        
        training_curves_tab = self.create_training_curves_tab()
        self.tab_widget.addTab(training_curves_tab, "📈 Training Curves")
        
        feature_viz_tab = self.create_feature_visualization_tab()
        self.tab_widget.addTab(feature_viz_tab, "🎯 Feature Visualization")
        
        layout.addWidget(self.tab_widget)
        self.setLayout(layout)
        
    def create_progress_panel(self):
        """Create training progress panel"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        progress_group = QGroupBox("Training Progress")
        progress_layout = QVBoxLayout()
        
        self.overall_progress_label = QLabel("Waiting to start training...")
        progress_layout.addWidget(self.overall_progress_label)
        
        self.overall_progress_bar = QProgressBar()
        self.overall_progress_bar.setVisible(False)
        progress_layout.addWidget(self.overall_progress_bar)
        
        self.epoch_progress_label = QLabel("")
        progress_layout.addWidget(self.epoch_progress_label)
        
        self.epoch_progress_bar = QProgressBar()
        self.epoch_progress_bar.setVisible(False)
        progress_layout.addWidget(self.epoch_progress_bar)
        
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        
        widget.setLayout(layout)
        return widget
        
    def create_training_curves_tab(self):
        """Create training curves tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        loss_group = QGroupBox("Loss Curves")
        loss_layout = QVBoxLayout()
        
        controls_row = QHBoxLayout()
        self.show_total_loss_check = QCheckBox("Total Loss")
        self.show_total_loss_check.setChecked(True)
        self.show_loss_in = QCheckBox("loss_in")
        self.show_loss_cross_m1 = QCheckBox("loss_cross_m1")
        self.show_loss_cross_m2 = QCheckBox("loss_cross_m2")
        self.show_loss_hybrid = QCheckBox("loss_hybrid")
        self.show_loss_single_m1 = QCheckBox("loss_single_m1")
        self.show_loss_single_m2 = QCheckBox("loss_single_m2")
        self.show_loss_causal_m1 = QCheckBox("loss_causal_m1")
        self.show_loss_causal_m2 = QCheckBox("loss_causal_m2")
        for cb in [self.show_loss_in, self.show_loss_cross_m1, self.show_loss_cross_m2, self.show_loss_hybrid,
                   self.show_loss_single_m1, self.show_loss_single_m2, self.show_loss_causal_m1, self.show_loss_causal_m2]:
            cb.setChecked(True)
        for cb in [self.show_total_loss_check, self.show_loss_in, self.show_loss_cross_m1, self.show_loss_cross_m2,
                   self.show_loss_hybrid, self.show_loss_single_m1, self.show_loss_single_m2,
                   self.show_loss_causal_m1, self.show_loss_causal_m2]:
            controls_row.addWidget(cb)
        controls_row.addStretch()
        loss_layout.addLayout(controls_row)
        
        self.loss_figure = Figure(figsize=(12, 6))
        self.loss_canvas = FigureCanvas(self.loss_figure)
        loss_layout.addWidget(self.loss_canvas)
        loss_group.setLayout(loss_layout)
        
        splitter.addWidget(loss_group)
        
        metrics_group = QGroupBox("Evaluation Metrics Curves")
        metrics_layout = QVBoxLayout()
        
        self.metrics_figure = Figure(figsize=(12, 6))
        self.metrics_canvas = FigureCanvas(self.metrics_figure)
        metrics_layout.addWidget(self.metrics_canvas)
        metrics_group.setLayout(metrics_layout)
        
        splitter.addWidget(metrics_group)
        
        splitter.setSizes([400, 400])
        
        layout.addWidget(splitter)
        widget.setLayout(layout)
        
        self.init_empty_training_chart()
        
        return widget
        
    def create_feature_visualization_tab(self):
        """Create feature visualization tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        tsne_group = QGroupBox("t-SNE Feature Distribution")
        tsne_layout = QVBoxLayout()
        
        self.tsne_figure = Figure(figsize=(10, 6))
        self.tsne_canvas = FigureCanvas(self.tsne_figure)
        tsne_layout.addWidget(self.tsne_canvas)
        tsne_group.setLayout(tsne_layout)
        
        splitter.addWidget(tsne_group)
        
        confusion_group = QGroupBox("Confusion Matrix")
        confusion_layout = QVBoxLayout()
        
        self.confusion_figure = Figure(figsize=(8, 6))
        self.confusion_canvas = FigureCanvas(self.confusion_figure)
        confusion_layout.addWidget(self.confusion_canvas)
        confusion_group.setLayout(confusion_layout)
        
        splitter.addWidget(confusion_group)
        
        layout.addWidget(splitter)
        widget.setLayout(layout)
        
        self.init_empty_feature_charts()
        
        return widget
        

    def append_epoch_metrics(self, epoch_metrics: dict):
        try:
            if not isinstance(epoch_metrics, dict):
                return
            for k in ('train_loss', 'val_loss', 'train_acc', 'val_acc'):
                if k in epoch_metrics and isinstance(epoch_metrics[k], (int, float)):
                    self.history[k].append(epoch_metrics[k])
            for src, dst in (('val_auc','val_auc'), ('val_spe','val_spe'), ('val_sen','val_sen')):
                v = epoch_metrics.get(src, None)
                if isinstance(v, (int, float)):
                    self.history[dst].append(v)
                else:
                    if len(self.history['train_loss']) > len(self.history[dst]):
                        self.history[dst].append(None)
            lcf = epoch_metrics.get('loss_components_fine') or {}
            for key in self.history['loss_components'].keys():
                val = lcf.get(key, None)
                if isinstance(val, (int, float)):
                    self.history['loss_components'][key].append(val)
                else:
                    if len(self.history['train_loss']) > len(self.history['loss_components'][key]):
                        self.history['loss_components'][key].append(None)
            metrics_for_plot = {
                'train_loss': self.history['train_loss'],
                'val_loss': self.history['val_loss'],
                'train_acc': self.history['train_acc'],
                'val_acc': self.history['val_acc'],
                'val_auc': self.history['val_auc'],
                'val_spe': self.history['val_spe'],
                'val_sen': self.history['val_sen'],
                'loss_components': self.history['loss_components'],
            }
            self.update_training_curves(metrics_for_plot)
        except Exception as e:
            print(f"append_epoch_metrics failed: {e}")
    
    def on_epoch_finished(self, epoch: int, metrics: dict):
        """Slot connected to TrainingWorker.epoch_finished"""
        self.append_epoch_metrics(metrics)

        
    def init_empty_training_chart(self):
        """Initialize empty training curve charts"""
        self.loss_figure.clear()
        ax1 = self.loss_figure.add_subplot(111)
        ax1.text(0.5, 0.5, 'Waiting for training data...\nReal-time curves will be displayed after training starts', 
                ha='center', va='center', transform=ax1.transAxes, 
                fontsize=14, color='gray')
        ax1.set_title('Loss Curves (5 Loss Components + Total Loss)', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss Value')
        ax1.grid(True, alpha=0.3)
        self.loss_canvas.draw()
        
        self.metrics_figure.clear()
        ax2 = self.metrics_figure.add_subplot(111)
        ax2.text(0.5, 0.5, 'Waiting for training data...\nReal-time curves will be displayed after training starts', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=14, color='gray')
        ax2.set_title('Evaluation Metrics (ACC / AUC / SPE / SEN)', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Metric Value')
        ax2.grid(True, alpha=0.3)
        self.metrics_canvas.draw()
        
    def init_empty_feature_charts(self):
        """Initialize empty feature charts"""
        self.tsne_figure.clear()
        ax1 = self.tsne_figure.add_subplot(111)
        ax1.text(0.5, 0.5, 'Waiting for feature data...\nFeature distribution will be displayed after training completion', 
                ha='center', va='center', transform=ax1.transAxes, 
                fontsize=12, color='gray')
        ax1.set_title('t-SNE Feature Distribution', fontsize=14, fontweight='bold')
        self.tsne_canvas.draw()
        
        self.confusion_figure.clear()
        ax2 = self.confusion_figure.add_subplot(111)
        ax2.text(0.5, 0.5, 'Waiting for evaluation results...\nConfusion matrix will be displayed after testing completion', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=12, color='gray')
        ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        self.confusion_canvas.draw()
        

        
    def update_training_curves(self, metrics):
        """Update training curves"""
        try:
            self.loss_figure.clear()
            ax1 = self.loss_figure.add_subplot(111)
            
            _len = 0
            if metrics.get('val_loss'):
                _len = len(metrics['val_loss'])
            elif metrics.get('train_loss'):
                _len = len(metrics['train_loss'])
            else:
                _lc = metrics.get('loss_components', {})
                if isinstance(_lc, dict):
                    for _k, _v in _lc.items():
                        if _v:
                            _len = max(_len, len(_v))
            epochs = range(1, _len + 1)
            
            if epochs:
                if self.show_total_loss_check.isChecked():
                    if 'train_loss' in metrics:
                        ax1.plot(epochs, metrics['train_loss'], 'b-', label='Training Total Loss', linewidth=2)
                    if 'val_loss' in metrics:
                        ax1.plot(epochs, metrics['val_loss'], 'r-', label='Validation Total Loss', linewidth=2)
                
                loss_components = metrics.get('loss_components', {})
                component_order = [
                    ('loss_in', self.show_loss_in, 'orange'),
                    ('loss_cross_m1', self.show_loss_cross_m1, 'green'),
                    ('loss_cross_m2', self.show_loss_cross_m2, 'purple'),
                    ('loss_hybrid', self.show_loss_hybrid, 'brown'),
                    ('loss_single_m1', self.show_loss_single_m1, 'pink'),
                    ('loss_single_m2', self.show_loss_single_m2, '#8888ff'),
                    ('loss_causal_m1', self.show_loss_causal_m1, '#ff8888'),
                    ('loss_causal_m2', self.show_loss_causal_m2, '#88aa88'),
                ]
                import numpy as _np
                for name, checkbox, color in component_order:
                    values = loss_components.get(name)
                    if not checkbox.isChecked():
                        continue
                    if not values:
                        y = [_np.nan for _ in epochs]
                        ax1.plot(epochs, y, '--', color=color, label=name, linewidth=1.5, alpha=0.9)
                        continue
                    y = list(values)
                    if len(y) < len(epochs):
                        y = y + [_np.nan] * (len(epochs) - len(y))
                    elif len(y) > len(epochs):
                        y = y[:len(epochs)]
                    y = [_np.nan if (v is None) else v for v in y]
                    ax1.plot(epochs, y, '--', color=color, label=name, linewidth=1.5, alpha=0.9)
                
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss Value')
                ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax1.grid(True, alpha=0.3)
            
            ax1.set_title('Loss Curves (Selected Loss Components + Total Loss)', fontsize=14, fontweight='bold')
            self.loss_figure.tight_layout()
            self.loss_canvas.draw()
            
            self.metrics_figure.clear()
            ax2 = self.metrics_figure.add_subplot(111)
            
            if epochs:
                metric_names = ['acc', 'auc', 'spe', 'sen']
                metric_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']
                for metric_name, color in zip(metric_names, metric_colors):
                    val_key = f'val_{metric_name}'
                    if metrics.get(val_key) is None:
                        continue
                    y = list(metrics[val_key])
                    if len(y) < len(epochs):
                        y = y + [None] * (len(epochs) - len(y))
                    elif len(y) > len(epochs):
                        y = y[:len(epochs)]
                    import numpy as _np
                    y = [_np.nan if (v is None) else v for v in y]
                    ax2.plot(epochs, y, '-', color=color,
                             label=f'Val {metric_name.upper()}', linewidth=2, alpha=0.9)
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Metric Value')
                ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax2.grid(True, alpha=0.3)
            ax2.set_title('Evaluation Metrics (ACC / AUC / SPE / SEN)', fontsize=14, fontweight='bold')
            self.metrics_figure.tight_layout()
            self.metrics_canvas.draw()
            
        except Exception as e:
            print(f"Failed to update training curves: {str(e)}")
            
    def update_training_plots(self, train_loss, val_loss, train_acc, val_acc):
        """Backward-compatible alias: accept separate series and route to update_training_curves"""
        try:
            metrics = {
                'train_loss': list(train_loss) if train_loss is not None else [],
                'val_loss': list(val_loss) if val_loss is not None else [],
                'train_acc': list(train_acc) if train_acc is not None else [],
                'val_acc': list(val_acc) if val_acc is not None else [],
            }
            self.update_training_curves(metrics)
        except Exception as e:
            print(f"Failed to update training plots: {str(e)}")

    def update_tsne_plot(self, features, labels, class_names=None):
        """Update t-SNE plot"""
        try:
            self.tsne_figure.clear()
            
            fig = self.feature_visualizer.plot_tsne(
                features, labels, class_names or [], show=False
            )
            
            ax = self.tsne_figure.add_subplot(111)
            
            from sklearn.manifold import TSNE
            import numpy as np
            
            tsne = TSNE(n_components=2, perplexity=30, random_state=42)
            features_2d = tsne.fit_transform(features)
            
            unique_labels = np.unique(labels)
            colors = plt.get_cmap('tab10')(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                label_name = class_names[label] if class_names else f'Class {label}'
                
                ax.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                          c=[colors[i]], label=label_name, alpha=0.7, s=50)
                          
            ax.set_title('t-SNE Feature Visualization', fontsize=14, fontweight='bold')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            
            self.tsne_figure.tight_layout()
            self.tsne_canvas.draw()
            
        except Exception as e:
            print(f"Failed to update t-SNE plot: {str(e)}")
            
    def update_confusion_matrix(self, y_true, y_pred, class_names=None):
        """Update confusion matrix"""
        try:
            self.confusion_figure.clear()
            ax = self.confusion_figure.add_subplot(111)
            
            cm = confusion_matrix(y_true, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=(class_names if class_names is not None else 'auto'),
                       yticklabels=(class_names if class_names is not None else 'auto'))
            ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
            ax.set_xlabel('Predicted Class')
            ax.set_ylabel('True Class')
            
            self.confusion_canvas.draw()
            
        except Exception as e:
            print(f"Failed to update confusion matrix: {str(e)}")
            

            

        
    def on_training_started(self):
        """Handle training start"""
        self.clear_all_charts()
        
    def on_training_finished(self):
        """Handle training completion"""
        self.overall_progress_label.setText("Training Completed")
        self.epoch_progress_label.setText("")
        self.overall_progress_bar.setVisible(False)
        self.epoch_progress_bar.setVisible(False)

    def show_training_summary(self, metrics: dict) -> None:
        try:
            pass
        except Exception:
            pass
    
    def update_training_progress(self, current_epoch, total_epochs, epoch_progress=None, 
                               estimated_time=None, elapsed_time=None):
        """Update training progress"""
        if total_epochs > 0:
            overall_progress = int((current_epoch / total_epochs) * 100)
            self.overall_progress_bar.setValue(overall_progress)
            self.overall_progress_bar.setVisible(True)
            
            progress_text = f"Training Progress: {current_epoch}/{total_epochs} epochs ({overall_progress}%)"
            if estimated_time:
                progress_text += f" | Estimated Remaining: {estimated_time}"
            if elapsed_time:
                progress_text += f" | Elapsed Time: {elapsed_time}"
            
            self.overall_progress_label.setText(progress_text)
        
        if epoch_progress is not None:
            self.epoch_progress_bar.setValue(int(epoch_progress))
            self.epoch_progress_bar.setVisible(True)
            self.epoch_progress_label.setText(f"Current Epoch Progress: {int(epoch_progress)}%")
        else:
            self.epoch_progress_label.setText(f"Training Epoch {current_epoch}...")
    
    def start_training_progress(self, total_epochs: int) -> None:
        """Initialize progress display when training starts"""
        self.overall_progress_label.setText("Initializing training...")
        self.overall_progress_bar.setMaximum(100)
        self.overall_progress_bar.setValue(0)
        self.overall_progress_bar.setVisible(True)
        
        self.epoch_progress_label.setText("Preparing to start epoch 1...")
        self.epoch_progress_bar.setMaximum(100)
        self.epoch_progress_bar.setValue(0)
        self.epoch_progress_bar.setVisible(True)