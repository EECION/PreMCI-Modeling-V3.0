# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report
from typing import Dict, List, Tuple, Optional, Any, Union
import pandas as pd
from collections import defaultdict
import cv2
from PIL import Image
import logging

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class TrainingVisualizer:

    def __init__(self, figsize=(12, 8), save_dir="./visualizations"):
        self.figsize = figsize
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)
        
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def plot_training_curves(self, history: Dict[str, List[float]], 
                           save_path: str = None, show: bool = True) -> Figure:
        """
        Plot training curves
        
        Args:
            history: Training history data
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        fig.suptitle('Training Process Monitoring', fontsize=16, fontweight='bold')
        
        ax1 = axes[0, 0]
        if 'train_loss' in history:
            epochs = range(1, len(history['train_loss']) + 1)
            ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
            
        if 'val_loss' in history:
            val_epochs = range(1, len(history['val_loss']) + 1)
            ax1.plot(val_epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
            
        ax1.set_title('Loss Curves')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[0, 1]
        if 'val_acc' in history:
            val_epochs = range(1, len(history['val_acc']) + 1)
            ax2.plot(val_epochs, history['val_acc'], 'g-', label='ACC', linewidth=2)
        if 'val_auc' in history:
            val_epochs = range(1, len(history['val_auc']) + 1)
            ax2.plot(val_epochs, history['val_auc'], 'm-', label='AUC', linewidth=2)
        if 'val_spe' in history:
            val_epochs = range(1, len(history['val_spe']) + 1)
            ax2.plot(val_epochs, history['val_spe'], 'c-', label='SPE', linewidth=2)
        if 'val_sen' in history:
            val_epochs = range(1, len(history['val_sen']) + 1)
            ax2.plot(val_epochs, history['val_sen'], 'y-', label='SEN', linewidth=2)
        ax2.set_title('Evaluation Metrics')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        if 'learning_rates' in history:
            epochs = range(1, len(history['learning_rates']) + 1)
            ax3.semilogy(epochs, history['learning_rates'], 'orange', linewidth=2)
            ax3.set_title('Learning Rate Changes')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate (log scale)')
            ax3.grid(True, alpha=0.3)
            
        ax4 = axes[1, 1]
        if 'epoch_times' in history:
            epochs = range(1, len(history['epoch_times']) + 1)
            ax4.plot(epochs, history['epoch_times'], 'purple', linewidth=2)
            ax4.set_title('Training Time per Epoch')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Time (seconds)')
            ax4.grid(True, alpha=0.3)
            
            avg_time = np.mean(history['epoch_times'])
            ax4.axhline(y=avg_time, color='red', linestyle='--', 
                       label=f'Average: {avg_time:.2f}s')
            ax4.legend()
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Training curves saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
    def plot_attention_heatmap(self, attention_weights: np.ndarray,
                              save_name: str = "attention_heatmap.png",
                              title: str = "Attention Weight Heatmap") -> str:
        """
        Plot attention weight heatmap
        
        Args:
            attention_weights: Attention weight matrix (H, W) or (N, H, W)
            save_name: Save filename
            title: Chart title
            
        Returns:
            Saved file path
        """
        if attention_weights.ndim == 3:
            attention_weights = np.mean(attention_weights, axis=0)
            
        plt.figure(figsize=(10, 8))
        sns.heatmap(attention_weights, cmap='YlOrRd', cbar_kws={'label': 'Attention Weight'})
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Position', fontsize=12)
        plt.ylabel('Position', fontsize=12)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    def plot_class_distribution(self, labels: np.ndarray,
                              class_names: List[str],
                              save_name: str = "class_distribution.png") -> str:
        """
        Plot class distribution chart
        
        Args:
            labels: Label array
            class_names: Class name list
            save_name: Save filename
            
        Returns:
            Saved file path
        """
        unique, counts = np.unique(labels, return_counts=True)
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(unique)), counts, color=plt.cm.Set3(np.linspace(0, 1, len(unique))))
        
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=10)
        
        plt.title('Class Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Sample Count', fontsize=12)
        plt.xticks(range(len(unique)), [class_names[i] for i in unique], rotation=45)
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    def create_training_summary(self, metrics: Dict, config: Dict,
                              save_name: str = "training_summary.png") -> str:
        """
        Create training summary chart
        
        Args:
            metrics: Training metrics dictionary
            config: Training configuration dictionary
            save_name: Save filename
            
        Returns:
            Saved file path
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        epochs = range(1, len(metrics['train_loss']) + 1)
        ax1.plot(epochs, metrics['train_loss'], 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, metrics['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_title('Loss Curves', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(epochs, metrics['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, metrics['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_title('Accuracy Curves', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3.axis('off')
        config_text = [
            f"Backbone: {config.get('backbone', 'N/A')}",
            f"Batch Size: {config.get('batch_size', 'N/A')}",
            f"Learning Rate: {config.get('lr', 'N/A')}",
            f"Epochs: {config.get('epochs', 'N/A')}",
            f"Optimizer: {config.get('optimizer', 'N/A')}",
            f"Scheduler: {config.get('scheduler', 'N/A')}",
            "",
            "Loss Weights:",
            f"  λ₁ (In-Modal): {config.get('lambda_in', 'N/A')}",
            f"  λ₂ (Cross-Modal): {config.get('lambda_cross', 'N/A')}",
            f"  λ₃ (Hybrid): {config.get('lambda_hybrid', 'N/A')}",
            f"  λ₄ (Single): {config.get('lambda_single', 'N/A')}",
            f"  λ₅ (Causal): {config.get('lambda_causal', 'N/A')}"
        ]
        ax3.text(0.1, 0.9, '\n'.join(config_text), transform=ax3.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        ax3.set_title('Training Configuration', fontsize=14, fontweight='bold')
        
        ax4.axis('off')
        final_metrics = [
            f"Final Training Loss: {metrics['train_loss'][-1]:.4f}",
            f"Final Validation Loss: {metrics['val_loss'][-1]:.4f}",
            f"Final Training Accuracy: {metrics['train_acc'][-1]:.4f}",
            f"Final Validation Accuracy: {metrics['val_acc'][-1]:.4f}",
            f"Best Validation Accuracy: {max(metrics['val_acc']):.4f}",
            f"Best Epoch: {np.argmax(metrics['val_acc']) + 1}",
            "",
            f"Total Training Time: {metrics.get('total_time', 'N/A')}",
            f"Average Epoch Time: {metrics.get('avg_epoch_time', 'N/A')}"
        ]
        ax4.text(0.1, 0.9, '\n'.join(final_metrics), transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        ax4.set_title('Training Results', fontsize=14, fontweight='bold')
        
        plt.suptitle('CIRL Training Summary', fontsize=18, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_loss_components(self, history: Dict[str, List[float]], 
                           save_path: str = None, show: bool = True) -> Figure:
        """
        Plot loss component decomposition chart
        
        Args:
            history: Training history data
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        loss_components = []
        for key in history.keys():
            if key.endswith('_loss') and key != 'val_loss':
                loss_components.append(key)
                
        if not loss_components:
            self.logger.warning("No loss component data found")
            return None
            
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for loss_name in loss_components:
            if loss_name in history:
                epochs = range(1, len(history[loss_name]) + 1)
                display_name = loss_name.replace('_loss', '').replace('_', ' ').title()
                ax.plot(epochs, history[loss_name], label=display_name, linewidth=2)
                
        ax.set_title('Loss Component Decomposition', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Loss component chart saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
class FeatureVisualizer:
    """
    Feature Visualizer
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
    def plot_tsne(self, features: np.ndarray, labels: np.ndarray, 
                  class_names: List[str] = None, perplexity: int = 30,
                  save_path: str = None, show: bool = True) -> Figure:
        """
        Plot t-SNE visualization
        
        Args:
            features: Feature matrix (N, D)
            labels: Label array (N,)
            class_names: Class name list
            perplexity: t-SNE perplexity parameter
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        self.logger.info(f"Starting t-SNE calculation, feature dimensions: {features.shape}")
        
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        features_2d = tsne.fit_transform(features)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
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
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"t-SNE plot saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
    def plot_pca(self, features: np.ndarray, labels: np.ndarray,
                 class_names: List[str] = None, n_components: int = 2,
                 save_path: str = None, show: bool = True) -> Figure:
        """
        Plot PCA visualization
        
        Args:
            features: Feature matrix (N, D)
            labels: Label array (N,)
            class_names: Class name list
            n_components: Number of PCA components
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        pca = PCA(n_components=n_components)
        features_pca = pca.fit_transform(features)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            label_name = class_names[label] if class_names else f'Class {label}'
            
            ax.scatter(features_pca[mask, 0], features_pca[mask, 1], 
                      c=[colors[i]], label=label_name, alpha=0.7, s=50)
                      
        explained_var = pca.explained_variance_ratio_
        ax.set_title(f'PCA Feature Visualization\n(PC1: {explained_var[0]:.2%}, PC2: {explained_var[1]:.2%})', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(f'PC1 ({explained_var[0]:.2%})')
        ax.set_ylabel(f'PC2 ({explained_var[1]:.2%})')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"PCA plot saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: List[str] = None, normalize: bool = True,
                            save_path: str = None, show: bool = True) -> Figure:
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Class name list
            normalize: Whether to normalize
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        if class_names is None:
            class_names = [f'Class {i}' for i in range(len(cm))]
            
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               title='Confusion Matrix' + (' (Normalized)' if normalize else ''),
               ylabel='True Label',
               xlabel='Predicted Label')
               
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                rotation_mode="anchor")
                
        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], fmt),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black")
                       
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Confusion matrix saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
class RetrievalVisualizer:
    """
    Retrieval Results Visualizer
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
    def plot_retrieval_results(self, query_image: np.ndarray, 
                             retrieved_images: List[np.ndarray],
                             similarities: List[float],
                             labels: List[str] = None,
                             top_k: int = 10,
                             save_path: str = None, 
                             show: bool = True) -> Figure:
        """
        Plot retrieval results
        
        Args:
            query_image: Query image
            retrieved_images: List of retrieved images
            similarities: List of similarity scores
            labels: Label list
            top_k: Show top k results
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        top_k = min(top_k, len(retrieved_images))
        
        cols = min(6, top_k + 1)  # +1 for query image
        rows = (top_k + cols) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.5))
        if rows == 1:
            axes = axes.reshape(1, -1)
            
        ax = axes[0, 0]
        ax.imshow(query_image)
        ax.set_title('Query Image', fontweight='bold', color='red')
        ax.axis('off')
        
        for i in range(top_k):
            row = (i + 1) // cols
            col = (i + 1) % cols
            
            if row < rows and col < cols:
                ax = axes[row, col]
                ax.imshow(retrieved_images[i])
                
                title = f'#{i+1}\nSimilarity: {similarities[i]:.3f}'
                if labels and i < len(labels):
                    title += f'\n{labels[i]}'
                    
                ax.set_title(title, fontsize=10)
                ax.axis('off')
                
        for i in range(top_k + 1, rows * cols):
            row = i // cols
            col = i % cols
            if row < rows and col < cols:
                axes[row, col].axis('off')
                
        plt.suptitle('Retrieval Results Visualization', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Retrieval results plot saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
    def plot_precision_recall_curve(self, precisions: List[float], 
                                   recalls: List[float],
                                   save_path: str = None, 
                                   show: bool = True) -> Figure:
        """
        Plot precision-recall curve
        
        Args:
            precisions: Precision list
            recalls: Recall list
            save_path: Save path
            show: Whether to display the image
            
        Returns:
            matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(recalls, precisions, 'b-', linewidth=2, label='PR Curve')
        ax.fill_between(recalls, precisions, alpha=0.3)
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        auc = np.trapz(precisions, recalls)
        ax.text(0.6, 0.2, f'AUC = {auc:.3f}', fontsize=12, 
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
               
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"PR curve saved to: {save_path}")
            
        if show:
            plt.show()
            
        return fig
        
class QtVisualizationWidget(FigureCanvas):
    """
    Qt Visualization Widget
    For embedding matplotlib charts in GUI
    """
    
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        
        self.fig.patch.set_facecolor('white')
        
    def clear_plot(self):
        """Clear plot"""
        self.fig.clear()
        self.draw()
        
    def plot_training_curves(self, history: Dict[str, List[float]]):
        """Plot training curves"""
        self.fig.clear()
        
        ax1 = self.fig.add_subplot(221)
        ax2 = self.fig.add_subplot(222)
        ax3 = self.fig.add_subplot(223)
        ax4 = self.fig.add_subplot(224)
        
        if 'train_loss' in history:
            epochs = range(1, len(history['train_loss']) + 1)
            ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
            
        if 'val_loss' in history:
            val_epochs = range(1, len(history['val_loss']) + 1)
            ax1.plot(val_epochs, history['val_loss'], 'r-', label='Validation Loss')
            
        ax1.set_title('Loss Curves')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        if 'val_acc' in history:
            val_epochs = range(1, len(history['val_acc']) + 1)
            ax2.plot(val_epochs, history['val_acc'], 'g-', label='ACC')
        if 'val_auc' in history:
            val_epochs = range(1, len(history['val_auc']) + 1)
            ax2.plot(val_epochs, history['val_auc'], 'm-', label='AUC')
        ax2.set_title('Evaluation Metrics')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        if 'learning_rates' in history:
            epochs = range(1, len(history['learning_rates']) + 1)
            ax3.semilogy(epochs, history['learning_rates'], 'orange')
            ax3.set_title('Learning Rate')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('LR (log)')
            ax3.grid(True, alpha=0.3)
            
        if 'epoch_times' in history:
            epochs = range(1, len(history['epoch_times']) + 1)
            ax4.plot(epochs, history['epoch_times'], 'purple')
            ax4.set_title('Training Time')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Time (s)')
            ax4.grid(True, alpha=0.3)
            
        self.fig.tight_layout()
        self.draw()
        
if __name__ == "__main__":
    history = {
        'train_loss': [0.8, 0.6, 0.4, 0.3, 0.25, 0.2],
        'val_loss': [0.7, 0.55, 0.45, 0.35, 0.3, 0.25],
        'val_acc': [0.1, 0.2, 0.35, 0.45, 0.5, 0.55],
        'val_auc': [0.15, 0.25, 0.4, 0.5, 0.55, 0.6],
        'learning_rates': [0.001, 0.001, 0.0005, 0.0005, 0.0001, 0.0001],
        'epoch_times': [120, 115, 118, 122, 119, 121]
    }
    
    visualizer = TrainingVisualizer()
    visualizer.plot_training_curves(history, show=True)
    
    feature_viz = FeatureVisualizer()
    
    np.random.seed(42)
    features = np.random.randn(200, 64)
    labels = np.random.randint(0, 8, 200)
    class_names = [f'Class{i}' for i in range(8)]
    
    feature_viz.plot_tsne(features, labels, class_names, show=True)
    
    print("Visualization test completed")


VisualizationManager = TrainingVisualizer