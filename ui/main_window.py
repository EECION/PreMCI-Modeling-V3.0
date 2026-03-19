#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import json
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QLineEdit, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QPushButton, QFileDialog,
    QTextEdit, QProgressBar, QMessageBox, QSplitter
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QFont

from ..utils.config_utils import ConfigManager
from ..core.checkpoint_manager import CheckpointManager

class MainTrainingWindow(QWidget):

    
    training_started = pyqtSignal(dict)  # Training start signal, passes configuration parameters
    training_stopped = pyqtSignal()  # Training stop signal
    
    def __init__(self):
        super().__init__()
        self.config_manager = ConfigManager()
        self.checkpoint_manager = CheckpointManager()
        
        self.is_training = False
        
        self.init_ui()
        self.load_default_config()
        
        self.system_info_timer = QTimer()
        self.system_info_timer.timeout.connect(self.update_system_info)
        self.system_info_timer.start(2000)  # Update every 2 seconds
        
    def init_ui(self):
        """Initialize user interface"""
        layout = QHBoxLayout()
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_widget = self.create_config_panel()
        splitter.addWidget(left_widget)
        
        right_widget = self.create_info_panel()
        splitter.addWidget(right_widget)
        
        splitter.setSizes([800, 600])
        
        layout.addWidget(splitter)
        self.setLayout(layout)
        
    def create_config_panel(self):
        """Create configuration panel"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        basic_group = self.create_basic_params_group()
        layout.addWidget(basic_group)
        
        module_group = self.create_module_params_group()
        layout.addWidget(module_group)
        
        optimizer_group = self.create_optimizer_params_group()
        layout.addWidget(optimizer_group)
        
        checkpoint_group = self.create_checkpoint_group()
        layout.addWidget(checkpoint_group)
        
        control_group = self.create_control_group()
        layout.addWidget(control_group)
        
        widget.setLayout(layout)
        return widget
        
    def create_basic_params_group(self):
        """Create basic parameters group"""
        group = QGroupBox("Basic Training Parameters")
        layout = QGridLayout()
        
        layout.addWidget(QLabel("Data Path:"), 0, 0)
        data_path_layout = QHBoxLayout()
        self.data_path_edit = QLineEdit()
        self.data_path_edit.setText("")
        self.data_path_edit.setPlaceholderText("Select data folder path...")
        self.data_path_browse_btn = QPushButton("Browse")
        self.data_path_browse_btn.clicked.connect(self.browse_data_path)
        data_path_layout.addWidget(self.data_path_edit)
        data_path_layout.addWidget(self.data_path_browse_btn)
        data_path_widget = QWidget()
        data_path_widget.setLayout(data_path_layout)
        layout.addWidget(data_path_widget, 0, 1, 1, 3)
        
        layout.addWidget(QLabel("Quick Test:"), 1, 0)
        self.quick_test_check = QCheckBox("Quick Test Mode")
        self.quick_test_check.setToolTip("When enabled, automatically sets training epochs to 5 for quick testing")
        self.quick_test_check.stateChanged.connect(self.on_quick_test_changed)
        layout.addWidget(self.quick_test_check, 1, 1)
        
        layout.addWidget(QLabel("Backbone:"), 2, 0)
        self.backbone_combo = QComboBox()
        self.backbone_combo.addItems([
            "ResNet50-64", "ResNet50-512", "ViT-B-768", "Swin-T-768"
        ])
        self.backbone_combo.setCurrentText("ResNet50-512")
        layout.addWidget(self.backbone_combo, 2, 1)
        
        layout.addWidget(QLabel("Test Class:"), 2, 2)
        self.test_class_combo = QComboBox()
        self.test_class_combo.addItems([])
        layout.addWidget(self.test_class_combo, 2, 3)
        
        layout.addWidget(QLabel("Batch Size:"), 3, 0)
        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(16, 256)
        self.batch_size_spin.setValue(64)
        layout.addWidget(self.batch_size_spin, 3, 1)
        
        layout.addWidget(QLabel("Learning Rate:"), 3, 2)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(1e-6, 1e-2)
        self.lr_spin.setDecimals(6)
        self.lr_spin.setValue(1e-4)
        self.lr_spin.setSingleStep(1e-5)
        layout.addWidget(self.lr_spin, 3, 3)
        
        layout.addWidget(QLabel("Weight Decay:"), 4, 0)
        self.weight_decay_spin = QDoubleSpinBox()
        self.weight_decay_spin.setRange(1e-6, 1e-2)
        self.weight_decay_spin.setDecimals(6)
        self.weight_decay_spin.setValue(5e-4)
        self.weight_decay_spin.setSingleStep(1e-5)
        layout.addWidget(self.weight_decay_spin, 4, 1)
        
        layout.addWidget(QLabel("Epochs:"), 4, 2)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(80)
        layout.addWidget(self.epochs_spin, 4, 3)
        
        layout.addWidget(QLabel("Pretrained:"), 5, 0)
        self.pretrained_check = QCheckBox("Use ImageNet Pretrained")
        self.pretrained_check.setChecked(True)
        layout.addWidget(self.pretrained_check, 5, 1)
        
        layout.addWidget(QLabel("Weight Path:"), 5, 2)
        weights_layout = QHBoxLayout()
        self.weights_path_edit = QLineEdit()
        self.weights_path_edit.setPlaceholderText("Select pretrained weight file (.pth)")
        self.weights_browse_btn = QPushButton("Browse")
        self.weights_browse_btn.clicked.connect(self.browse_weights_path)
        weights_layout.addWidget(self.weights_path_edit)
        weights_layout.addWidget(self.weights_browse_btn)
        weights_widget = QWidget()
        weights_widget.setLayout(weights_layout)
        layout.addWidget(weights_widget, 5, 3)
        
        layout.addWidget(QLabel("Gamma:"), 6, 0)
        self.gamma_spin = QSpinBox()
        self.gamma_spin.setRange(1, 1024)
        self.gamma_spin.setValue(256)
        layout.addWidget(self.gamma_spin, 6, 1)
        
        layout.addWidget(QLabel("Tau (Fourier Mix):"), 6, 2)
        self.tau_spin = QDoubleSpinBox()
        self.tau_spin.setRange(0.1, 0.5)
        self.tau_spin.setDecimals(2)
        self.tau_spin.setValue(0.4)
        self.tau_spin.setSingleStep(0.05)
        layout.addWidget(self.tau_spin, 6, 3)
        
        group.setLayout(layout)
        return group
        
    def create_module_params_group(self):
        """Create module parameters group"""
        group = QGroupBox("Module Switches & Weight Parameters (Ablation Study)")
        layout = QGridLayout()
        
        lambda_params = [
            ("λ₁ (In-Modal):", "lambda_in"),
            ("λ₂ (Cross-Modal):", "lambda_cross"),
            ("λ₃ (Hybrid):", "lambda_hybrid"),
            ("λ₄ (Single):", "lambda_single"),
            ("λ₅ (Causal/CGIE):", "lambda_causal")
        ]
        
        self.lambda_spins = {}
        for i, (label, param_name) in enumerate(lambda_params):
            layout.addWidget(QLabel(label), i, 0)
            
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 2.0)
            spin.setDecimals(2)
            spin.setValue(1.0)
            spin.setSingleStep(0.1)
            layout.addWidget(spin, i, 1)
            
            self.lambda_spins[param_name] = spin
            
            if param_name == "lambda_causal":
                desc_label = QLabel("(Set to 0 to disable CGIE module)")
                desc_label.setStyleSheet("color: #666; font-size: 8pt;")
                layout.addWidget(desc_label, i, 2)
        
        group.setLayout(layout)
        return group
        
    def create_optimizer_params_group(self):
        """Create optimizer parameters group"""
        group = QGroupBox("Optimizer & Scheduler Parameters")
        layout = QGridLayout()
        
        layout.addWidget(QLabel("Optimizer:"), 0, 0)
        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(["Adam", "AdamW", "SGD"])
        layout.addWidget(self.optimizer_combo, 0, 1)
        
        layout.addWidget(QLabel("LR Scheduler:"), 0, 2)
        self.scheduler_combo = QComboBox()
        self.scheduler_combo.addItems(["Cosine", "Step", "None"])
        layout.addWidget(self.scheduler_combo, 0, 3)
        
        layout.addWidget(QLabel("Grad Clip:"), 1, 0)
        self.grad_clip_spin = QDoubleSpinBox()
        self.grad_clip_spin.setRange(0.0, 10.0)
        self.grad_clip_spin.setDecimals(2)
        self.grad_clip_spin.setValue(1.0)
        layout.addWidget(self.grad_clip_spin, 1, 1)
        
        layout.addWidget(QLabel("Patience:"), 1, 2)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(5, 50)
        self.patience_spin.setValue(10)
        layout.addWidget(self.patience_spin, 1, 3)
        
        layout.addWidget(QLabel("Val Timeout (sec):"), 2, 0)
        self.val_timeout_spin = QSpinBox()
        self.val_timeout_spin.setRange(10, 600)
        self.val_timeout_spin.setValue(60)
        layout.addWidget(self.val_timeout_spin, 2, 1)
        
        layout.addWidget(QLabel("Val Max Stall:"), 2, 2)
        self.val_max_stall_spin = QSpinBox()
        self.val_max_stall_spin.setRange(1, 50)
        self.val_max_stall_spin.setValue(2)
        layout.addWidget(self.val_max_stall_spin, 2, 3)
        
        group.setLayout(layout)
        return group
        
    def create_checkpoint_group(self):
        """Create Checkpoint management group"""
        group = QGroupBox("Checkpoint Management")
        layout = QVBoxLayout()
        
        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("Checkpoint Path:"))
        self.checkpoint_path_edit = QLineEdit()
        self.checkpoint_path_edit.setPlaceholderText("Select folder containing .pth files")
        path_layout.addWidget(self.checkpoint_path_edit)
        
        self.browse_btn = QPushButton("Browse")
        self.browse_btn.clicked.connect(self.browse_checkpoint_path)
        path_layout.addWidget(self.browse_btn)
        layout.addLayout(path_layout)
        
        list_layout = QHBoxLayout()
        list_layout.addWidget(QLabel("Available Checkpoints:"))
        self.checkpoint_combo = QComboBox()
        self.checkpoint_combo.currentTextChanged.connect(self.on_checkpoint_selected)
        list_layout.addWidget(self.checkpoint_combo)
        
        self.load_checkpoint_btn = QPushButton("Load")
        self.load_checkpoint_btn.clicked.connect(self.load_checkpoint)
        list_layout.addWidget(self.load_checkpoint_btn)
        layout.addLayout(list_layout)
        
        self.checkpoint_info_text = QTextEdit()
        self.checkpoint_info_text.setMaximumHeight(80)
        self.checkpoint_info_text.setPlaceholderText("Checkpoint information will be displayed here")
        layout.addWidget(self.checkpoint_info_text)
        
        save_layout = QHBoxLayout()
        self.auto_save_check = QCheckBox("Auto Save Best Model")
        self.auto_save_check.setChecked(True)
        save_layout.addWidget(self.auto_save_check)
        
        save_layout.addWidget(QLabel("Save Every N Epochs:"))
        self.save_interval_spin = QSpinBox()
        self.save_interval_spin.setRange(1, 20)
        self.save_interval_spin.setValue(5)
        save_layout.addWidget(self.save_interval_spin)
        layout.addLayout(save_layout)
        
        group.setLayout(layout)
        return group
        
    def create_control_group(self):
        """Create control buttons group"""
        group = QGroupBox("Training Control")
        layout = QHBoxLayout()
        
        self.train_control_btn = QPushButton("Start Training")
        self.train_control_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 12pt;
                font-weight: bold;
                border-radius: 5px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
        """)
        self.train_control_btn.clicked.connect(self.toggle_training)
        layout.addWidget(self.train_control_btn)
        
        layout.addStretch()  # Add flexible space
        
        self.save_config_btn = QPushButton("Save Config")
        self.save_config_btn.clicked.connect(self.save_config)
        layout.addWidget(self.save_config_btn)
        
        self.load_config_btn = QPushButton("Load Config")
        self.load_config_btn.clicked.connect(self.load_config)
        layout.addWidget(self.load_config_btn)
        
        self.reset_config_btn = QPushButton("Reset Config")
        self.reset_config_btn.clicked.connect(self.reset_config)
        layout.addWidget(self.reset_config_btn)
        
        group.setLayout(layout)
        return group
        
    def create_info_panel(self):
        """Create info panel"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        system_group = QGroupBox("System Information")
        system_layout = QHBoxLayout()  # 改为水平布局
        
        system_info_group = QGroupBox("=== System Information ===")
        system_info_layout = QVBoxLayout()
        self.system_info_text = QTextEdit()
        self.system_info_text.setReadOnly(True)
        system_info_layout.addWidget(self.system_info_text)
        system_info_group.setLayout(system_info_layout)
        
        resource_monitor_group = QGroupBox("=== Real-time Resource Monitoring ===")
        resource_monitor_layout = QVBoxLayout()
        self.resource_monitor_text = QTextEdit()
        self.resource_monitor_text.setReadOnly(True)
        resource_monitor_layout.addWidget(self.resource_monitor_text)
        resource_monitor_group.setLayout(resource_monitor_layout)
        
        system_layout.addWidget(system_info_group)
        system_layout.addWidget(resource_monitor_group)
        
        system_group.setLayout(system_layout)
        layout.addWidget(system_group)
        
        preview_group = QGroupBox("Training Preview")
        preview_layout = QVBoxLayout()
        
        self.preview_text = QTextEdit()
        self.preview_text.setPlaceholderText("Training preview information will be displayed here after configuration")
        preview_layout.addWidget(self.preview_text)
        
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)
        
        widget.setLayout(layout)
        return widget
        
    def update_system_info(self):
        """Update system information (including real-time resource monitoring)"""
        try:
            import torch
            import platform
            import psutil
            
            system_info = []
            system_info.append(f"Operating System: {platform.system()} {platform.release()}")
            system_info.append(f"Python Version: {platform.python_version()}")
            system_info.append(f"PyTorch Version: {torch.__version__}")
            
            cpu_count = psutil.cpu_count()
            memory_total = psutil.virtual_memory().total / 1024**3
            system_info.append(f"CPU Cores: {cpu_count}")
            system_info.append(f"System Memory: {memory_total:.1f} GB")
            
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                if gpu_count == 1:
                    gpu_name = torch.cuda.get_device_name(0)
                    gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    system_info.append(f"GPU: {gpu_name}")
                    system_info.append(f"GPU Memory: {gpu_memory_total:.1f} GB")
                else:
                    primary_gpu_name = torch.cuda.get_device_name(0)
                    system_info.append(f"GPUs: {gpu_count} devices")
                    system_info.append(f"Primary GPU: {primary_gpu_name}")
                    total_gpu_memory = sum(torch.cuda.get_device_properties(i).total_memory for i in range(gpu_count)) / 1024**3
                    system_info.append(f"Total GPU Memory: {total_gpu_memory:.1f} GB")
                    
                    for i in range(gpu_count):
                        gpu_name = torch.cuda.get_device_name(i)
                        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                        system_info.append(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
            else:
                system_info.append("GPU: No CUDA device detected")
            
            resource_info = []
            
            cpu_percent = psutil.cpu_percent(interval=0.1)
            resource_info.append(f"CPU Usage: {cpu_percent:.1f}%")
            
            memory = psutil.virtual_memory()
            resource_info.append(f"Memory Usage: {memory.percent:.1f}%")
            resource_info.append(f"Memory Used: {memory.used/1024**3:.1f}GB / {memory_total:.1f}GB")
            
            if torch.cuda.is_available():
                try:
                    gpu_count = torch.cuda.device_count()
                    if gpu_count == 1:
                        gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                        gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
                        gpu_memory_cached = torch.cuda.memory_reserved(0) / 1024**3
                        gpu_percent = (gpu_memory_used / gpu_memory_total) * 100
                        resource_info.append(f"GPU Memory Usage: {gpu_percent:.1f}%")
                        resource_info.append(f"GPU Memory Used: {gpu_memory_used:.1f}GB / {gpu_memory_total:.1f}GB")
                        resource_info.append(f"GPU Memory Cached: {gpu_memory_cached:.1f}GB")
                    else:
                        resource_info.append("GPU Memory Usage:")
                        total_used = 0
                        total_cached = 0
                        total_memory = 0
                        
                        for i in range(gpu_count):
                            gpu_memory_total_i = torch.cuda.get_device_properties(i).total_memory / 1024**3
                            gpu_memory_used_i = torch.cuda.memory_allocated(i) / 1024**3
                            gpu_memory_cached_i = torch.cuda.memory_reserved(i) / 1024**3
                            gpu_percent_i = (gpu_memory_used_i / gpu_memory_total_i) * 100
                            resource_info.append(f"  GPU {i}: {gpu_percent_i:.1f}% ({gpu_memory_used_i:.1f}GB/{gpu_memory_total_i:.1f}GB)")
                            total_used += gpu_memory_used_i
                            total_cached += gpu_memory_cached_i
                            total_memory += gpu_memory_total_i
                        
                        resource_info.append(f"Total GPU Used: {total_used:.1f}GB / {total_memory:.1f}GB")
                        resource_info.append(f"Total GPU Cached: {total_cached:.1f}GB")
                except:
                    resource_info.append("GPU Memory: Unable to get usage info")
            
            try:
                disk_path = 'C:\\' if platform.system() == 'Windows' else '/'
                disk_usage = psutil.disk_usage(disk_path)
                disk_percent = (disk_usage.used / disk_usage.total) * 100
                resource_info.append(f"Disk Usage: {disk_percent:.1f}%")
                resource_info.append(f"Disk Used: {disk_usage.used/1024**3:.1f}GB / {disk_usage.total/1024**3:.1f}GB")
            except:
                resource_info.append("Disk Usage: Unable to get info")
            
            self.system_info_text.setText("\n".join(system_info))
            self.resource_monitor_text.setText("\n".join(resource_info))
            
        except Exception as e:
            error_msg = f"Failed to get system information: {str(e)}"
            self.system_info_text.setText(error_msg)
            self.resource_monitor_text.setText(error_msg)
            
    def browse_checkpoint_path(self):
        """Browse Checkpoint path"""
        path = QFileDialog.getExistingDirectory(self, "Select Checkpoint Folder")
        if path:
            self.checkpoint_path_edit.setText(path)
            self.update_checkpoint_list(path)
            
    def browse_data_path(self):
        """Browse data path"""
        path = QFileDialog.getExistingDirectory(self, "Select Data Folder")
        if path:
            self.data_path_edit.setText(path)
            self.validate_data_path(path)
            
    def validate_data_path(self, path):
        """Validate data path and display dataset information"""
        if not os.path.exists(path):
            QMessageBox.warning(self, "Path Error", "Selected path does not exist")
            return False
            
        gallery_path = os.path.join(path, "gallery")
        query_path = os.path.join(path, "query")
        
        data_subfolders = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        
        if not data_subfolders:
            QMessageBox.warning(self, "Data Structure Error", "No data folders found")
            return False
            
        current_selection = self.test_class_combo.currentText()
        self.test_class_combo.clear()
        self.test_class_combo.addItems(sorted(data_subfolders))
        
        if current_selection in data_subfolders:
            self.test_class_combo.setCurrentText(current_selection)
            
        info_msg = f"Dataset loaded successfully!\n\n"
        info_msg += f"Number of classes: {len(gallery_classes)}\n"
        info_msg += f"Class list: {', '.join(sorted(gallery_classes))}\n\n"
        
        for class_name in sorted(gallery_classes):
            gallery_count = len([f for f in os.listdir(os.path.join(gallery_path, class_name)) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            query_count = len([f for f in os.listdir(os.path.join(query_path, class_name)) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            info_msg += f"{class_name}: Gallery({gallery_count}), Query({query_count})\n"
            
        QMessageBox.information(self, "Dataset Information", info_msg)
        return True
            
    def on_quick_test_changed(self, state):
        """Quick test mode state changed"""
        if state == 2:  # Checked state
            self.epochs_spin.setValue(5)
        else:
            self.epochs_spin.setValue(80)
            
    def browse_weights_path(self):
        """Browse pretrained weights path"""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select Pretrained Weight File", "", "PyTorch Files (*.pth);;All Files (*)"
        )
        if filename:
            self.weights_path_edit.setText(filename)
            
    def update_checkpoint_list(self, path):
        """Update Checkpoint list"""
        self.checkpoint_combo.clear()
        if os.path.exists(path):
            checkpoints = [f for f in os.listdir(path) if f.endswith(('.pth', '.ckpt'))]
            checkpoints.sort(key=lambda x: os.path.getmtime(os.path.join(path, x)), reverse=True)
            self.checkpoint_combo.addItems(checkpoints)
            
    def on_checkpoint_selected(self, filename):
        """Checkpoint selection event"""
        if filename and self.checkpoint_path_edit.text():
            filepath = os.path.join(self.checkpoint_path_edit.text(), filename)
            info = self.checkpoint_manager.get_checkpoint_info(filepath)
            self.checkpoint_info_text.setText(info)
            
    def load_checkpoint(self):
        """Load Checkpoint"""
        if not self.checkpoint_combo.currentText():
            QMessageBox.warning(self, "Warning", "Please select a Checkpoint file first")
            return
            
        filepath = os.path.join(
            self.checkpoint_path_edit.text(), 
            self.checkpoint_combo.currentText()
        )
        
        try:
            config = self.checkpoint_manager.load_checkpoint_config(filepath)
            self.apply_config(config)
            QMessageBox.information(self, "Success", "Checkpoint configuration loaded")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load Checkpoint: {str(e)}")
            
    def get_current_config(self):
        """Get current configuration"""
        config = {
            'data_path': self.data_path_edit.text(),
            'quick_test': self.quick_test_check.isChecked(),
            'backbone': self.backbone_combo.currentText(),
            'test_class': self.test_class_combo.currentText(),
            'batch_size': self.batch_size_spin.value(),
            'lr': self.lr_spin.value(),
            'weight_decay': self.weight_decay_spin.value(),
            'epochs': self.epochs_spin.value(),
            'gamma': self.gamma_spin.value(),
            'tau': self.tau_spin.value(),
            'optimizer': self.optimizer_combo.currentText(),
            'scheduler': self.scheduler_combo.currentText(),
            'grad_clip': self.grad_clip_spin.value(),
            'patience': self.patience_spin.value(),
            'val_timeout_sec': self.val_timeout_spin.value(),
            'val_max_stall': self.val_max_stall_spin.value(),
            'auto_save': self.auto_save_check.isChecked(),
            'save_interval': self.save_interval_spin.value(),
            'checkpoint_path': self.checkpoint_path_edit.text(),
            'checkpoint_file': self.checkpoint_combo.currentText(),
            'use_pretrained': self.pretrained_check.isChecked(),
            'weights_path': self.weights_path_edit.text()
        }
        
        for param_name, spin in self.lambda_spins.items():
            config[param_name] = spin.value()
            
        return config
        

        
    def apply_config(self, config):
        """Apply configuration"""
        if isinstance(config, dict):
            if 'data_path' in config:
                self.data_path_edit.setText(config['data_path'])
            if 'quick_test' in config:
                self.quick_test_check.setChecked(config['quick_test'])
            if 'backbone' in config:
                index = self.backbone_combo.findText(config['backbone'])
                if index >= 0:
                    self.backbone_combo.setCurrentIndex(index)
            if 'test_class' in config:
                index = self.test_class_combo.findText(config['test_class'])
                if index >= 0:
                    self.test_class_combo.setCurrentIndex(index)
            if 'batch_size' in config:
                self.batch_size_spin.setValue(config['batch_size'])
            if 'lr' in config:
                self.lr_spin.setValue(config['lr'])
            if 'weight_decay' in config:
                self.weight_decay_spin.setValue(config['weight_decay'])
            if 'epochs' in config:
                self.epochs_spin.setValue(config['epochs'])
            if 'optimizer' in config:
                index = self.optimizer_combo.findText(config['optimizer'])
                if index >= 0:
                    self.optimizer_combo.setCurrentIndex(index)
            if 'scheduler' in config:
                index = self.scheduler_combo.findText(config['scheduler'])
                if index >= 0:
                    self.scheduler_combo.setCurrentIndex(index)
            if 'grad_clip' in config:
                self.grad_clip_spin.setValue(config['grad_clip'])
            if 'patience' in config:
                self.patience_spin.setValue(config['patience'])
            if 'val_timeout_sec' in config:
                self.val_timeout_spin.setValue(config['val_timeout_sec'])
            if 'val_max_stall' in config:
                self.val_max_stall_spin.setValue(config['val_max_stall'])
            if 'save_interval' in config:
                self.save_interval_spin.setValue(config['save_interval'])
            
            for param_name, spin in self.lambda_spins.items():
                if param_name in config:
                    spin.setValue(config[param_name])
            return
            
        if hasattr(config, 'data') and hasattr(config.data, 'data_root'):
            self.data_path_edit.setText(config.data.data_root)
        if hasattr(config, 'model') and hasattr(config.model, 'backbone'):
            self.backbone_combo.setCurrentText(config.model.backbone)
        if hasattr(config, 'data') and hasattr(config.data, 'test_class'):
            self.test_class_combo.setCurrentText(config.data.test_class)
        if hasattr(config, 'training') and hasattr(config.training, 'batch_size'):
            self.batch_size_spin.setValue(config.training.batch_size)
        if hasattr(config, 'training') and hasattr(config.training, 'learning_rate'):
            self.lr_spin.setValue(config.training.learning_rate)
        if hasattr(config, 'training') and hasattr(config.training, 'weight_decay'):
            self.weight_decay_spin.setValue(config.training.weight_decay)
        if hasattr(config, 'training') and hasattr(config.training, 'epochs'):
            self.epochs_spin.setValue(config.training.epochs)
        if hasattr(config, 'training') and hasattr(config.training, 'optimizer'):
            self.optimizer_combo.setCurrentText(config.training.optimizer)
        if hasattr(config, 'training') and hasattr(config.training, 'scheduler'):
            self.scheduler_combo.setCurrentText(config.training.scheduler)
        if hasattr(config, 'training') and hasattr(config.training, 'grad_clip'):
            self.grad_clip_spin.setValue(config.training.grad_clip)
        if hasattr(config, 'training') and hasattr(config.training, 'patience'):
            self.patience_spin.setValue(config.training.patience)
        if hasattr(config, 'training') and hasattr(config.training, 'save_interval'):
            self.save_interval_spin.setValue(config.training.save_interval)
            
        for param_name, spin in self.lambda_spins.items():
            if hasattr(config, 'training'):
                if param_name == 'lambda_in' and hasattr(config.training, 'lambda_in'):
                    spin.setValue(config.training.lambda_in)
                elif param_name == 'lambda_cross' and hasattr(config.training, 'lambda_cross'):
                    spin.setValue(config.training.lambda_cross)
                elif param_name == 'lambda_causal' and hasattr(config.training, 'lambda_causal'):
                    spin.setValue(config.training.lambda_causal)
                elif param_name == 'lambda_hybrid' and hasattr(config.training, 'lambda_hybrid'):
                    spin.setValue(config.training.lambda_hybrid)
                elif param_name == 'lambda_single' and hasattr(config.training, 'lambda_single'):
                    spin.setValue(config.training.lambda_single)
                
    def load_default_config(self):
        """Load default configuration"""
        default_config = self.config_manager.get_default_config()
        self.apply_config(default_config)
        
        default_data_path = self.data_path_edit.text()
        if default_data_path and os.path.exists(default_data_path):
            self.validate_data_path(default_data_path)
        
    def save_config(self):
        """Save configuration"""
        config = self.get_current_config()
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration", "config.json", "JSON Files (*.json)"
        )
        if filename:
            self.config_manager.save_config(config, filename)
            QMessageBox.information(self, "Success", "Configuration saved")
            
    def load_config(self):
        """Load configuration"""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load Configuration", "", "JSON Files (*.json)"
        )
        if filename:
            config = self.config_manager.load_config(filename)
            self.apply_config(config)
            QMessageBox.information(self, "Success", "Configuration loaded")
            
    def reset_config(self):
        """Reset configuration"""
        reply = QMessageBox.question(
            self, "Confirm", "Are you sure you want to reset all configurations to default values?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.load_default_config()
            
    def toggle_training(self):
        """Toggle training state"""
        if not self.is_training:
            self.start_training()
        else:
            self.stop_training()
    
    def start_training(self):
        """Start training"""
        try:
            config = self.get_current_config()
            
            if not self.validate_config(config):
                return
                
            self.update_training_preview(config)
            
            self.is_training = True
            self.update_train_button_state()
            
            self.training_started.emit(config)
            
        except Exception as e:
            self.is_training = False
            self.update_train_button_state()
            QMessageBox.critical(self, "Error", f"Failed to start training: {str(e)}")
    
    def stop_training(self):
        """Stop training"""
        try:
            reply = QMessageBox.question(
                self, 
                "Confirm Stop", 
                "Are you sure you want to stop the current training?\n\nNote: Training progress cannot be recovered after stopping.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.is_training = False
                self.update_train_button_state()
                
                self.training_stopped.emit()
                
                print("[INFO] User requested to stop training")
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to stop training: {str(e)}")
    
    def update_train_button_state(self):
        """Update training button state"""
        if self.is_training:
            self.train_control_btn.setText("Stop Training")
            self.train_control_btn.setStyleSheet("""
                QPushButton {
                    background-color: #f44336;
                    color: white;
                    border: none;
                    padding: 10px 20px;
                    font-size: 12pt;
                    font-weight: bold;
                    border-radius: 5px;
                    min-width: 120px;
                }
                QPushButton:hover {
                    background-color: #da190b;
                }
                QPushButton:pressed {
                    background-color: #c62828;
                }
            """)
        else:
            self.train_control_btn.setText("Start Training")
            self.train_control_btn.setStyleSheet("""
                QPushButton {
                    background-color: #4CAF50;
                    color: white;
                    border: none;
                    padding: 10px 20px;
                    font-size: 12pt;
                    font-weight: bold;
                    border-radius: 5px;
                    min-width: 120px;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
                QPushButton:pressed {
                    background-color: #3d8b40;
                }
            """)
        
        self.train_control_btn.setEnabled(True)
        
    def validate_config(self, config):
        """Validate configuration"""
        if not config.get('data_path') or not os.path.exists(config['data_path']):
            QMessageBox.warning(self, "Configuration Error", "Please select a valid data path")
            return False
            
        if config['batch_size'] <= 0:
            QMessageBox.warning(self, "Configuration Error", "Batch size must be greater than 0")
            return False
            
        if config['lr'] <= 0:
            QMessageBox.warning(self, "Configuration Error", "Learning rate must be greater than 0")
            return False
            
        if config['epochs'] <= 0:
            QMessageBox.warning(self, "Configuration Error", "Training epochs must be greater than 0")
            return False
            
        if config.get('quick_test', False):
            if config['epochs'] != 5:
                reply = QMessageBox.question(
                    self, "Quick Test Mode", 
                    f"Current training epochs is {config['epochs']}, quick test mode recommends 5 epochs.\nAdjust to 5 epochs automatically?",
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply == QMessageBox.Yes:
                    self.epochs_spin.setValue(5)
                    config['epochs'] = 5
            
        if config['lambda_causal'] == 0:
            reply = QMessageBox.question(
                self, "Confirm", 
                "λ₅=0 will disable CGIE module and Fourier enhancement, continue?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return False
                
        return True
        
    def update_training_preview(self, config):
        preview_lines = [
            f"Training Task: PreMCI/AD 8-Class Classification (Test class: {config['test_class']})",
            f"Data Path: {config.get('data_path', 'Not set')}",
            f"Quick Test Mode: {'Enabled' if config.get('quick_test', False) else 'Disabled'}",
            "",
            f"Backbone: {config['backbone']}",
            f"Batch Size: {config['batch_size']}",
            f"Learning Rate: {config['lr']:.6f}",
            f"Training Epochs: {config['epochs']}",
            "",
            "Loss Weight Configuration:",
            f"  λ₁ (In-Modal): {config['lambda_in']}",
            f"  λ₂ (Cross-Modal): {config['lambda_cross']}",
            f"  λ₃ (Hybrid): {config['lambda_hybrid']}",
            f"  λ₄ (Single): {config['lambda_single']}",
            f"  λ₅ (Causal/CGIE): {config['lambda_causal']}",
            "",
            f"Optimizer: {config['optimizer']}",
            f"LR Scheduler: {config['scheduler']}",
            f"Gradient Clipping: {config['grad_clip']}",
            f"Early Stop Patience: {config['patience']}",
            f"Val Timeout(sec): {config.get('val_timeout_sec', 60)}",
            f"Val Max Stall: {config.get('val_max_stall', 2)}"
        ]
        
        if config.get('checkpoint_file'):
            preview_lines.extend([
                "",
                f"Load Checkpoint: {config['checkpoint_file']}"
            ])
            
        self.preview_text.setText("\n".join(preview_lines))
        
    def on_training_finished(self):
        """Training finished handling"""
        self.is_training = False
        self.update_train_button_state()