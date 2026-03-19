# -*- coding: utf-8 -*-

import os
import json
import time
from datetime import datetime
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QTextEdit, QPushButton,
    QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
    QMessageBox, QFileDialog
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QTimer, QMutex
from PyQt5.QtGui import QFont, QTextCursor, QColor


from ..core.training_thread import TrainingThread
from ..core.log_parser import LogParser

class LogMonitorWindow(QWidget):
    training_finished = pyqtSignal()  # Training finished signal
    
    def __init__(self):
        super().__init__()

        self.training_thread = None
        self.log_parser = LogParser()
        self.training_config = None
        self.log_data = {
            'epochs': [],
            'total_loss': [],
            'sub_losses': {'in': [], 'cross': [], 'hybrid': [], 'single': [], 'causal': []},
            'metrics': {'train_acc': [], 'val_acc': [], 'val_auc': [], 'val_spe': [], 'val_sen': []},
            'timestamps': []
        }
        self.log_mutex = QMutex()
        self.init_ui()

        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_displays)
        
    def init_ui(self):
        """Initialize user interface"""
        layout = QVBoxLayout()
        
        log_panel = self.create_log_panel()
        layout.addWidget(log_panel)
        
        self.setLayout(layout)
        

        
    def create_log_panel(self):
        """Create log panel"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        tab_widget = QTabWidget()
        
        self.log_text = QTextEdit()
        self.log_text.setFont(QFont("Consolas", 9))
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #3e3e3e;
            }
        """)
        tab_widget.addTab(self.log_text, "Real-time Log")
        
        self.stats_table = QTableWidget()
        self.setup_stats_table()
        tab_widget.addTab(self.stats_table, "Training Statistics")
        
        self.system_text = QTextEdit()
        self.system_text.setFont(QFont("Consolas", 9))
        tab_widget.addTab(self.system_text, "System Monitor")
        
        layout.addWidget(tab_widget)
        widget.setLayout(layout)
        return widget
        
    def create_chart_panel(self):
        """Create simplified info panel (chart display removed)"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        info_label = QLabel("Training chart functionality has been moved to visualization window")
        info_label.setStyleSheet("""
            QLabel {
                color: #666;
                font-size: 14px;
                padding: 20px;
                text-align: center;
                border: 1px dashed #ccc;
                border-radius: 8px;
                background-color: #f9f9f9;
            }
        """)
        layout.addWidget(info_label)
        
        widget.setLayout(layout)
        return widget
        
        
    def setup_stats_table(self):
        """Setup statistics table"""
        headers = [
            'Epoch', 'Total Loss', 'L_in', 'L_cross', 'L_hybrid', 'L_single', 'L_causal',
            'Train ACC', 'Val ACC', 'Val AUC', 'Val SPE', 'Val SEN', 'Time'
        ]
        self.stats_table.setColumnCount(len(headers))
        self.stats_table.setHorizontalHeaderLabels(headers)
        
        for i, header in enumerate(headers):
            if 'Loss' in header or 'L_' in header:
                self.stats_table.setColumnWidth(i, 80)
            elif 'ACC' in header or 'AUC' in header or 'SPE' in header or 'SEN' in header:
                self.stats_table.setColumnWidth(i, 90)
            else:
                self.stats_table.setColumnWidth(i, 70)
                
        
    def start_monitoring(self, config):
        """Start monitoring training"""
        self.training_config = config
        
        self.reset_log_data()
        
        self.training_thread = TrainingThread(config)
        self.training_thread.log_signal.connect(self.append_log)
        self.training_thread.progress_signal.connect(self.update_progress)
        self.training_thread.stats_signal.connect(self.update_stats)
        self.training_thread.finished_signal.connect(self.on_training_finished)
        self.training_thread.error_signal.connect(self.on_training_error)
        
        self.training_thread.start()
        
        self.update_timer.start(1000)  # Update every second
        
        self.append_log(f"[{datetime.now().strftime('%H:%M:%S')}] Training started")
        self.append_log(f"Config: {config['backbone']}, Test class: {config['test_class']}")
        
    def reset_log_data(self):
        """Reset log data"""
        self.log_data = {
            'epochs': [],
            'total_loss': [],
            'sub_losses': {'in': [], 'cross': [], 'hybrid': [], 'single': [], 'causal': []},
            'metrics': {'train_acc': [], 'val_acc': [], 'val_auc': [], 'val_spe': [], 'val_sen': []},
            'timestamps': []
        }
        
        self.log_text.clear()
        self.stats_table.setRowCount(0)
        self.system_text.clear()
        
        
    def append_log(self, message):
        """Add log message with performance optimization"""
        self.log_mutex.lock()
        try:
            if self.log_text.document().blockCount() > 1000:
                cursor = self.log_text.textCursor()
                cursor.movePosition(cursor.Start)
                cursor.movePosition(cursor.Down, cursor.KeepAnchor, 200)
                cursor.removeSelectedText()

            timestamp = datetime.now().strftime('%H:%M:%S')
            formatted_message = f"[{timestamp}] {message}"

            self.log_text.append(formatted_message)

            try:
                scrollbar = self.log_text.verticalScrollBar()
                scrollbar.setValue(scrollbar.maximum())
            except Exception:
                pass  # Ignore scrolling errors
        finally:
            self.log_mutex.unlock()

        try:
            parsed_data = self.log_parser.parse_log_line(message)
            if parsed_data:
                self.update_log_data(parsed_data)
        except Exception:
            pass  # Ignore parsing errors
            
    def add_log(self, message, level="INFO"):
        """Add log message with level (compatibility method)"""
        try:
            if level.upper() in ["ERROR", "CRITICAL"]:
                formatted_message = f"[{level}] {message}"
            else:
                formatted_message = message
            self.append_log(formatted_message)
        except Exception as e:
            print(f"Log display error: {e}")
            print(f"Original message: [{level}] {message}")
            
    def update_progress(self, epoch, total_epochs):
        """Update epoch display (progress bar functionality moved to visualization window)"""
        pass
        
    def update_stats(self, stats):
        """Update statistics"""
        
        self.add_stats_row(stats)
        
    def add_stats_row(self, stats):
        """Add statistics row to table"""
        row = self.stats_table.rowCount()
        self.stats_table.insertRow(row)
        
        columns = [
            stats.get('epoch', ''),
            f"{stats.get('total_loss', 0):.4f}",
            f"{stats.get('l_in', 0):.4f}",
            f"{stats.get('l_cross', 0):.4f}",
            f"{stats.get('l_hybrid', 0):.4f}",
            f"{stats.get('l_single', 0):.4f}",
            f"{stats.get('l_causal', 0):.4f}",
            f"{stats.get('train_acc', 0):.4f}",
            f"{stats.get('val_acc', 0):.4f}",
            f"{stats.get('val_auc', 0):.4f}",
            f"{stats.get('val_spe', 0):.4f}",
            f"{stats.get('val_sen', 0):.4f}",
            stats.get('time', '')
        ]
        
        for col, value in enumerate(columns):
            item = QTableWidgetItem(str(value))
            self.stats_table.setItem(row, col, item)
            
        self.stats_table.scrollToBottom()
        
    def update_log_data(self, data):
        """Update log data"""
        if 'epoch' in data:
            self.log_data['epochs'].append(data['epoch'])
            self.log_data['timestamps'].append(datetime.now())
            
        if 'total_loss' in data:
            self.log_data['total_loss'].append(data['total_loss'])
            
        for loss_type in self.log_data['sub_losses']:
            if f'l_{loss_type}' in data:
                self.log_data['sub_losses'][loss_type].append(data[f'l_{loss_type}'])
                
        for metric in self.log_data['metrics']:
            if metric in data:
                self.log_data['metrics'][metric].append(data[metric])
                
    def update_displays(self):
        """Update displays"""
        self.update_system_monitor()
        
        
    def update_system_monitor(self):
        """Update system monitoring info"""
        try:
            import psutil
            import torch
            
            info_lines = []
            
            cpu_percent = psutil.cpu_percent(interval=None)
            info_lines.append(f"CPU Usage: {cpu_percent:.1f}%")
            
            memory = psutil.virtual_memory()
            info_lines.append(f"Memory Usage: {memory.percent:.1f}% ({memory.used/1024**3:.1f}GB/{memory.total/1024**3:.1f}GB)")
            
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024**3
                gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                gpu_percent = (gpu_memory / gpu_total) * 100
                info_lines.append(f"GPU Memory: {gpu_percent:.1f}% ({gpu_memory:.1f}GB/{gpu_total:.1f}GB)")
                
                gpu_util = torch.cuda.utilization()
                info_lines.append(f"GPU Utilization: {gpu_util}%")
            
            info_lines.append(f"\nUpdate Time: {datetime.now().strftime('%H:%M:%S')}")
            
            self.system_text.setText("\n".join(info_lines))
            
        except Exception as e:
            self.system_text.setText(f"Failed to get system info: {str(e)}")
            
            

                
    def on_training_finished(self):
        """Training completion handling"""
        self.update_timer.stop()
        
        self.append_log("Training completed!")
        
        self.training_finished.emit()
        
    def on_training_error(self, error_msg):
        """Training error handling"""
        self.update_timer.stop()
        
        self.append_log(f"Training error: {error_msg}")
        
        QMessageBox.critical(self, "Training Error", f"Error occurred during training:\n{error_msg}")
        
        self.training_finished.emit()