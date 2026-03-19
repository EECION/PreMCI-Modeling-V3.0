# -*- coding: utf-8 -*-

import re
import json
from datetime import datetime
from typing import Dict, List, Optional, Any

class LogParser:

    def __init__(self):
        self.patterns = {
            'epoch': re.compile(r'Epoch\s+(\d+)(?:/(\d+))?'),
            
            'total_loss': re.compile(r'(?:Loss|total_loss):\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'l_in': re.compile(r'L_in:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'l_cross': re.compile(r'L_cross:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'l_hybrid': re.compile(r'L_hybrid:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'l_single': re.compile(r'L_single:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'l_causal': re.compile(r'L_causal:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            
            'train_acc': re.compile(r'(?:Train\s+)?(?:ACC|accuracy):\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'val_acc': re.compile(r'(?:Val\s+)?(?:ACC|accuracy):\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'val_auc': re.compile(r'AUC:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'val_spe': re.compile(r'SPE:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            'val_sen': re.compile(r'SEN:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            
            'learning_rate': re.compile(r'(?:LR|lr):\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'),
            
            'time': re.compile(r'Time:\s*([0-9]*\.?[0-9]+)s?'),
            'timestamp': re.compile(r'\[(\d{2}:\d{2}:\d{2})\]'),
            
            'batch': re.compile(r'\[(\d+)/(\d+)\]'),
            
            'gpu_memory': re.compile(r'GPU\s+Memory:\s*([0-9]*\.?[0-9]+)(?:GB|MB)?'),
            
            'checkpoint': re.compile(r'Checkpoint.*saved.*?([^\s]+\.pth)'),
            'best_model': re.compile(r'Best model.*saved.*?([^\s]+\.pth)'),
        }
        
        self.log_levels = {
            'INFO': re.compile(r'\[INFO\]'),
            'WARNING': re.compile(r'\[WARNING\]'),
            'ERROR': re.compile(r'\[ERROR\]'),
            'DEBUG': re.compile(r'\[DEBUG\]')
        }
        
    def parse_log_line(self, line: str) -> Optional[Dict[str, Any]]:
        if not line or not line.strip():
            return None
            
        line = line.strip()
        parsed_data = {}
        
        timestamp_match = self.patterns['timestamp'].search(line)
        if timestamp_match:
            parsed_data['timestamp'] = timestamp_match.group(1)
            
        for level, pattern in self.log_levels.items():
            if pattern.search(line):
                parsed_data['log_level'] = level
                break
        else:
            parsed_data['log_level'] = 'INFO'
            
        for key, pattern in self.patterns.items():
            if key in ['timestamp']:
                continue
                
            match = pattern.search(line)
            if match:
                if key == 'epoch':
                    parsed_data['epoch'] = int(match.group(1))
                    if match.group(2):
                        parsed_data['total_epochs'] = int(match.group(2))
                elif key == 'batch':
                    parsed_data['batch_idx'] = int(match.group(1))
                    parsed_data['total_batches'] = int(match.group(2))
                elif key in ['checkpoint', 'best_model']:
                    parsed_data[key] = match.group(1)
                else:
                    try:
                        parsed_data[key] = float(match.group(1))
                    except ValueError:
                        parsed_data[key] = match.group(1)
                        
        if len(parsed_data) <= 2:
            parsed_data['raw_text'] = line
            
        return parsed_data if parsed_data else None
        
    def parse_log_file(self, filepath: str) -> List[Dict[str, Any]]:
        results = []
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    parsed = self.parse_log_line(line)
                    if parsed:
                        parsed['line_number'] = line_num
                        results.append(parsed)
                        
        except Exception as e:
            print(f"Failed to parse log file: {e}")
            
        return results
        
    def extract_training_curves(self, log_data: List[Dict[str, Any]]) -> Dict[str, List]:
        curves = {
            'epochs': [],
            'total_loss': [],
            'sub_losses': {
                'in': [],
                'cross': [],
                'hybrid': [],
                'single': [],
                'causal': []
            },
            'metrics': {
                'train_acc': [],
                'val_acc': [],
                'val_auc': [],
                'val_spe': [],
                'val_sen': []
            },
            'learning_rates': [],
            'times': [],
            'timestamps': []
        }
        
        current_epoch_data = {}
        
        for entry in log_data:
            if 'epoch' in entry:
                if current_epoch_data and 'epoch' in current_epoch_data:
                    self._add_epoch_data(curves, current_epoch_data)
                    
                current_epoch_data = {'epoch': entry['epoch']}
                
            for key in ['total_loss', 'l_in', 'l_cross', 'l_hybrid', 'l_single', 'l_causal',
                       'train_acc', 'val_acc', 'val_auc', 'val_spe', 'val_sen', 'learning_rate', 'time']:
                if key in entry:
                    current_epoch_data[key] = entry[key]
                    
            if 'timestamp' in entry:
                current_epoch_data['timestamp'] = entry['timestamp']
                
        if current_epoch_data and 'epoch' in current_epoch_data:
            self._add_epoch_data(curves, current_epoch_data)
            
        return curves
        
    def _add_epoch_data(self, curves: Dict, epoch_data: Dict):
        if 'epoch' not in epoch_data:
            return
            
        curves['epochs'].append(epoch_data['epoch'])
        
        curves['total_loss'].append(epoch_data.get('total_loss', 0))
        
        for loss_type in curves['sub_losses']:
            key = f'l_{loss_type}'
            curves['sub_losses'][loss_type].append(epoch_data.get(key, 0))
            
        for metric in curves['metrics']:
            curves['metrics'][metric].append(epoch_data.get(metric, 0))
            
        curves['learning_rates'].append(epoch_data.get('learning_rate', 0))
        curves['times'].append(epoch_data.get('time', 0))
        curves['timestamps'].append(epoch_data.get('timestamp', ''))
        
    def extract_statistics(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        stats = {
            'total_epochs': 0,
            'completed_epochs': 0,
            'best_val_acc': 0,
            'best_epoch': 0,
            'final_loss': 0,
            'avg_epoch_time': 0,
            'total_training_time': 0,
            'checkpoints_saved': [],
            'errors': [],
            'warnings': []
        }
        
        epoch_times = []
        for entry in log_data:
            if 'total_epochs' in entry:
                stats['total_epochs'] = max(stats['total_epochs'], entry['total_epochs'])
            if 'epoch' in entry:
                stats['completed_epochs'] = max(stats['completed_epochs'], entry['epoch'])
            if 'val_acc' in entry:
                if entry['val_acc'] > stats['best_val_acc']:
                    stats['best_val_acc'] = entry['val_acc']
                    stats['best_epoch'] = entry.get('epoch', 0)
                    
            if 'time' in entry:
                epoch_times.append(entry['time'])
                
            if 'total_loss' in entry:
                stats['final_loss'] = entry['total_loss']
                
            if 'checkpoint' in entry:
                stats['checkpoints_saved'].append(entry['checkpoint'])
                
            if entry.get('log_level') == 'ERROR':
                stats['errors'].append(entry.get('raw_text', ''))
            elif entry.get('log_level') == 'WARNING':
                stats['warnings'].append(entry.get('raw_text', ''))
                
        if epoch_times:
            stats['avg_epoch_time'] = sum(epoch_times) / len(epoch_times)
            stats['total_training_time'] = sum(epoch_times)
            
        return stats
        
    def format_summary(self, stats: Dict[str, Any]) -> str:
        summary_lines = [
            "=== Training Summary ===",
            f"Completed epochs: {stats['completed_epochs']}/{stats['total_epochs']}",
            f"Best validation ACC: {stats['best_val_acc']:.4f} (Epoch {stats['best_epoch']})",
            f"Final loss: {stats['final_loss']:.4f}",
            f"Average epoch time: {stats['avg_epoch_time']:.2f}s",
            f"Total training time: {stats['total_training_time']:.2f}s",
            f"Saved checkpoints: {len(stats['checkpoints_saved'])}"
        ]
        
        if stats['errors']:
            summary_lines.append(f"Error count: {len(stats['errors'])}")
            
        if stats['warnings']:
            summary_lines.append(f"Warning count: {len(stats['warnings'])}")
            
        return "\n".join(summary_lines)
        
    def export_curves_to_json(self, curves: Dict, filepath: str):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(curves, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Failed to export curve data: {e}")
            
    def export_stats_to_json(self, stats: Dict, filepath: str):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Failed to export statistics: {e}")

if __name__ == "__main__":
    parser = LogParser()
    
    test_lines = [
        "[14:30:25] Epoch 10/100 - Loss: 0.1234 - Time: 45.67s",
        "[14:31:10] L_in: 0.0123, L_cross: 0.0456, L_hybrid: 0.0789",
        "[14:31:15] Validation completed - mAP: 0.8765 - Prec@100: 0.9012",
        "[14:31:20] Checkpoint saved: checkpoints/ciim_epoch_10_airplane.pth"
    ]
    
    for line in test_lines:
        result = parser.parse_log_line(line)
        print(f"Input: {line}")
        print(f"Parsed: {result}")
        print("-" * 50)