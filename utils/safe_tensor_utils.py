#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全的张量处理工具函数
"""

import torch
import math

def safe_tensor_to_scalar(tensor):
    """
    安全地将张量转换为标量值
    
    Args:
        tensor: 输入张量
        
    Returns:
        float: 标量值
    """
    if tensor is None:
        return 0.0
    
    if not isinstance(tensor, torch.Tensor):
        return float(tensor)
    
    if tensor.dim() > 0 and tensor.numel() > 1:
        return tensor.mean().item()
    else:
        return tensor.item()

def safe_tensor_comparison(tensor, value, op='gt'):
    """
    安全地进行张量比较
    
    Args:
        tensor: 输入张量
        value: 比较值
        op: 操作类型 ('gt', 'lt', 'eq', 'ne')
        
    Returns:
        bool: 比较结果
    """
    if tensor is None:
        return False
    
    if not isinstance(tensor, torch.Tensor):
        tensor_val = float(tensor)
    elif tensor.dim() > 0 and tensor.numel() > 1:
        tensor_val = tensor.mean().item()
    else:
        tensor_val = tensor.item()
    
    if op == 'gt':
        return tensor_val > value
    elif op == 'lt':
        return tensor_val < value
    elif op == 'eq':
        return abs(tensor_val - value) < 1e-6
    elif op == 'ne':
        return abs(tensor_val - value) >= 1e-6
    else:
        raise ValueError(f"Unsupported operation: {op}")

def safe_nan_inf_check(tensor):
    """
    安全地检查张量中的NaN和Inf值
    
    Args:
        tensor: 输入张量
        
    Returns:
        tuple: (has_nan, has_inf)
    """
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return False, False
    
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    
    return has_nan, has_inf
