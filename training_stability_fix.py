#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练稳定性修复和诊断工具
用于诊断和修复GUI训练器中途崩溃的问题
"""

import os
import sys
import torch
import traceback
from typing import Dict, Any

def diagnose_system():
    """诊断系统环境"""
    print("=== 系统诊断 ===")

    print(f"Python版本: {sys.version}")
    print(f"Python路径: {sys.executable}")

    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  内存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f}GB")

    print("\n=== 项目结构检查 ===")
    required_dirs = [
        'ui', 'core', 'utils', 'models', 'data'
    ]

    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/ 目录存在")
        else:
            print(f"❌ {dir_name}/ 目录缺失")

    required_files = [
        'main.py',
        'utils/config_utils.py',
        'utils/logger.py',
        'utils/dual_modal_dataset.py',
        'models/ciim_model.py',
        'core/training_backend.py',
        'latest_config.json'
    ]

    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"✅ {file_name} 存在")
        else:
            print(f"❌ {file_name} 缺失")

def check_imports():
    """检查模块导入"""
    print("\n=== 模块导入检查 ===")

    basic_modules = ['torch', 'torchvision', 'numpy', 'PyQt5']
    for module in basic_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")

    project_modules = [
        'utils.config_utils',
        'utils.logger',
        'utils.dual_modal_dataset',
        'models.ciim_model',
        'core.training_backend'
    ]

    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"已添加项目路径: {project_root}")

    for module in project_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            print(f"   错误详情: {traceback.format_exc()}")

def check_config():
    """检查配置文件"""
    print("\n=== 配置文件检查 ===")

    try:
        import json
        with open('latest_config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)

        print("✅ 配置文件加载成功")

        required_keys = ['config']
        for key in required_keys:
            if key in config:
                print(f"✅ 配置项 {key} 存在")
            else:
                print(f"❌ 配置项 {key} 缺失")

        if 'config' in config:
            train_config = config['config']
            essential_params = ['data_path', 'backbone', 'batch_size', 'lr', 'epochs']

            for param in essential_params:
                if param in train_config:
                    value = train_config[param]
                    print(f"✅ {param}: {value}")
                else:
                    print(f"❌ {param}: 缺失")

        if 'config' in config and 'data_path' in config['config']:
            data_path = config['config']['data_path']
            if os.path.exists(data_path):
                print(f"✅ 数据路径存在: {data_path}")

                for subdir in ['gallery', 'query']:
                    subdir_path = os.path.join(data_path, subdir)
                    if os.path.exists(subdir_path):
                        print(f"✅ {subdir}/ 目录存在")
                    else:
                        print(f"⚠️ {subdir}/ 目录不存在")
            else:
                print(f"❌ 数据路径不存在: {data_path}")

    except Exception as e:
        print(f"❌ 配置文件检查失败: {e}")

def check_memory_usage():
    """检查内存使用情况"""
    print("\n=== 内存使用检查 ===")

    try:
        import psutil
        process = psutil.Process()

        memory_info = process.memory_info()
        print(f"CPU内存使用: {memory_info.rss / 1024**3:.2f}GB")
        print(f"虚拟内存使用: {memory_info.vms / 1024**3:.2f}GB")

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                cached = torch.cuda.memory_reserved(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3

                print(f"GPU {i} 内存:")
                print(f"  已分配: {allocated:.2f}GB")
                print(f"  已缓存: {cached:.2f}GB")
                print(f"  总内存: {total:.2f}GB")
                print(f"  使用率: {allocated/total*100:.1f}%")

    except ImportError:
        print("⚠️ psutil未安装，跳过CPU内存检查")
    except Exception as e:
        print(f"❌ 内存检查失败: {e}")

def suggest_fixes():
    """建议修复方案"""
    print("\n=== 修复建议 ===")

    suggestions = [
        "1. 确保所有必要的模块都已安装: pip install torch torchvision PyQt5 psutil",
        "2. 检查数据路径配置是否正确",
        "3. 确保数据集目录结构完整 (gallery/, query/ 子目录)",
        "4. 监控GPU内存使用，避免内存溢出",
        "5. 如果使用CUDA，确保GPU驱动和CUDA版本兼容",
        "6. 检查是否有足够的磁盘空间用于存储模型检查点",
        "7. 确保Python路径设置正确，可以导入项目模块",
        "8. 如果问题持续，尝试减少batch_size或使用CPU训练"
    ]

    for suggestion in suggestions:
        print(suggestion)

def main():
    """主函数"""
    print("CIRL GUI训练器稳定性诊断工具")
    print("=" * 50)

    try:
        diagnose_system()
        check_imports()
        check_config()
        check_memory_usage()
        suggest_fixes()

        print("\n=== 诊断完成 ===")
        print("如果所有检查都通过但问题仍然存在，")
        print("请查看训练日志以获取更详细的错误信息。")

    except Exception as e:
        print(f"诊断过程中发生错误: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()