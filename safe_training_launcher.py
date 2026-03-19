#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全训练启动器
包含完整的错误处理和资源管理，防止训练器意外崩溃
"""

import os
import sys
import time
import signal
import traceback
from typing import Optional

def setup_environment():
    """设置运行环境"""
    print("正在设置运行环境...")

    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"已添加项目路径: {project_root}")

    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['PYTHONUNBUFFERED'] = '1'

    os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '1'

def check_dependencies():
    """检查依赖项"""
    print("正在检查依赖项...")

    required_modules = [
        'torch', 'torchvision', 'numpy', 'PyQt5'
    ]

    missing_modules = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            missing_modules.append(module)
            print(f"❌ {module} 缺失")

    if missing_modules:
        print(f"\n错误: 缺少以下依赖模块: {missing_modules}")
        print("请使用以下命令安装: pip install " + " ".join(missing_modules))
        return False

    return True

def setup_signal_handlers():
    """设置信号处理器"""
    def signal_handler(signum, frame):
        print(f"\n接收到信号 {signum}，正在安全退出...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

def run_diagnosis():
    """运行快速诊断"""
    print("正在运行快速诊断...")

    try:
        if os.path.exists('latest_config.json'):
            print("✅ 配置文件存在")
        else:
            print("⚠️ 配置文件不存在，将使用默认配置")

        data_path = "./data"
        if os.path.exists(data_path):
            print(f"✅ 数据目录存在: {data_path}")
            for subdir in ['gallery', 'query']:
                if os.path.exists(os.path.join(data_path, subdir)):
                    print(f"✅ {subdir}/ 目录存在")
                else:
                    print(f"⚠️ {subdir}/ 目录不存在")
        else:
            print(f"⚠️ 数据目录不存在: {data_path}")

        try:
            import gui_trainer
            print("✅ gui_trainer 模块可导入")
        except ImportError as e:
            print(f"❌ gui_trainer 模块导入失败: {e}")
            return False

    except Exception as e:
        print(f"诊断过程中发生错误: {e}")
        return False

    return True

def launch_gui():
    """启动GUI训练器"""
    print("正在启动GUI训练器...")

    try:
        from gui_trainer.main import main

        main()

    except Exception as e:
        print(f"启动GUI训练器时发生错误: {e}")
        print("\n详细错误信息:")
        traceback.print_exc()

        print("\n尝试运行诊断工具...")
        try:
            exec(open('training_stability_fix.py').read())
        except Exception as diag_e:
            print(f"诊断工具运行失败: {diag_e}")

        return False

    return True

def main():
    """主函数"""
    print("CIRL GUI训练器 - 安全启动器")
    print("=" * 50)

    setup_signal_handlers()

    try:
        setup_environment()

        if not check_dependencies():
            sys.exit(1)

        if not run_diagnosis():
            print("诊断发现问题，请检查上述错误并修复")
            print("可以运行 'python training_stability_fix.py' 获取详细信息")
            sys.exit(1)

        print("\n所有检查通过，正在启动GUI训练器...")
        print("提示: 如果训练过程中遇到问题，请查看控制台输出的错误信息")

        launch_gui()

    except KeyboardInterrupt:
        print("\n用户中断了程序")
    except Exception as e:
        print(f"启动过程中发生未预期的错误: {e}")
        print("\n详细错误信息:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()