# -*- coding: utf-8 -*-

import sys
import os
import subprocess

def check_and_install_deps():
    print("正在检查核心依赖...")

    core_deps = ["torch", "torchvision", "PyQt5", "numpy", "matplotlib"]
    missing_deps = []

    for dep in core_deps:
        try:
            __import__(dep)
            print(f"✅ {dep}")
        except ImportError:
            print(f"❌ {dep} 缺失")
            missing_deps.append(dep)

    if missing_deps:
        print(f"\n发现缺失依赖: {missing_deps}")
        print("正在自动安装...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                *missing_deps,
                "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"
            ])
            print("✅ 依赖安装完成")
            return True
        except subprocess.CalledProcessError:
            print("❌ 自动安装失败")
            print("请手动运行: pip install " + " ".join(missing_deps))
            return False
    else:
        print("✅ 所有核心依赖已安装")
        return True

def main():
    """主函数"""
    print("CIRL GUI Trainer 快速启动")
    print("=" * 40)

    if not os.path.exists("main.py"):
        print("❌ 请在项目根目录运行此脚本")
        sys.exit(1)

    if not check_and_install_deps():
        print("请先安装依赖包后再启动")
        sys.exit(1)

    print("\n正在启动GUI训练器...")
    try:
        import gui_trainer.main
        gui_trainer.main.main()
    except Exception as e:
        print(f"启动失败: {e}")
        print("\n故障排除建议:")
        print("1. 运行 python install_and_validate.py 进行完整检查")
        print("2. 运行 python training_stability_fix.py 进行系统诊断")
        print("3. 查看控制台错误信息")

if __name__ == "__main__":
    main()