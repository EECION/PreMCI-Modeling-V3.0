# -*- coding: utf-8 -*-

import sys
import datetime
from typing import Dict, List, Callable, Any
from PyQt5.QtCore import QObject, pyqtSignal, Qt


class LogLevel:
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    SUCCESS = "SUCCESS"


class LogEntry:
    def __init__(self, message: str, level: str = LogLevel.INFO, source: str = ""):
        self.timestamp = datetime.datetime.now()
        self.level = level
        self.source = source
        self.message = message

    def __str__(self):
        time_str = self.timestamp.strftime("%H:%M:%S")
        level_icon = {
            LogLevel.DEBUG: "🔍",
            LogLevel.INFO: "ℹ️",
            LogLevel.WARNING: "⚠️",
            LogLevel.ERROR: "❌",
            LogLevel.SUCCESS: "✅"
        }.get(self.level, "📝")

        source_str = f"[{self.source}] " if self.source else ""
        return f"[{time_str}] {level_icon} {source_str}{self.message}"


class ConsoleLogHandler:
    def __call__(self, log_entry: LogEntry):
        print(str(log_entry))


class GuiLogHandler:
    def __init__(self, gui_callback: Callable[[str, str], None]):
        self.gui_callback = gui_callback

    def __call__(self, log_entry: LogEntry):
        if self.gui_callback:
            self.gui_callback(log_entry.message, log_entry.level)


class FileLogHandler:
    def __init__(self, log_file: str = "training.log"):
        self.log_file = log_file

    def __call__(self, log_entry: LogEntry):
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(str(log_entry) + "\n")
        except Exception as e:
            print(f"Failed to write to log file: {e}")


class UnifiedLogger(QObject):
    log_message = pyqtSignal(str, str)

    def __init__(self):
        super().__init__()
        self.handlers: List[Callable] = []
        self.log_levels = {
            LogLevel.DEBUG: 0,
            LogLevel.INFO: 1,
            LogLevel.WARNING: 2,
            LogLevel.ERROR: 3,
            LogLevel.SUCCESS: 1
        }
        self.min_level = LogLevel.INFO  # 默认显示INFO及以上级别

        self.add_handler(ConsoleLogHandler())

        self.log_count = 0
        self.level_counts = {level: 0 for level in self.log_levels.keys()}

    def add_handler(self, handler: Callable):
        """添加日志处理器"""
        self.handlers.append(handler)

    def set_min_level(self, level: str):
        """设置最低日志级别"""
        if level in self.log_levels:
            self.min_level = level
            self.log(f"最低日志级别设置为: {level}", LogLevel.INFO, "日志系统")

    def log(self, message: str, level: str = LogLevel.INFO, source: str = ""):
        """记录日志"""
        if self.log_levels.get(level, 1) < self.log_levels.get(self.min_level, 1):
            return

        log_entry = LogEntry(message, level, source)

        self.log_count += 1
        self.level_counts[level] = self.level_counts.get(level, 0) + 1

        for handler in self.handlers:
            try:
                handler(log_entry)
            except Exception as e:
                print(f"Log handler error: {e}")

        self.log_message.emit(message, level)

    def debug(self, message: str, source: str = ""):
        """调试级别日志"""
        self.log(message, LogLevel.DEBUG, source)

    def info(self, message: str, source: str = ""):
        """信息级别日志"""
        self.log(message, LogLevel.INFO, source)

    def warning(self, message: str, source: str = ""):
        """警告级别日志"""
        self.log(message, LogLevel.WARNING, source)

    def error(self, message: str, source: str = ""):
        """错误级别日志"""
        self.log(message, LogLevel.ERROR, source)

    def success(self, message: str, source: str = ""):
        """成功级别日志"""
        self.log(message, LogLevel.SUCCESS, source)

    def get_stats(self) -> Dict[str, Any]:
        """获取日志统计信息"""
        return {
            'total_logs': self.log_count,
            'level_counts': self.level_counts.copy(),
            'min_level': self.min_level
        }

    def clear_stats(self):
        """清空统计信息"""
        self.log_count = 0
        self.level_counts = {level: 0 for level in self.log_levels.keys()}


global_logger = UnifiedLogger()


def get_logger() -> UnifiedLogger:
    """获取全局日志管理器"""
    return global_logger


def setup_gui_logging(gui_slot: Callable[[str, str], None]):
    """设置GUI日志回调（使用Qt信号队列连接，线程安全）"""
    try:
        global_logger.log_message.connect(gui_slot, type=Qt.QueuedConnection)
        global_logger.log("GUI日志处理器已连接（QueuedConnection）", LogLevel.INFO, "日志系统")
    except Exception as e:
        gui_handler = GuiLogHandler(gui_slot)
        global_logger.add_handler(gui_handler)
        global_logger.warning(f"GUI日志信号连接失败，已回退为直接回调：{e}", "日志系统")


def setup_file_logging(log_file: str = "training.log"):
    """设置文件日志记录"""
    file_handler = FileLogHandler(log_file)
    global_logger.add_handler(file_handler)
    global_logger.log(f"文件日志记录已启用: {log_file}", LogLevel.INFO, "日志系统")


def set_log_level(level: str):
    """设置全局日志级别"""
    global_logger.set_min_level(level)
