"""日志配置模块：读取 config.ini 的 [logger] 配置，同时输出到控制台和滚动日志文件。"""

from __future__ import annotations

import configparser
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# 当前文件在 base/ 下，项目根目录是它的上一级
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CONFIG_FILE = PROJECT_ROOT / "config.ini"


def _load_logger_config() -> dict:
    """从 config.ini 读取 [logger] 配置，读不到时使用默认值。"""
    parser = configparser.ConfigParser()
    parser.read(CONFIG_FILE, encoding="utf-8")
    section = parser["logger"] if parser.has_section("logger") else {}

    log_file = section.get("log_file", "logs/app.log")
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = PROJECT_ROOT / log_path

    return {
        "log_file": str(log_path),
        "level": section.get("level", "INFO").upper(),
        "max_bytes": int(section.get("max_bytes", 10 * 1024 * 1024)),
        "backup_count": int(section.get("backup_count", 5)),
    }


def setup_logger(
    logger_name: str = "integrated_qa_system",
    log_file: str | None = None,
) -> logging.Logger:
    """创建并返回日志记录器：控制台 + 文件（按大小轮转）双输出，重复调用不会重复添加 handler。"""
    cfg = _load_logger_config()
    log_file = log_file or cfg["log_file"]
    level = getattr(logging, cfg["level"], logging.INFO)

    # 1. 确保日志目录存在
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # 2. 创建日志记录器并设置级别
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False  # 避免日志被根 logger 再输出一遍

    # 3. 只在第一次调用时添加处理器，防止重复输出
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        )

        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        # 文件处理器：按大小轮转（max_bytes / backup_count 来自 config.ini）
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=cfg["max_bytes"],
            backupCount=cfg["backup_count"],
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger


# 项目启动时自动初始化，其它模块直接 `from base.logger import logger` 即可使用
logger = setup_logger()


if __name__ == "__main__":
    logger.debug("DEBUG 级别日志（当前 INFO 级别下不会显示）")
    logger.info("INFO 级别日志")
    logger.warning("WARNING 级别日志")
    logger.error("ERROR 级别日志")
