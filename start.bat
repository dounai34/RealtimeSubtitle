@echo off
rem 实时视频翻译悬浮字幕 启动脚本
cd /d "%~dp0"
chcp 65001 >nul

rem 模型已缓存：跳过 huggingface 联网校验（否则启动可能卡几分钟到十几分钟）
rem 如需更换/下载新模型，把下面这行临时注释掉（加 rem 前缀）再跑
rem set "HF_HUB_OFFLINE=1"
set "HF_ENDPOINT=https://hf-mirror.com"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py
) else (
    python main.py
)
if errorlevel 1 pause
