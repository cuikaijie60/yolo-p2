@echo off
REM 方案 A：补 seed 重跑 SPD / EMA 两行消融（各 2 个 seed），串行执行。
REM 每个 run 约 3~6 小时，总时长约 12~24 小时；日志写到 <name>.log（项目根目录）。
REM 双击本文件即可独立运行（不依赖任何会话）。
cd /d %~dp0..
set "PY=C:\Users\XPU-Administrator\.conda\envs\yolo_coin\python.exe"

call :run abl_p2_spd_s1     models\ablation\p2-spd.yaml     1
call :run abl_p2_spd_s2     models\ablation\p2-spd.yaml     2
call :run abl_p2_spd_ema_s1 models\ablation\p2-spd-ema.yaml 1
call :run abl_p2_spd_ema_s2 models\ablation\p2-spd-ema.yaml 2

echo ===== 方案 A 全部完成 =====
exit /b 0

:run
echo ===== %date% %time% 开始 %~1 (seed=%~3) =====
"%PY%" train.py --cfg %~2 --loss ciou --name %~1 --epochs 200 --seed %~3 > "%~1.log" 2>&1
echo ===== %date% %time% 完成 %~1 (seed=%~3) rc=%errorlevel% =====
exit /b 0
