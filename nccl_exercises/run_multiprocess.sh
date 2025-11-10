#!/bin/bash
################################################################################
# 运行多进程 NCCL 练习
#
# 这个脚本会启动多个进程，每个进程管理一个GPU
# 这模拟了 PyTorch DistributedDataParallel 的实际使用方式
################################################################################

# 检查可执行文件
if [ ! -f "./exercise5_multiprocess" ]; then
    echo "错误：exercise5_multiprocess 不存在"
    echo "请先运行：make exercise5"
    exit 1
fi

# 获取 GPU 数量
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

if [ $NUM_GPUS -lt 2 ]; then
    echo "警告：检测到 $NUM_GPUS 个 GPU，建议至少 2 个"
fi

# 设置进程数量（默认使用所有GPU）
WORLD_SIZE=${WORLD_SIZE:-$NUM_GPUS}

echo "================================================"
echo "启动多进程 NCCL 练习"
echo "================================================"
echo "进程数量: $WORLD_SIZE"
echo "每个进程管理一个 GPU"
echo ""

# 清理可能存在的旧文件
rm -f /tmp/nccl_unique_id

# 启动所有进程
pids=()

for ((rank=0; rank<$WORLD_SIZE; rank++)); do
    echo "启动进程 $rank/$WORLD_SIZE..."
    RANK=$rank WORLD_SIZE=$WORLD_SIZE ./exercise5_multiprocess &
    pids+=($!)
    sleep 0.1  # 给进程一点启动时间
done

echo ""
echo "所有进程已启动，等待完成..."
echo ""

# 等待所有进程完成
failed=0
for ((i=0; i<$WORLD_SIZE; i++)); do
    pid=${pids[$i]}
    if wait $pid; then
        echo "✓ 进程 $i (PID: $pid) 成功完成"
    else
        echo "✗ 进程 $i (PID: $pid) 失败"
        failed=1
    fi
done

# 清理临时文件
rm -f /tmp/nccl_unique_id

echo ""
echo "================================================"
if [ $failed -eq 0 ]; then
    echo "✅ 所有进程成功完成！"
    echo ""
    echo "这就是 PyTorch DDP 的工作方式！"
    echo "每个进程独立运行，管理自己的 GPU。"
else
    echo "❌ 部分进程失败"
fi
echo "================================================"

exit $failed
