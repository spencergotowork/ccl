#!/bin/bash
################################################################################
# NCCL 练习题自动测试脚本
#
# 此脚本将运行所有练习题并验证结果
################################################################################

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 测试结果统计
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

# ============================================================================
# 函数：打印标题
# ============================================================================
print_header() {
    echo ""
    echo "========================================================================"
    echo -e "${BLUE}$1${NC}"
    echo "========================================================================"
    echo ""
}

# ============================================================================
# 函数：运行单个测试
# ============================================================================
run_test() {
    local test_name=$1
    local test_cmd=$2
    local test_num=$3

    TOTAL_TESTS=$((TOTAL_TESTS + 1))

    echo ""
    echo "------------------------------------------------------------------------"
    echo -e "${YELLOW}运行测试 $test_num: $test_name${NC}"
    echo "------------------------------------------------------------------------"

    # 运行测试并捕获输出
    if $test_cmd > /tmp/nccl_test_$test_num.log 2>&1; then
        # 检查输出中是否包含成功标记
        if grep -q "通过\|成功\|SUCCESS" /tmp/nccl_test_$test_num.log; then
            echo -e "${GREEN}✅ 测试 $test_num 通过！${NC}"
            PASSED_TESTS=$((PASSED_TESTS + 1))

            # 显示部分输出
            echo ""
            echo "关键输出："
            tail -20 /tmp/nccl_test_$test_num.log | grep -A5 "验证结果\|Performance\|==="
        else
            echo -e "${RED}❌ 测试 $test_num 失败！${NC}"
            FAILED_TESTS=$((FAILED_TESTS + 1))

            # 显示错误信息
            echo ""
            echo "错误信息："
            tail -30 /tmp/nccl_test_$test_num.log
        fi
    else
        echo -e "${RED}❌ 测试 $test_num 执行出错！${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))

        # 显示错误信息
        echo ""
        echo "错误信息："
        cat /tmp/nccl_test_$test_num.log
    fi

    echo ""
}

# ============================================================================
# 主测试流程
# ============================================================================

print_header "NCCL 练习题自动测试"

# 检查 GPU
echo "检查 GPU 可用性..."
if ! nvidia-smi > /dev/null 2>&1; then
    echo -e "${RED}错误：未检测到 NVIDIA GPU 或 nvidia-smi 不可用${NC}"
    exit 1
fi

GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo -e "${GREEN}检测到 $GPU_COUNT 个 GPU${NC}"

if [ $GPU_COUNT -lt 2 ]; then
    echo -e "${YELLOW}警告：练习题需要至少 2 个 GPU，当前只有 $GPU_COUNT 个${NC}"
    echo "某些测试可能会失败"
fi

echo ""

# 检查可执行文件
echo "检查可执行文件..."
EXERCISES=("exercise1_broadcast" "exercise2_reducescatter" "exercise3_ring_allgather" "exercise4_benchmark")
ALL_EXIST=true

for exe in "${EXERCISES[@]}"; do
    if [ -f "./$exe" ]; then
        echo -e "  ${GREEN}✓${NC} $exe"
    else
        echo -e "  ${RED}✗${NC} $exe (未找到)"
        ALL_EXIST=false
    fi
done

if [ "$ALL_EXIST" = false ]; then
    echo ""
    echo -e "${YELLOW}提示：请先运行 'make all' 编译所有练习题${NC}"
    exit 1
fi

# ============================================================================
# 运行所有测试
# ============================================================================

print_header "开始运行测试"

# 测试 1: Broadcast
run_test "Broadcast 操作" "./exercise1_broadcast" 1

# 测试 2: ReduceScatter
run_test "ReduceScatter 操作" "./exercise2_reducescatter" 2

# 测试 3: 环形 AllGather
run_test "环形 AllGather 操作" "./exercise3_ring_allgather" 3

# 测试 4: 性能测试
run_test "性能测试工具" "./exercise4_benchmark" 4

# ============================================================================
# 输出测试总结
# ============================================================================

print_header "测试总结"

echo "总测试数：$TOTAL_TESTS"
echo -e "${GREEN}通过：$PASSED_TESTS${NC}"
echo -e "${RED}失败：$FAILED_TESTS${NC}"
echo ""

if [ $FAILED_TESTS -eq 0 ]; then
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}🎉 恭喜！所有测试都通过了！${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "你已经成功掌握了 NCCL 的基本用法！"
    echo ""
    echo "下一步建议："
    echo "  1. 学习多进程 NCCL（使用 MPI）"
    echo "  2. 探索用户缓冲注册功能"
    echo "  3. 尝试对称内存和设备 API"
    echo "  4. 查看 examples/ 目录中的更多高级示例"
    echo ""
    exit 0
else
    echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${RED}有 $FAILED_TESTS 个测试失败${NC}"
    echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "调试建议："
    echo "  1. 查看详细日志：cat /tmp/nccl_test_*.log"
    echo "  2. 启用 NCCL 调试：NCCL_DEBUG=INFO ./exercise*"
    echo "  3. 检查 GPU 状态：nvidia-smi"
    echo "  4. 参考学习教程：NCCL_学习教程.md"
    echo ""
    exit 1
fi
