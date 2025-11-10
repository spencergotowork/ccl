# NCCL 练习题 Makefile
#
# 使用方法：
#   make all          - 编译所有练习题
#   make exercise1    - 编译练习1
#   make clean        - 清理所有编译文件
#   make test         - 运行所有测试

# ============================================================================
# 配置变量
# ============================================================================

# 编译器
NVCC := nvcc

# NCCL 和 CUDA 路径
NCCL_HOME ?= /usr
CUDA_HOME ?= /usr/local/cuda

# 包含路径
INCLUDES := -I$(NCCL_HOME)/include -I$(CUDA_HOME)/include

# 库路径
LDFLAGS := -L$(NCCL_HOME)/lib -L$(NCCL_HOME)/lib64 -L$(CUDA_HOME)/lib64

# 链接库
LIBS := -lnccl -lcudart

# 编译选项
NVCCFLAGS := -std=c++11 -O2 -g

# 练习题目标
EXERCISES := exercise1_broadcast \
             exercise2_reducescatter \
             exercise3_ring_allgather \
             exercise4_benchmark \
             exercise5_multiprocess

# ============================================================================
# 默认目标
# ============================================================================

.PHONY: all
all: $(EXERCISES)
	@echo ""
	@echo "========================================================"
	@echo "所有练习题编译完成！"
	@echo "========================================================"
	@echo "可用的可执行文件："
	@for exe in $(EXERCISES); do \
		echo "  - ./$$exe"; \
	done
	@echo ""
	@echo "运行示例："
	@echo "  ./exercise1_broadcast"
	@echo "  NCCL_DEBUG=INFO ./exercise1_broadcast  # 启用调试输出"
	@echo ""

# ============================================================================
# 练习题编译规则
# ============================================================================

exercise1_broadcast: exercise1_broadcast.cc
	@echo "编译练习1: Broadcast 操作..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "✓ exercise1_broadcast 编译完成"

exercise2_reducescatter: exercise2_reducescatter.cc
	@echo "编译练习2: ReduceScatter 操作..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "✓ exercise2_reducescatter 编译完成"

exercise3_ring_allgather: exercise3_ring_allgather.cc
	@echo "编译练习3: 环形 AllGather 操作..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "✓ exercise3_ring_allgather 编译完成"

exercise4_benchmark: exercise4_benchmark.cc
	@echo "编译练习4: 性能测试工具..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "✓ exercise4_benchmark 编译完成"

exercise5_multiprocess: exercise5_multiprocess.cc
	@echo "编译练习5: 多进程多GPU (PyTorch DDP 模式)..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "✓ exercise5_multiprocess 编译完成"

# ============================================================================
# 测试目标
# ============================================================================

.PHONY: test
test: all
	@echo ""
	@echo "========================================================"
	@echo "运行所有练习题测试"
	@echo "========================================================"
	@echo ""
	@./test_all.sh

.PHONY: test1
test1: exercise1_broadcast
	@echo "测试练习1..."
	@./exercise1_broadcast

.PHONY: test2
test2: exercise2_reducescatter
	@echo "测试练习2..."
	@./exercise2_reducescatter

.PHONY: test3
test3: exercise3_ring_allgather
	@echo "测试练习3..."
	@./exercise3_ring_allgather

.PHONY: test4
test4: exercise4_benchmark
	@echo "测试练习4..."
	@./exercise4_benchmark

.PHONY: test5
test5: exercise5_multiprocess
	@echo "测试练习5（多进程模式）..."
	@./run_multiprocess.sh

# ============================================================================
# 清理目标
# ============================================================================

.PHONY: clean
clean:
	@echo "清理编译文件..."
	rm -f $(EXERCISES)
	@echo "✓ 清理完成"

# ============================================================================
# 帮助信息
# ============================================================================

.PHONY: help
help:
	@echo "NCCL 练习题编译系统"
	@echo ""
	@echo "可用目标："
	@echo "  make all          - 编译所有练习题"
	@echo "  make exercise1    - 编译练习1 (Broadcast)"
	@echo "  make exercise2    - 编译练习2 (ReduceScatter)"
	@echo "  make exercise3    - 编译练习3 (环形 AllGather)"
	@echo "  make exercise4    - 编译练习4 (性能测试)"
	@echo "  make exercise5    - 编译练习5 (多进程多GPU - PyTorch模式)"
	@echo "  make test         - 运行所有测试"
	@echo "  make test1        - 运行练习1测试"
	@echo "  make test2        - 运行练习2测试"
	@echo "  make test3        - 运行练习3测试"
	@echo "  make test4        - 运行练习4测试"
	@echo "  make test5        - 运行练习5测试（多进程）"
	@echo "  make clean        - 清理所有编译文件"
	@echo "  make help         - 显示此帮助信息"
	@echo ""
	@echo "环境变量："
	@echo "  NCCL_HOME         - NCCL 安装路径 (默认: /usr)"
	@echo "  CUDA_HOME         - CUDA 安装路径 (默认: /usr/local/cuda)"
	@echo "  NCCL_DEBUG        - NCCL 调试级别 (INFO, WARN, etc.)"
	@echo ""
	@echo "示例："
	@echo "  make NCCL_HOME=/opt/nccl"
	@echo "  NCCL_DEBUG=INFO make test1"
	@echo ""
