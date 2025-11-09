# NCCL 练习题

欢迎来到 NCCL 练习题！这里有 4 个精心设计的练习，帮助你从基础到高级逐步掌握 NCCL。

## 📚 开始之前

1. **阅读学习教程**：先阅读 `../NCCL_学习教程.md`
2. **查看示例代码**：浏览 `../examples/` 目录中的官方示例
3. **准备环境**：确保有至少 2 个可用的 GPU

## 🎯 练习题概览

| 练习 | 难度 | 主题 | 学习目标 |
|------|------|------|----------|
| 练习 1 | ⭐ 基础 | Broadcast | 学习广播操作，理解 root 概念 |
| 练习 2 | ⭐⭐ 中级 | ReduceScatter | 理解归约和分散的组合操作 |
| 练习 3 | ⭐⭐⭐ 进阶 | Send/Recv | 使用点对点通信实现集合操作 |
| 练习 4 | ⭐⭐⭐⭐ 高级 | 性能测试 | 掌握性能测量和优化技巧 |

## ⚠️ 重要说明

**这些是真正的练习题！**

- ✅ 每个练习文件中有 `TODO` 标记的地方需要**你自己填写代码**
- ✅ 代码框架已经提供，但核心逻辑需要你实现
- ✅ 如果遇到困难，可以查看 `HINTS.md` 获取提示
- ✅ 完整答案在 `solutions/` 目录，但建议先自己尝试
- ✅ 你需要真正理解 NCCL API 才能完成练习

**不要直接复制答案！自己动手写代码才能真正学会。**

## 🚀 快速开始

### 1. 开始第一个练习

```bash
cd nccl_exercises

# 打开练习文件，查找 TODO 标记
vim exercise1_broadcast.cc
# 或使用你喜欢的编辑器

# 填写 TODO 部分的代码
```

### 2. 编译和测试

```bash
# 编译你刚写的代码
make exercise1

# 运行测试
./exercise1_broadcast
```

### 3. 如果遇到困难

```bash
# 查看提示
cat HINTS.md

# 查看完整答案（最后的办法）
cat solutions/exercise1_broadcast_solution.cc
```

### 4. 继续其他练习

```bash
# 依次完成所有练习
make exercise2
./exercise2_reducescatter

make exercise3
./exercise3_ring_allgather

make exercise4
./exercise4_benchmark
```

### 5. 运行所有测试

```bash
./test_all.sh
```

## 📖 练习详情

### 练习 1：Broadcast 操作（基础）⭐

**目标**：实现将 GPU 0 的数据广播到所有其他 GPU。

**关键 API**：
```c
ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)
```

**期望结果**：
- 所有 GPU 都收到 GPU 0 的数据
- 数据内容：`[1.0, 2.0, 3.0, ..., 1024.0]`

**提示**：
- 记得使用 `ncclGroupStart/End`
- sendbuff 和 recvbuff 可以是同一个缓冲区

---

### 练习 2：ReduceScatter 操作（中级）⭐⭐

**目标**：实现所有 GPU 数据的求和，然后将结果分散到各个 GPU。

**关键 API**：
```c
ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)
```

**期望结果**：
- 每个 GPU 接收总数据的 1/N
- 每个接收的数据都是所有 GPU 对应位置的和

**提示**：
- `recvcount` 是每个 GPU 接收的元素数量
- 总数据大小必须能被 GPU 数量整除

---

### 练习 3：环形 AllGather（进阶）⭐⭐⭐

**目标**：仅使用 Send/Recv 实现 AllGather 操作。

**关键 API**：
```c
ncclSend(sendbuff, count, datatype, peer, comm, stream)
ncclRecv(recvbuff, count, datatype, peer, comm, stream)
```

**算法思路**：
1. 轮次 0：每个 GPU 有自己的数据
2. 轮次 1：传递给下一个 GPU
3. ...
4. 轮次 N-1：完成收集

**期望结果**：
- 每个 GPU 收集到所有 GPU 的数据
- 数据按 GPU 顺序排列

**提示**：
- 需要 `(N-1)` 轮通信
- 每轮都要同时 Send 和 Recv
- 注意计算正确的发送/接收 peer

---

### 练习 4：性能测试工具（高级）⭐⭐⭐⭐

**目标**：实现一个完整的 NCCL 性能测试工具。

**要求**：
- 测试多个数据大小
- 使用 CUDA Events 精确计时
- 计算带宽和算法带宽
- 包含预热阶段

**关键概念**：

1. **带宽计算**：
   ```
   Bandwidth (GB/s) = Data Size (GB) / Time (s)
   ```

2. **算法带宽**：
   ```
   Algo-BW = Bandwidth × 2 × (N-1) / N
   ```
   这个公式考虑了 AllReduce 的实际数据传输量。

**期望输出**：
```
Size        Count       Latency(ms)    Bandwidth(GB/s)    Algo-BW(GB/s)
1 KB        256         0.05           0.02               0.04
1 MB        262144      0.12           8.33               16.66
...
```

## 🔧 调试技巧

### 启用 NCCL 调试输出

```bash
NCCL_DEBUG=INFO ./exercise1_broadcast
```

### 查看详细的拓扑信息

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH ./exercise1_broadcast
```

### 强制使用特定算法

```bash
NCCL_ALGO=RING ./exercise1_broadcast
```

### 检查 GPU 状态

```bash
nvidia-smi
watch -n 1 nvidia-smi  # 实时监控
```

## ✅ 验证清单

完成每个练习后，检查以下项：

**练习 1**：
- [ ] 编译成功
- [ ] 运行无错误
- [ ] 所有 GPU 收到相同数据
- [ ] 输出显示 "练习1 通过"

**练习 2**：
- [ ] 编译成功
- [ ] 运行无错误
- [ ] 每个 GPU 接收正确数量的数据
- [ ] 数据值等于期望的和
- [ ] 输出显示 "练习2 通过"

**练习 3**：
- [ ] 编译成功
- [ ] 运行无错误
- [ ] 使用了 Send/Recv（没有用 AllGather）
- [ ] 所有 GPU 收集到完整数据
- [ ] 输出显示 "练习3 通过"

**练习 4**：
- [ ] 编译成功
- [ ] 运行无错误
- [ ] 输出了性能表格
- [ ] 带宽随数据大小变化合理
- [ ] 算法带宽正确计算

## 📊 常见问题

### Q1: 编译错误 "nccl.h: No such file or directory"

**A**: NCCL 库未正确安装或路径不对。尝试：
```bash
make NCCL_HOME=/path/to/nccl
```

### Q2: 运行时错误 "No CUDA devices found"

**A**: 检查：
- GPU 驱动是否正确安装：`nvidia-smi`
- CUDA 环境是否正确配置

### Q3: 所有 GPU 的结果都不对

**A**: 检查：
- 是否使用了 `ncclGroupStart/End`
- 是否正确同步了所有流
- 数据初始化是否正确

### Q4: 练习 3 总是失败

**A**: 环形 AllGather 是最复杂的练习。检查：
- 发送/接收的 peer 计算是否正确
- 数据块索引计算是否正确
- 是否完成了所有 (N-1) 轮通信

### Q5: 性能测试结果异常

**A**: 检查：
- 是否包含了预热阶段
- 是否正确使用了 CUDA Events
- 时间单位转换是否正确（ms vs s）

## 🎓 下一步学习

完成所有练习后，你可以：

1. **探索官方示例**：
   - `examples/01_communicators/03_one_device_per_process_mpi/` - 多进程 NCCL
   - `examples/04_user_buffer_registration/` - 用户缓冲注册
   - `examples/05_symmetric_memory/` - 对称内存
   - `examples/06_device_api/` - 设备 API

2. **性能优化**：
   - 研究不同算法的性能差异
   - 测试不同拓扑下的性能
   - 优化内存访问模式

3. **实际应用**：
   - 集成到深度学习训练代码中
   - 实现自定义的集合通信模式
   - 开发分布式应用

## 📚 参考资源

- [NCCL 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)
- [NCCL GitHub](https://github.com/NVIDIA/nccl)
- [NCCL Tests](https://github.com/NVIDIA/nccl-tests)
- [学习教程](../NCCL_学习教程.md)
- [开发文档](../NCCL_开发学习文档.md)

## 🤝 获取帮助

如果遇到问题：

1. 查看详细日志：`NCCL_DEBUG=INFO ./exercise*`
2. 阅读学习教程中的常见问题部分
3. 参考官方示例代码
4. 检查 GPU 状态和系统配置

---

祝学习愉快！完成所有练习后，你将能够熟练使用 NCCL 进行 GPU 间通信！🚀
