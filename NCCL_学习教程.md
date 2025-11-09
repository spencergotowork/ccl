# NCCL 学习教程

欢迎学习 NCCL（NVIDIA Collective Communications Library）！本教程将通过示例和练习帮助你掌握 NCCL 的使用。

---

## 目录

1. [NCCL 基础概念](#1-nccl-基础概念)
2. [示例学习](#2-示例学习)
3. [练习题](#3-练习题)
4. [测试和验证](#4-测试和验证)

---

## 1. NCCL 基础概念

### 1.1 什么是 NCCL？

NCCL 是 NVIDIA 开发的高性能集合通信库，专门为多 GPU 通信优化。它广泛应用于深度学习训练中的梯度同步和数据并行。

### 1.2 核心概念

#### 通信器（Communicator）
- **定义**：通信器是一组参与通信的 GPU 的集合
- **类型**：`ncclComm_t`
- **作用**：管理 GPU 间的通信通道和拓扑信息

#### 排名（Rank）
- **定义**：每个 GPU 在通信组中的唯一标识符
- **范围**：0 到 (N-1)，其中 N 是 GPU 总数
- **用途**：识别通信的源和目标

#### 集合通信操作

| 操作 | 说明 | 使用场景 |
|------|------|----------|
| **AllReduce** | 所有 GPU 参与计算并获得相同结果 | 梯度同步 |
| **Broadcast** | 一个 GPU 的数据广播到所有 GPU | 参数分发 |
| **Reduce** | 多个 GPU 数据聚合到一个 GPU | 结果收集 |
| **AllGather** | 收集所有 GPU 数据并分发给每个 GPU | 数据汇总 |
| **ReduceScatter** | 聚合数据并分散到各 GPU | 分布式计算 |
| **Send/Recv** | 点对点通信 | 定制化通信模式 |

### 1.3 NCCL 程序基本流程

```
1. 初始化 CUDA 设备
   ↓
2. 创建 NCCL 通信器
   ↓
3. 分配 GPU 内存
   ↓
4. 执行集合通信操作
   ↓
5. 同步和验证结果
   ↓
6. 清理资源
```

---

## 2. 示例学习

### 示例 1：单进程多 GPU 通信器初始化

这是最简单的 NCCL 使用示例，展示如何在单个进程中为多个 GPU 创建通信器。

**关键代码**：
```c
// 获取 GPU 数量
cudaGetDeviceCount(&num_gpus);

// 创建通信器数组
ncclComm_t *comms = (ncclComm_t*)malloc(num_gpus * sizeof(ncclComm_t));

// 初始化所有通信器
ncclCommInitAll(comms, num_gpus, NULL);
```

**学习要点**：
- `ncclCommInitAll()` 是最简单的初始化方法
- 适用于单节点多 GPU 场景
- 自动分配 rank（0, 1, 2...）

**代码位置**：`examples/01_communicators/01_multiple_devices_single_process/main.cc`

---

### 示例 2：AllReduce 集合通信

AllReduce 是最常用的集合通信操作，所有 GPU 都参与计算并获得相同的结果。

**通信模式**：
```
GPU 0: [1.0] ─┐
GPU 1: [2.0] ─┼─→ AllReduce (Sum) ─→ 所有 GPU: [6.0]
GPU 2: [3.0] ─┘
```

**关键代码**：
```c
// 执行 AllReduce 操作
ncclGroupStart();
for (int i = 0; i < num_gpus; i++) {
    ncclAllReduce(sendbuff[i], recvbuff[i], size,
                  ncclFloat, ncclSum, comms[i], streams[i]);
}
ncclGroupEnd();
```

**学习要点**：
- `ncclGroupStart/End` 用于批量操作，避免死锁
- 支持多种归约操作：Sum、Prod、Max、Min
- 所有 GPU 获得相同的结果

**代码位置**：`examples/03_collectives/01_allreduce/main.cc`

---

### 示例 3：点对点通信（Send/Recv）

点对点通信允许 GPU 间的直接数据传输，适用于自定义通信模式。

**通信模式（环形）**：
```
GPU 0 → GPU 1 → GPU 2 → GPU 3 → GPU 0
```

**关键代码**：
```c
ncclGroupStart();
for (int i = 0; i < num_gpus; i++) {
    int send_peer = (i + 1) % num_gpus;  // 下一个 GPU
    int recv_peer = (i - 1 + num_gpus) % num_gpus;  // 上一个 GPU

    ncclSend(sendbuff[i], size, ncclFloat, send_peer, comms[i], streams[i]);
    ncclRecv(recvbuff[i], size, ncclFloat, recv_peer, comms[i], streams[i]);
}
ncclGroupEnd();
```

**学习要点**：
- Send 和 Recv 必须成对使用
- 使用 Group 操作避免死锁
- 适用于环形、网格等自定义拓扑

**代码位置**：`examples/02_point_to_point/01_ring_pattern/main.cc`

---

## 3. 练习题

现在轮到你来实践了！完成以下练习题以巩固所学知识。

### 练习 1：Broadcast 操作（基础）

**任务**：实现一个 Broadcast 操作，将 GPU 0 的数据广播到所有其他 GPU。

**要求**：
- 使用单进程多 GPU 模式
- GPU 0 初始化数据为 `[1.0, 2.0, 3.0, ..., 1024.0]`
- 其他 GPU 初始化数据为 0
- 广播后所有 GPU 应该有相同的数据

**提示**：
- 使用 `ncclBroadcast()` API
- 语法：`ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)`

**文件位置**：`nccl_exercises/exercise1_broadcast.cc`

---

### 练习 2：ReduceScatter 操作（中级）

**任务**：实现一个 ReduceScatter 操作，将所有 GPU 的数据求和后分散到各个 GPU。

**要求**：
- 使用 4 个 GPU（如果可用）
- 每个 GPU 有 1024 个浮点数
- GPU i 初始化数据为值 i
- ReduceScatter 后，每个 GPU 应该得到 1/4 的总和结果

**通信模式**：
```
GPU 0: [0,0,0,...] (1024个)  ─┐
GPU 1: [1,1,1,...] (1024个)  ─┼─→ ReduceScatter ─→ GPU 0: [0,0,...] (256个)
GPU 2: [2,2,2,...] (1024个)  ─┤                    GPU 1: [6,6,...] (256个)
GPU 3: [3,3,3,...] (1024个)  ─┘                    GPU 2: [6,6,...] (256个)
                                                    GPU 3: [6,6,...] (256个)
```

**提示**：
- 使用 `ncclReduceScatter()` API
- 每个 GPU 接收的数据量是总数据的 1/N

**文件位置**：`nccl_exercises/exercise2_reducescatter.cc`

---

### 练习 3：自定义环形 AllGather（进阶）

**任务**：使用 Send/Recv 实现一个环形 AllGather 操作。

**要求**：
- 不使用 `ncclAllGather()`，只使用 `ncclSend/Recv`
- 每个 GPU 初始有不同的数据
- 最终每个 GPU 收集到所有 GPU 的数据

**算法思路**：
```
步骤 1: GPU i 发送自己的数据给 GPU (i+1)
步骤 2: GPU i 发送收到的数据给 GPU (i+1)
...
步骤 N: 完成所有数据收集
```

**提示**：
- 需要多轮 Send/Recv
- 使用临时缓冲区存储中间结果
- 总共需要 (N-1) 轮通信

**文件位置**：`nccl_exercises/exercise3_ring_allgather.cc`

---

### 练习 4：性能测试工具（高级）

**任务**：编写一个 NCCL 性能测试工具，测量不同数据大小下的 AllReduce 带宽。

**要求**：
- 测试数据大小：1KB, 1MB, 16MB, 128MB, 1GB
- 每个大小运行 10 次取平均值
- 计算并输出：
  - 延迟（毫秒）
  - 带宽（GB/s）
  - 算法带宽（Bus Bandwidth）

**输出格式**：
```
Size        Latency(ms)    Bandwidth(GB/s)    Algo-BW(GB/s)
1 KB        0.05           0.02               0.04
1 MB        0.12           8.33               16.66
16 MB       0.85           18.82              37.64
...
```

**提示**：
- 使用 CUDA Events 进行精确计时
- 算法带宽 = 数据大小 × 2 × (N-1) / N / 时间
- 预热（warm-up）运行很重要

**文件位置**：`nccl_exercises/exercise4_benchmark.cc`

---

## 4. 测试和验证

### 4.1 编译练习题

我们提供了一个 Makefile 来编译所有练习题：

```bash
cd nccl_exercises
make all
```

### 4.2 运行测试

每个练习都有对应的测试脚本：

```bash
# 练习 1
./test_exercise1.sh

# 练习 2
./test_exercise2.sh

# 练习 3
./test_exercise3.sh

# 练习 4
./test_exercise4.sh
```

### 4.3 验证结果

测试脚本会自动验证结果的正确性并输出：
- ✅ **PASS**：结果正确
- ❌ **FAIL**：结果错误，请检查代码

### 4.4 调试技巧

如果遇到问题，可以使用以下环境变量：

```bash
# 开启详细日志
NCCL_DEBUG=INFO ./exercise1_broadcast

# 查看拓扑信息
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH ./exercise1_broadcast

# 禁用某些优化（用于调试）
NCCL_ALGO=RING ./exercise1_broadcast
```

---

## 5. 进阶学习

完成练习题后，你可以继续学习：

1. **多进程 NCCL**：使用 MPI 实现多节点通信
   - 查看 `examples/01_communicators/03_one_device_per_process_mpi/`

2. **用户缓冲注册**：消除内部拷贝开销
   - 查看 `examples/04_user_buffer_registration/`

3. **对称内存**：超低延迟通信（NCCL 2.27+）
   - 查看 `examples/05_symmetric_memory/`

4. **设备 API**：从 GPU 内核直接调用 NCCL
   - 查看 `examples/06_device_api/`

---

## 6. 学习检查清单

完成以下检查项以确保你掌握了 NCCL 基础：

- [ ] 理解 NCCL 通信器、rank、size 概念
- [ ] 能够初始化单进程多 GPU 通信器
- [ ] 掌握 AllReduce 操作的使用
- [ ] 理解 ncclGroupStart/End 的作用
- [ ] 能够使用 Send/Recv 实现点对点通信
- [ ] 完成练习 1：Broadcast
- [ ] 完成练习 2：ReduceScatter
- [ ] 完成练习 3：自定义 AllGather
- [ ] 完成练习 4：性能测试
- [ ] 能够调试 NCCL 程序并解决常见错误

---

## 7. 常见问题

### Q1: 为什么需要 ncclGroupStart/End？

**A**: 在单进程多 GPU 场景中，多个通信操作需要协调。GroupStart/End 告诉 NCCL 这些操作是一组的，可以同时开始，避免死锁。

### Q2: AllReduce 和 Reduce + Broadcast 有什么区别？

**A**:
- AllReduce 更高效，一次操作完成
- Reduce + Broadcast 需要两次操作，但更灵活

### Q3: 如何选择合适的通信算法？

**A**: NCCL 会自动选择，但你可以通过环境变量强制指定：
- `NCCL_ALGO=RING`：适合大数据
- `NCCL_ALGO=TREE`：适合小数据
- `NCCL_ALGO=COLLNET`：适合带网络加速的场景

---

## 8. 参考资源

- [NCCL 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)
- [NCCL GitHub](https://github.com/NVIDIA/nccl)
- [NCCL Tests](https://github.com/NVIDIA/nccl-tests)
- [本仓库的开发学习文档](./NCCL_开发学习文档.md)

---

祝学习愉快！如果完成了所有练习，你已经掌握了 NCCL 的核心用法！🎉
