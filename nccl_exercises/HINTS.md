# 练习题提示和解题指南

如果你在完成练习时遇到困难，可以参考这份逐步提示。建议先自己尝试，实在卡住再查看提示。

---

## 练习1：Broadcast 操作

### 提示 1：初始化部分

<details>
<summary>点击查看 TODO 1-4 的提示</summary>

**TODO 1: 获取 GPU 数量**
```c
CUDACHECK(cudaGetDeviceCount(&num_gpus));
```

**TODO 2: 分配数组**
```c
comms = (ncclComm_t*)malloc(num_gpus * sizeof(ncclComm_t));
streams = (cudaStream_t*)malloc(num_gpus * sizeof(cudaStream_t));
data = (float**)malloc(num_gpus * sizeof(float*));
```

**TODO 3: 初始化通信器**
```c
NCCLCHECK(ncclCommInitAll(comms, num_gpus, NULL));
```

**TODO 4: 创建流和分配内存**
```c
CUDACHECK(cudaStreamCreate(&streams[i]));
CUDACHECK(cudaMalloc(&data[i], SIZE * sizeof(float)));
```
</details>

### 提示 2：核心 Broadcast 操作

<details>
<summary>点击查看 TODO 5 的详细提示</summary>

**步骤 1：开始组操作**
```c
NCCLCHECK(ncclGroupStart());
```

**步骤 2：对每个 GPU 调用 ncclBroadcast**
```c
for (int i = 0; i < num_gpus; i++) {
    NCCLCHECK(ncclBroadcast(
        data[i],        // sendbuff（也用作 recvbuff）
        data[i],        // recvbuff
        SIZE,           // count
        ncclFloat,      // datatype
        ROOT,           // root（广播源，这里是 0）
        comms[i],       // communicator
        streams[i]      // stream
    ));
}
```

**步骤 3：结束组操作**
```c
NCCLCHECK(ncclGroupEnd());
```

**关键点**：
- sendbuff 和 recvbuff 可以是同一个缓冲区
- ROOT 参数指定广播源（这里是 GPU 0）
- 必须用 GroupStart/End 包裹
</details>

### 提示 3：清理资源

<details>
<summary>点击查看 TODO 6 的提示</summary>

```c
// 销毁通信器
for (int i = 0; i < num_gpus; i++) {
    NCCLCHECK(ncclCommDestroy(comms[i]));
}

// 释放 GPU 内存和流
for (int i = 0; i < num_gpus; i++) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaFree(data[i]));
    CUDACHECK(cudaStreamDestroy(streams[i]));
}

// 释放主机内存
free(comms);
free(streams);
free(data);
```
</details>

---

## 练习2：ReduceScatter 操作

### 提示 1：理解 ReduceScatter

<details>
<summary>点击理解 ReduceScatter 的工作原理</summary>

**ReduceScatter 做了什么？**

1. **Reduce**：将所有 GPU 的数据按位置求和
2. **Scatter**：将求和结果分成 N 份，每个 GPU 得到一份

**示例（4个GPU，每个发送4个元素）**：
```
发送阶段：
GPU 0: [0, 0, 0, 0]
GPU 1: [1, 1, 1, 1]
GPU 2: [2, 2, 2, 2]
GPU 3: [3, 3, 3, 3]

求和后：[6, 6, 6, 6]

接收阶段（分成4份，每个GPU得1个）：
GPU 0: [6]  (第1份)
GPU 1: [6]  (第2份)
GPU 2: [6]  (第3份)
GPU 3: [6]  (第4份)
```
</details>

### 提示 2：关键参数

<details>
<summary>点击查看 ReduceScatter API 的关键参数</summary>

```c
ncclReduceScatter(
    sendbuff[i],      // 发送缓冲区（大小：TOTAL_SIZE）
    recvbuff[i],      // 接收缓冲区（大小：recv_count）
    recv_count,       // 接收元素数量（注意：不是总数！）
    ncclFloat,        // 数据类型
    ncclSum,          // 归约操作（求和）
    comms[i],         // 通信器
    streams[i]        // 流
);
```

**关键点**：
- `recv_count = TOTAL_SIZE / num_gpus`
- 第三个参数是每个 GPU **接收**的元素数量，不是发送的！
</details>

### 提示 3：完整实现

<details>
<summary>点击查看 TODO 5 的完整代码</summary>

```c
NCCLCHECK(ncclGroupStart());

for (int i = 0; i < num_gpus; i++) {
    NCCLCHECK(ncclReduceScatter(
        sendbuff[i],
        recvbuff[i],
        recv_count,     // 每个 GPU 接收的元素数量
        ncclFloat,
        ncclSum,
        comms[i],
        streams[i]
    ));
}

NCCLCHECK(ncclGroupEnd());
```
</details>

---

## 练习3：环形 AllGather

### 提示 1：理解环形拓扑

<details>
<summary>点击理解环形 AllGather 算法</summary>

**环形拓扑**：
```
GPU 0 -> GPU 1 -> GPU 2 -> GPU 3 -> GPU 0
```

**算法流程（以4个GPU为例）**：

**初始状态**：
- GPU 0: [0, -, -, -]
- GPU 1: [-, 1, -, -]
- GPU 2: [-, -, 2, -]
- GPU 3: [-, -, -, 3]

**轮次 1**：每个GPU将自己的数据发给下一个
- GPU 0 发送位置0的数据给 GPU 1
- GPU 1 发送位置1的数据给 GPU 2
- GPU 2 发送位置2的数据给 GPU 3
- GPU 3 发送位置3的数据给 GPU 0

**轮次 1 后**：
- GPU 0: [0, -, -, 3]
- GPU 1: [0, 1, -, -]
- GPU 2: [-, 1, 2, -]
- GPU 3: [-, -, 2, 3]

**轮次 2**：继续转发...

**轮次 3**：完成！
</details>

### 提示 2：索引计算公式

<details>
<summary>点击查看最关键的索引计算</summary>

在第 `step` 轮，GPU `i` 需要计算：

```c
// 要发送的数据块索引（我当前拥有哪个数据块要转发）
int send_chunk = (i - step + num_gpus) % num_gpus;

// 要接收的数据块索引（我要接收哪个数据块）
int recv_chunk = (i - step - 1 + num_gpus) % num_gpus;

// 发送目标（下一个 GPU）
int send_peer = (i + 1) % num_gpus;

// 接收源（上一个 GPU）
int recv_peer = (i - 1 + num_gpus) % num_gpus;
```

**为什么要这样计算？**
- `send_chunk`：在环形传递中，每轮我转发的是 `step` 步之前我自己的数据块
- `recv_chunk`：我接收的是我的上一个 GPU 正在转发的数据块
- `+ num_gpus`：避免负数模运算的问题
</details>

### 提示 3：完整实现

<details>
<summary>点击查看 TODO 5 的完整代码</summary>

```c
for (int step = 0; step < num_gpus - 1; step++) {
    printf("  轮次 %d/%d\n", step + 1, num_gpus - 1);

    NCCLCHECK(ncclGroupStart());

    for (int i = 0; i < num_gpus; i++) {
        // 计算索引
        int send_chunk = (i - step + num_gpus) % num_gpus;
        int recv_chunk = (i - step - 1 + num_gpus) % num_gpus;
        int send_peer = (i + 1) % num_gpus;
        int recv_peer = (i - 1 + num_gpus) % num_gpus;

        // 发送和接收
        NCCLCHECK(ncclSend(
            data[i] + send_chunk * CHUNK_SIZE,  // 发送缓冲区起始位置
            CHUNK_SIZE,                          // 发送元素数量
            ncclFloat,
            send_peer,
            comms[i],
            streams[i]
        ));

        NCCLCHECK(ncclRecv(
            data[i] + recv_chunk * CHUNK_SIZE,  // 接收缓冲区起始位置
            CHUNK_SIZE,                          // 接收元素数量
            ncclFloat,
            recv_peer,
            comms[i],
            streams[i]
        ));
    }

    NCCLCHECK(ncclGroupEnd());

    // 同步此轮操作
    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }
}
```
</details>

---

## 练习4：性能测试工具

### 提示 1：预热的重要性

<details>
<summary>为什么需要预热？</summary>

**预热（Warm-up）的目的**：
1. GPU 的第一次操作通常较慢（初始化开销）
2. CUDA 内核需要加载到 GPU
3. 内存访问模式需要建立
4. 缓存需要填充

**不预热的后果**：第一次测量会比实际性能慢很多，影响平均值

**实现**：
```c
for (int iter = 0; iter < warmup_iters; iter++) {
    NCCLCHECK(ncclGroupStart());
    for (int i = 0; i < num_gpus; i++) {
        NCCLCHECK(ncclAllReduce(
            sendbuff[i], recvbuff[i], result.count,
            ncclFloat, ncclSum, comms[i], streams[i]
        ));
    }
    NCCLCHECK(ncclGroupEnd());

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }
}
```
</details>

### 提示 2：使用 CUDA Events 计时

<details>
<summary>点击查看 CUDA Events 计时方法</summary>

**步骤 1：创建 Events**
```c
cudaEvent_t *start_events = (cudaEvent_t*)malloc(num_gpus * sizeof(cudaEvent_t));
cudaEvent_t *stop_events = (cudaEvent_t*)malloc(num_gpus * sizeof(cudaEvent_t));

for (int i = 0; i < num_gpus; i++) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaEventCreate(&start_events[i]));
    CUDACHECK(cudaEventCreate(&stop_events[i]));
}
```

**步骤 2：记录时间**
```c
// 记录开始
for (int i = 0; i < num_gpus; i++) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaEventRecord(start_events[i], streams[i]));
}

// 执行操作...

// 记录结束
for (int i = 0; i < num_gpus; i++) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaEventRecord(stop_events[i], streams[i]));
}
```

**步骤 3：计算时间**
```c
CUDACHECK(cudaSetDevice(0));
CUDACHECK(cudaEventSynchronize(stop_events[0]));

float iter_time_ms;
CUDACHECK(cudaEventElapsedTime(&iter_time_ms, start_events[0], stop_events[0]));
```
</details>

### 提示 3：带宽计算

<details>
<summary>点击查看带宽计算公式</summary>

**1. 普通带宽**：
```c
float time_s = result.latency_ms / 1000.0f;
float size_gb = (float)size_bytes / (1024.0f * 1024.0f * 1024.0f);
result.bandwidth_gbps = size_gb / time_s;
```

**2. 算法带宽**（考虑实际传输量）：
```c
// AllReduce 的实际数据传输量公式
float algo_factor = 2.0f * (num_gpus - 1) / num_gpus;
result.algo_bw_gbps = result.bandwidth_gbps * algo_factor;
```

**算法带宽的解释**：
- AllReduce 不只是简单的数据复制
- 每个 GPU 需要与其他 (N-1) 个 GPU 交换数据
- Ring 算法需要来回传递：系数是 2×(N-1)/N
</details>

---

## 通用调试技巧

### 1. 启用 NCCL 调试输出

```bash
NCCL_DEBUG=INFO ./exercise1_broadcast
```

### 2. 查看更详细的信息

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALL ./exercise1_broadcast
```

### 3. 检查 GPU 状态

```bash
nvidia-smi
watch -n 1 nvidia-smi  # 实时监控
```

### 4. 常见错误

**错误：未初始化的变量**
- 检查是否忘记分配内存
- 检查是否忘记初始化通信器

**错误：死锁**
- 确保使用了 `ncclGroupStart/End`
- 确保所有 GPU 都执行了相同的操作

**错误：结果不对**
- 检查数据初始化
- 检查索引计算
- 添加打印语句调试

---

## 查看完整答案

如果你完全卡住了，可以查看 `solutions/` 目录中的完整答案：

```bash
cat solutions/exercise1_broadcast_solution.cc
cat solutions/exercise2_reducescatter_solution.cc
cat solutions/exercise3_ring_allgather_solution.cc
cat solutions/exercise4_benchmark_solution.cc
```

**建议**：即使查看了答案，也要自己重新手打一遍代码，这样才能真正学会！

---

祝你成功完成所有练习！💪
