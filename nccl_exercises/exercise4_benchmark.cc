/*************************************************************************
 * 练习4：性能测试工具（高级）
 *
 * 任务：编写一个 NCCL 性能测试工具，测量不同数据大小下的 AllReduce 带宽
 *
 * 要求：
 * 1. 测试多个数据大小
 * 2. 每个大小运行多次取平均值
 * 3. 使用 CUDA Events 进行精确计时
 * 4. 计算并输出：延迟、带宽、算法带宽
 *
 * 学习目标：
 * - 掌握 CUDA Events 计时方法
 * - 理解预热（warm-up）的重要性
 * - 学习带宽计算公式
 * - 了解性能测试最佳实践
 *
 ************************************************************************/

#include "cuda_runtime.h"
#include "nccl.h"
#include <stdio.h>
#include <stdlib.h>

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t res = cmd;                           \
  if (res != ncclSuccess) {                         \
    fprintf(stderr, "NCCL error %s:%d '%s'\n",      \
            __FILE__, __LINE__,                     \
            ncclGetErrorString(res));               \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

#define CUDACHECK(cmd) do {                         \
  cudaError_t err = cmd;                            \
  if (err != cudaSuccess) {                         \
    fprintf(stderr, "CUDA error %s:%d '%s'\n",      \
            __FILE__, __LINE__,                     \
            cudaGetErrorString(err));               \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

// 性能测试结果结构
typedef struct {
    size_t size_bytes;
    size_t count;
    float latency_ms;
    float bandwidth_gbps;
    float algo_bw_gbps;
} BenchmarkResult;

// ============================================================================
// TODO: 实现性能测试函数（这是核心挑战！）
// ============================================================================
//
// 函数功能：
//   对给定数据大小运行 AllReduce 性能测试
//
// 参数说明：
//   - comms: NCCL 通信器数组
//   - streams: CUDA 流数组
//   - sendbuff, recvbuff: 数据缓冲区
//   - num_gpus: GPU 数量
//   - size_bytes: 测试数据大小（字节）
//   - warmup_iters: 预热迭代次数
//   - test_iters: 测试迭代次数
//
// 实现步骤：
//   1. 预热阶段：运行几次 AllReduce，不计时
//   2. 创建 CUDA Events 用于计时
//   3. 测试阶段：
//      - 记录开始时间
//      - 执行 AllReduce
//      - 记录结束时间
//      - 累加时间
//   4. 计算性能指标：
//      - 延迟 = 总时间 / 迭代次数
//      - 带宽 = 数据大小 / 时间
//      - 算法带宽 = 带宽 × 2 × (N-1) / N
//   5. 清理 Events
//
// 重要提示：
//   - 预热很重要！第一次运行通常较慢
//   - 使用 GPU 0 的时间作为参考
//   - 注意单位转换：字节 -> GB，毫秒 -> 秒
//
BenchmarkResult benchmark_allreduce(
    ncclComm_t *comms,
    cudaStream_t *streams,
    float **sendbuff,
    float **recvbuff,
    int num_gpus,
    size_t size_bytes,
    int warmup_iters,
    int test_iters)
{
    BenchmarkResult result;
    result.size_bytes = size_bytes;
    result.count = size_bytes / sizeof(float);

    // ========================================================================
    // TODO 1: 预热阶段
    // ========================================================================
    // 提示：运行 warmup_iters 次 AllReduce，不计时

    // *** 在这里写你的代码 ***






    // ========================================================================
    // TODO 2: 创建 CUDA Events 用于计时
    // ========================================================================
    // 提示：
    //   - 为每个 GPU 创建 start 和 stop events
    //   - cudaEventCreate(&event)

    // *** 在这里写你的代码 ***





    // ========================================================================
    // TODO 3: 测试阶段 - 运行多次并计时
    // ========================================================================
    // 提示：
    //   - 循环 test_iters 次
    //   - 每次循环：
    //     1. cudaEventRecord(start_event, stream) 记录开始
    //     2. 执行 AllReduce
    //     3. cudaEventRecord(stop_event, stream) 记录结束
    //     4. cudaEventSynchronize 等待完成
    //     5. cudaEventElapsedTime 计算时间
    //     6. 累加时间

    float total_time_ms = 0.0f;

    // *** 在这里写你的代码 ***













    // ========================================================================
    // TODO 4: 计算性能指标
    // ========================================================================
    //
    // 公式：
    //   延迟 = 平均时间（毫秒）
    //   带宽(GB/s) = 数据大小(GB) / 时间(秒)
    //   算法带宽(GB/s) = 带宽 × 2 × (N-1) / N
    //
    // 算法带宽解释：
    //   AllReduce 实际传输的数据量比表面看起来多
    //   对于 N 个 GPU，每个 GPU 需要：
    //   - 发送数据给其他 (N-1) 个 GPU
    //   - 接收来自其他 (N-1) 个 GPU 的数据
    //   总传输量 ≈ 数据大小 × 2 × (N-1) / N

    // 计算延迟
    result.latency_ms = total_time_ms / test_iters;

    // TODO: 计算带宽
    // 提示：
    //   float time_s = result.latency_ms / 1000.0f;
    //   float size_gb = (float)size_bytes / (1024.0f * 1024.0f * 1024.0f);
    //   result.bandwidth_gbps = ...

    // *** 在这里写你的代码 ***




    // TODO: 计算算法带宽
    // 提示：
    //   float algo_factor = 2.0f * (num_gpus - 1) / num_gpus;
    //   result.algo_bw_gbps = ...

    // *** 在这里写你的代码 ***



    // ========================================================================
    // TODO 5: 清理 Events
    // ========================================================================

    // *** 在这里写你的代码 ***




    return result;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char* argv[]) {
    int num_gpus = 0;

    CUDACHECK(cudaGetDeviceCount(&num_gpus));

    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    printf("=============================================================\n");
    printf("NCCL AllReduce 性能测试\n");
    printf("=============================================================\n");
    printf("GPU 数量: %d\n\n", num_gpus);

    // ========================================================================
    // 定义测试配置
    // ========================================================================
    const int NUM_TESTS = 5;
    typedef struct {
        size_t size_bytes;
        int warmup_iters;
        int test_iters;
    } TestConfig;

    TestConfig configs[NUM_TESTS] = {
        {1024,              5, 10},  // 1 KB
        {1024 * 1024,       5, 10},  // 1 MB
        {16 * 1024 * 1024,  3, 10},  // 16 MB
        {128 * 1024 * 1024, 3, 5},   // 128 MB
        {256 * 1024 * 1024, 3, 5},   // 256 MB
    };

    // ========================================================================
    // TODO: 初始化 NCCL
    // ========================================================================

    // *** 在这里写你的代码 ***




    printf("NCCL 通信器初始化完成\n\n");

    // ========================================================================
    // TODO: 为每个 GPU 创建流
    // ========================================================================

    // *** 在这里写你的代码 ***




    // ========================================================================
    // TODO: 分配最大的缓冲区
    // ========================================================================
    // 提示：找出 configs 中最大的 size_bytes

    size_t max_size = 0;
    // *** 在这里写你的代码 - 计算 max_size ***


    // *** 在这里写你的代码 - 分配缓冲区 ***




    printf("缓冲区分配完成（最大 %zu MB）\n\n", max_size / (1024 * 1024));

    // ========================================================================
    // 运行性能测试
    // ========================================================================
    printf("%-12s %-12s %-15s %-18s %-18s\n",
           "Size", "Count", "Latency(ms)", "Bandwidth(GB/s)", "Algo-BW(GB/s)");
    printf("--------------------------------------------------------------------\n");

    for (int i = 0; i < NUM_TESTS; i++) {
        BenchmarkResult result = benchmark_allreduce(
            comms, streams, sendbuff, recvbuff, num_gpus,
            configs[i].size_bytes,
            configs[i].warmup_iters,
            configs[i].test_iters
        );

        // 格式化输出大小
        char size_str[20];
        if (result.size_bytes < 1024) {
            sprintf(size_str, "%zu B", result.size_bytes);
        } else if (result.size_bytes < 1024 * 1024) {
            sprintf(size_str, "%zu KB", result.size_bytes / 1024);
        } else {
            sprintf(size_str, "%zu MB", result.size_bytes / (1024 * 1024));
        }

        printf("%-12s %-12zu %-15.4f %-18.2f %-18.2f\n",
               size_str,
               result.count,
               result.latency_ms,
               result.bandwidth_gbps,
               result.algo_bw_gbps);
    }

    printf("--------------------------------------------------------------------\n\n");

    // ========================================================================
    // TODO: 清理资源
    // ========================================================================

    // *** 在这里写你的代码 ***






    printf("=============================================================\n");
    printf("✅ 练习4 完成！性能测试工具运行成功。\n");
    printf("=============================================================\n");

    return EXIT_SUCCESS;
}
