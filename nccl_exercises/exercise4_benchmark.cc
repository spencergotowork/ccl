/*************************************************************************
 * 练习4：性能测试工具（高级）
 *
 * 任务：编写一个 NCCL 性能测试工具，测量不同数据大小下的 AllReduce 带宽
 *
 * 要求：
 * 1. 测试数据大小：1KB, 1MB, 16MB, 128MB, 256MB
 * 2. 每个大小运行多次取平均值
 * 3. 计算并输出：延迟（毫秒）、带宽（GB/s）、算法带宽（GB/s）
 *
 * 输出格式示例：
 *   Size        Count       Latency(ms)    Bandwidth(GB/s)    Algo-BW(GB/s)
 *   1 KB        256         0.05           0.02               0.04
 *   1 MB        262144      0.12           8.33               16.66
 *   ...
 *
 * 提示：
 * - 使用 CUDA Events 进行精确计时
 * - 算法带宽 = 数据大小 × 2 × (N-1) / N / 时间
 * - 需要预热（warm-up）运行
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

// 性能测试配置
typedef struct {
    size_t size_bytes;      // 数据大小（字节）
    int warmup_iters;       // 预热迭代次数
    int test_iters;         // 测试迭代次数
} BenchmarkConfig;

// 性能测试结果
typedef struct {
    size_t size_bytes;
    size_t count;           // 元素数量
    float latency_ms;       // 延迟（毫秒）
    float bandwidth_gbps;   // 带宽（GB/s）
    float algo_bw_gbps;     // 算法带宽（GB/s）
} BenchmarkResult;

// ============================================================================
// 函数：运行单次 AllReduce 性能测试
// ============================================================================
BenchmarkResult benchmark_allreduce(ncclComm_t *comms, cudaStream_t *streams,
                                   float **sendbuff, float **recvbuff,
                                   int num_gpus, size_t size_bytes,
                                   int warmup_iters, int test_iters) {
    BenchmarkResult result;
    result.size_bytes = size_bytes;
    result.count = size_bytes / sizeof(float);

    // ========================================================================
    // TODO 1: 预热阶段
    // ========================================================================
    // 提示：先运行几次操作让 GPU 预热，不计时

    // 你的代码：
    for (int iter = 0; iter < warmup_iters; iter++) {
        NCCLCHECK(ncclGroupStart());
        for (int i = 0; i < num_gpus; i++) {
            NCCLCHECK(ncclAllReduce(sendbuff[i], recvbuff[i], result.count,
                                   ncclFloat, ncclSum, comms[i], streams[i]));
        }
        NCCLCHECK(ncclGroupEnd());

        // 同步
        for (int i = 0; i < num_gpus; i++) {
            CUDACHECK(cudaSetDevice(i));
            CUDACHECK(cudaStreamSynchronize(streams[i]));
        }
    }


    // ========================================================================
    // TODO 2: 创建 CUDA Events 用于计时
    // ========================================================================
    // 提示：需要为每个 GPU 创建 start 和 stop events

    // 你的代码：
    cudaEvent_t *start_events = (cudaEvent_t*)malloc(num_gpus * sizeof(cudaEvent_t));
    cudaEvent_t *stop_events = (cudaEvent_t*)malloc(num_gpus * sizeof(cudaEvent_t));

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaEventCreate(&start_events[i]));
        CUDACHECK(cudaEventCreate(&stop_events[i]));
    }


    // ========================================================================
    // TODO 3: 测试阶段 - 计时多次运行
    // ========================================================================

    float total_time_ms = 0.0f;

    for (int iter = 0; iter < test_iters; iter++) {
        // TODO: 在所有 GPU 上记录开始时间
        for (int i = 0; i < num_gpus; i++) {
            CUDACHECK(cudaSetDevice(i));
            CUDACHECK(cudaEventRecord(start_events[i], streams[i]));
        }

        // TODO: 执行 AllReduce 操作
        NCCLCHECK(ncclGroupStart());
        for (int i = 0; i < num_gpus; i++) {
            NCCLCHECK(ncclAllReduce(sendbuff[i], recvbuff[i], result.count,
                                   ncclFloat, ncclSum, comms[i], streams[i]));
        }
        NCCLCHECK(ncclGroupEnd());

        // TODO: 记录结束时间
        for (int i = 0; i < num_gpus; i++) {
            CUDACHECK(cudaSetDevice(i));
            CUDACHECK(cudaEventRecord(stop_events[i], streams[i]));
        }

        // TODO: 同步并计算时间
        // 使用 GPU 0 的时间作为参考
        CUDACHECK(cudaSetDevice(0));
        CUDACHECK(cudaEventSynchronize(stop_events[0]));

        float iter_time_ms;
        CUDACHECK(cudaEventElapsedTime(&iter_time_ms, start_events[0], stop_events[0]));
        total_time_ms += iter_time_ms;
    }


    // ========================================================================
    // TODO 4: 计算性能指标
    // ========================================================================

    // 平均延迟
    result.latency_ms = total_time_ms / test_iters;

    // TODO: 计算带宽（GB/s）
    // 提示：带宽 = 数据大小(GB) / 时间(s)
    float time_s = result.latency_ms / 1000.0f;
    float size_gb = (float)size_bytes / (1024.0f * 1024.0f * 1024.0f);
    result.bandwidth_gbps = size_gb / time_s;

    // TODO: 计算算法带宽（GB/s）
    // 提示：算法带宽 = 数据大小 × 2 × (N-1) / N / 时间
    // 这个公式考虑了 AllReduce 的实际数据传输量
    float algo_factor = 2.0f * (num_gpus - 1) / num_gpus;
    result.algo_bw_gbps = result.bandwidth_gbps * algo_factor;


    // ========================================================================
    // TODO 5: 清理 Events
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaEventDestroy(start_events[i]));
        CUDACHECK(cudaEventDestroy(stop_events[i]));
    }

    free(start_events);
    free(stop_events);

    return result;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char* argv[]) {
    int num_gpus = 0;

    // 获取 GPU 数量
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
    BenchmarkConfig configs[NUM_TESTS] = {
        {1024,              5, 10},  // 1 KB
        {1024 * 1024,       5, 10},  // 1 MB
        {16 * 1024 * 1024,  3, 10},  // 16 MB
        {128 * 1024 * 1024, 3, 5},   // 128 MB
        {256 * 1024 * 1024, 3, 5},   // 256 MB
    };

    // ========================================================================
    // 初始化 NCCL
    // ========================================================================
    ncclComm_t *comms = (ncclComm_t*)malloc(num_gpus * sizeof(ncclComm_t));
    cudaStream_t *streams = (cudaStream_t*)malloc(num_gpus * sizeof(cudaStream_t));

    NCCLCHECK(ncclCommInitAll(comms, num_gpus, NULL));
    printf("NCCL 通信器初始化完成\n\n");

    // ========================================================================
    // 为每个 GPU 创建流
    // ========================================================================
    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamCreate(&streams[i]));
    }

    // ========================================================================
    // 分配最大的缓冲区
    // ========================================================================
    size_t max_size = configs[NUM_TESTS - 1].size_bytes;
    float **sendbuff = (float**)malloc(num_gpus * sizeof(float*));
    float **recvbuff = (float**)malloc(num_gpus * sizeof(float*));

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMalloc(&sendbuff[i], max_size));
        CUDACHECK(cudaMalloc(&recvbuff[i], max_size));

        // 初始化数据
        CUDACHECK(cudaMemset(sendbuff[i], i, max_size));
    }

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
    // 清理资源
    // ========================================================================
    for (int i = 0; i < num_gpus; i++) {
        NCCLCHECK(ncclCommDestroy(comms[i]));
    }

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaFree(sendbuff[i]));
        CUDACHECK(cudaFree(recvbuff[i]));
        CUDACHECK(cudaStreamDestroy(streams[i]));
    }

    free(comms);
    free(streams);
    free(sendbuff);
    free(recvbuff);

    printf("=============================================================\n");
    printf("✅ 练习4 完成！性能测试工具运行成功。\n");
    printf("=============================================================\n");

    return EXIT_SUCCESS;
}
