/*************************************************************************
 * 练习3：自定义环形 AllGather（进阶）
 *
 * 任务：使用 Send/Recv 实现一个环形 AllGather 操作
 *
 * 要求：
 * 1. 不使用 ncclAllGather()，只使用 ncclSend/Recv
 * 2. 每个 GPU 初始有不同的数据（GPU i 的数据为 i）
 * 3. 最终每个 GPU 收集到所有 GPU 的数据
 *
 * 算法思路（环形 AllGather）：
 *   轮次 0: 每个 GPU 有自己的数据块
 *   轮次 1: GPU i 将自己的数据发送给 GPU (i+1)，从 GPU (i-1) 接收
 *   轮次 2: GPU i 将接收到的数据继续转发给 GPU (i+1)
 *   ...
 *   轮次 N-1: 完成所有数据收集
 *
 * 提示：
 * - 需要 (N-1) 轮通信
 * - 每轮中，每个 GPU 同时进行 Send 和 Recv
 * - 使用 ncclGroupStart/End 避免死锁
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

int main(int argc, char* argv[]) {
    int num_gpus = 0;
    const int CHUNK_SIZE = 256;  // 每个 GPU 的初始数据块大小

    // ========================================================================
    // TODO 1: 获取 GPU 数量
    // ========================================================================

    CUDACHECK(cudaGetDeviceCount(&num_gpus));

    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    int total_size = CHUNK_SIZE * num_gpus;  // 最终每个 GPU 的总数据大小

    printf("使用 %d 个 GPU 进行环形 AllGather 练习\n", num_gpus);
    printf("每个 GPU 初始数据块大小: %d，最终大小: %d\n", CHUNK_SIZE, total_size);

    // ========================================================================
    // TODO 2: 分配必要的数组
    // ========================================================================

    ncclComm_t *comms = NULL;
    cudaStream_t *streams = NULL;
    float **data = NULL;  // 数据缓冲区（用于存储所有收集的数据）

    comms = (ncclComm_t*)malloc(num_gpus * sizeof(ncclComm_t));
    streams = (cudaStream_t*)malloc(num_gpus * sizeof(cudaStream_t));
    data = (float**)malloc(num_gpus * sizeof(float*));

    // ========================================================================
    // TODO 3: 初始化 NCCL 通信器
    // ========================================================================

    NCCLCHECK(ncclCommInitAll(comms, num_gpus, NULL));
    printf("NCCL 通信器初始化完成\n");

    // ========================================================================
    // TODO 4: 为每个 GPU 分配内存并初始化数据
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamCreate(&streams[i]));

        // 分配足够存储所有数据的缓冲区
        CUDACHECK(cudaMalloc(&data[i], total_size * sizeof(float)));

        // 初始化数据：
        // GPU i 的第 i 个数据块设置为 i，其余为 0
        float *h_data = (float*)malloc(total_size * sizeof(float));
        for (int j = 0; j < total_size; j++) {
            if (j >= i * CHUNK_SIZE && j < (i + 1) * CHUNK_SIZE) {
                h_data[j] = (float)i;  // GPU i 的数据块
            } else {
                h_data[j] = -1.0f;  // 其他位置初始化为 -1
            }
        }
        CUDACHECK(cudaMemcpy(data[i], h_data, total_size * sizeof(float),
                            cudaMemcpyHostToDevice));
        free(h_data);

        printf("GPU %d 初始化：位置 [%d-%d) 为 %.1f，其余为 -1\n",
               i, i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE, (float)i);
    }

    // ========================================================================
    // TODO 5: 实现环形 AllGather 算法
    // ========================================================================
    // 算法说明：
    // - 总共需要 (num_gpus - 1) 轮通信
    // - 在第 step 轮：
    //   * GPU i 发送它在第 send_idx 位置的数据块给 GPU (i+1)
    //   * GPU i 从 GPU (i-1) 接收数据到第 recv_idx 位置
    //   * send_idx = (i - step + num_gpus) % num_gpus
    //   * recv_idx = (i - step - 1 + num_gpus) % num_gpus

    printf("\n开始环形 AllGather 操作...\n");

    // 你的代码：
    for (int step = 0; step < num_gpus - 1; step++) {
        printf("  轮次 %d/%d\n", step + 1, num_gpus - 1);

        NCCLCHECK(ncclGroupStart());

        for (int i = 0; i < num_gpus; i++) {
            // 计算发送和接收的数据块索引
            int send_chunk = (i - step + num_gpus) % num_gpus;
            int recv_chunk = (i - step - 1 + num_gpus) % num_gpus;

            // 计算发送和接收的 GPU
            int send_peer = (i + 1) % num_gpus;
            int recv_peer = (i - 1 + num_gpus) % num_gpus;

            // TODO: 实现 Send 和 Recv
            // 提示：
            // - Send: data[i] + send_chunk * CHUNK_SIZE
            // - Recv: data[i] + recv_chunk * CHUNK_SIZE
            // - count: CHUNK_SIZE

            // 你的代码：
            NCCLCHECK(ncclSend(data[i] + send_chunk * CHUNK_SIZE,
                              CHUNK_SIZE, ncclFloat, send_peer,
                              comms[i], streams[i]));

            NCCLCHECK(ncclRecv(data[i] + recv_chunk * CHUNK_SIZE,
                              CHUNK_SIZE, ncclFloat, recv_peer,
                              comms[i], streams[i]));
        }

        NCCLCHECK(ncclGroupEnd());

        // 同步此轮操作
        for (int i = 0; i < num_gpus; i++) {
            CUDACHECK(cudaSetDevice(i));
            CUDACHECK(cudaStreamSynchronize(streams[i]));
        }
    }

    printf("环形 AllGather 操作完成\n\n");

    // ========================================================================
    // TODO 6: 验证结果
    // ========================================================================
    // 每个 GPU 应该有完整的数据：
    // [0, 0, ..., 1, 1, ..., 2, 2, ..., N-1, N-1, ...]

    printf("验证结果:\n");
    bool success = true;

    for (int i = 0; i < num_gpus; i++) {
        float *h_data = (float*)malloc(total_size * sizeof(float));
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMemcpy(h_data, data[i], total_size * sizeof(float),
                            cudaMemcpyDeviceToHost));

        bool gpu_ok = true;
        for (int j = 0; j < total_size; j++) {
            int expected_gpu = j / CHUNK_SIZE;
            float expected_value = (float)expected_gpu;

            if (h_data[j] != expected_value) {
                printf("  GPU %d 数据错误：data[%d] = %.1f，期望 %.1f\n",
                       i, j, h_data[j], expected_value);
                gpu_ok = false;
                success = false;
                break;
            }
        }

        if (gpu_ok) {
            printf("  GPU %d: ✓ 成功收集所有数据 [", i);
            for (int g = 0; g < num_gpus; g++) {
                printf("%.0f", (float)g);
                if (g < num_gpus - 1) printf(", ");
            }
            printf("...]\n");
        }

        free(h_data);
    }

    // ========================================================================
    // TODO 7: 清理资源
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        NCCLCHECK(ncclCommDestroy(comms[i]));
    }

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaFree(data[i]));
        CUDACHECK(cudaStreamDestroy(streams[i]));
    }

    free(comms);
    free(streams);
    free(data);

    // ========================================================================
    // 输出结果
    // ========================================================================

    printf("\n");
    printf("=============================================================\n");
    if (success) {
        printf("✅ 练习3 通过！成功使用 Send/Recv 实现了环形 AllGather。\n");
    } else {
        printf("❌ 练习3 失败！请检查你的代码。\n");
    }
    printf("=============================================================\n");

    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
