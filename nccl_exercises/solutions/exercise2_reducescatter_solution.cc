/*************************************************************************
 * 练习2：ReduceScatter 操作（中级）
 *
 * 任务：实现一个 ReduceScatter 操作，将所有 GPU 的数据求和后分散到各个 GPU
 *
 * 要求：
 * 1. 使用 4 个 GPU（或可用 GPU 数量）
 * 2. 每个 GPU 有 1024 个浮点数
 * 3. GPU i 初始化数据为值 i
 * 4. ReduceScatter 后，每个 GPU 应该得到 1/N 的总和结果
 *
 * 通信模式：
 *   GPU 0: [0,0,0,...] (1024个) ─┐
 *   GPU 1: [1,1,1,...] (1024个) ─┼─→ ReduceScatter ─→ GPU 0: [0,0,...] (256个)
 *   GPU 2: [2,2,2,...] (1024个) ─┤                    GPU 1: [6,6,...] (256个)
 *   GPU 3: [3,3,3,...] (1024个) ─┘                    GPU 2: [6,6,...] (256个)
 *                                                      GPU 3: [6,6,...] (256个)
 *
 * 提示：
 * - 使用 ncclReduceScatter() API
 * - 每个 GPU 接收的数据量是总数据的 1/N
 * - recvcount = sendcount / num_gpus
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
    const int TOTAL_SIZE = 1024;  // 每个 GPU 的总数据大小

    // ========================================================================
    // TODO 1: 获取 GPU 数量并检查
    // ========================================================================

    // 你的代码：
    CUDACHECK(cudaGetDeviceCount(&num_gpus));


    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    // 确保 TOTAL_SIZE 能被 num_gpus 整除
    if (TOTAL_SIZE % num_gpus != 0) {
        printf("错误：数据大小 %d 不能被 GPU 数量 %d 整除\n", TOTAL_SIZE, num_gpus);
        return EXIT_FAILURE;
    }

    int recv_count = TOTAL_SIZE / num_gpus;  // 每个 GPU 接收的数据量

    printf("使用 %d 个 GPU 进行 ReduceScatter 练习\n", num_gpus);
    printf("每个 GPU 发送 %d 个元素，接收 %d 个元素\n", TOTAL_SIZE, recv_count);

    // ========================================================================
    // TODO 2: 分配必要的数组
    // ========================================================================

    ncclComm_t *comms = NULL;
    cudaStream_t *streams = NULL;
    float **sendbuff = NULL;  // 发送缓冲区
    float **recvbuff = NULL;  // 接收缓冲区

    // 你的代码：
    comms = (ncclComm_t*)malloc(num_gpus * sizeof(ncclComm_t));
    streams = (cudaStream_t*)malloc(num_gpus * sizeof(cudaStream_t));
    sendbuff = (float**)malloc(num_gpus * sizeof(float*));
    recvbuff = (float**)malloc(num_gpus * sizeof(float*));


    // ========================================================================
    // TODO 3: 初始化 NCCL 通信器
    // ========================================================================

    // 你的代码：
    NCCLCHECK(ncclCommInitAll(comms, num_gpus, NULL));


    printf("NCCL 通信器初始化完成\n");

    // ========================================================================
    // TODO 4: 为每个 GPU 分配内存并初始化数据
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));

        // 创建流
        CUDACHECK(cudaStreamCreate(&streams[i]));

        // TODO: 分配发送和接收缓冲区
        // 提示：sendbuff 大小为 TOTAL_SIZE，recvbuff 大小为 recv_count

        // 你的代码：
        CUDACHECK(cudaMalloc(&sendbuff[i], TOTAL_SIZE * sizeof(float)));
        CUDACHECK(cudaMalloc(&recvbuff[i], recv_count * sizeof(float)));


        // 初始化发送缓冲区：GPU i 的数据全部为 i
        float *h_send = (float*)malloc(TOTAL_SIZE * sizeof(float));
        for (int j = 0; j < TOTAL_SIZE; j++) {
            h_send[j] = (float)i;
        }
        CUDACHECK(cudaMemcpy(sendbuff[i], h_send, TOTAL_SIZE * sizeof(float),
                            cudaMemcpyHostToDevice));
        free(h_send);

        printf("GPU %d 初始化：发送缓冲区全部为 %.1f\n", i, (float)i);

        // 初始化接收缓冲区为 -1（用于验证）
        CUDACHECK(cudaMemset(recvbuff[i], 0xFF, recv_count * sizeof(float)));
    }

    // ========================================================================
    // TODO 5: 执行 ReduceScatter 操作
    // ========================================================================
    // 提示：
    // ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)
    // 注意：recvcount 是每个 GPU 接收的元素数量，不是总数量

    printf("\n开始 ReduceScatter 操作...\n");

    // 你的代码：
    NCCLCHECK(ncclGroupStart());

    for (int i = 0; i < num_gpus; i++) {
        // TODO: 调用 ncclReduceScatter
        NCCLCHECK(ncclReduceScatter(sendbuff[i], recvbuff[i], recv_count,
                                   ncclFloat, ncclSum, comms[i], streams[i]));
    }

    NCCLCHECK(ncclGroupEnd());


    // 同步所有流
    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }

    printf("ReduceScatter 操作完成\n\n");

    // ========================================================================
    // TODO 6: 验证结果
    // ========================================================================
    // 计算期望值：
    // 对于 N 个 GPU，每个 GPU 的数据是 0, 1, 2, ..., N-1
    // 求和后每个位置的值都是 0+1+2+...+(N-1) = N*(N-1)/2

    float expected_sum = (float)(num_gpus * (num_gpus - 1) / 2);
    printf("验证结果（期望每个元素为 %.1f）:\n", expected_sum);

    bool success = true;

    for (int i = 0; i < num_gpus; i++) {
        float *h_recv = (float*)malloc(recv_count * sizeof(float));
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMemcpy(h_recv, recvbuff[i], recv_count * sizeof(float),
                            cudaMemcpyDeviceToHost));

        // 检查所有接收到的数据
        bool gpu_ok = true;
        for (int j = 0; j < recv_count; j++) {
            if (h_recv[j] != expected_sum) {
                printf("  GPU %d 数据错误：recvbuff[%d] = %.1f，期望 %.1f\n",
                       i, j, h_recv[j], expected_sum);
                gpu_ok = false;
                success = false;
                break;
            }
        }

        if (gpu_ok) {
            printf("  GPU %d: ✓ 接收到 %d 个元素，全部为 %.1f\n",
                   i, recv_count, expected_sum);
        }

        free(h_recv);
    }

    // ========================================================================
    // TODO 7: 清理资源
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

    // ========================================================================
    // 输出结果
    // ========================================================================

    printf("\n");
    printf("=============================================================\n");
    if (success) {
        printf("✅ 练习2 通过！ReduceScatter 操作正确完成。\n");
    } else {
        printf("❌ 练习2 失败！请检查你的代码。\n");
    }
    printf("=============================================================\n");

    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
