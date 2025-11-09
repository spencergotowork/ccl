/*************************************************************************
 * 练习2：ReduceScatter 操作（中级）
 *
 * 任务：实现一个 ReduceScatter 操作，将所有 GPU 的数据求和后分散到各个 GPU
 *
 * 要求：
 * 1. 使用所有可用 GPU
 * 2. 每个 GPU 有 1024 个浮点数
 * 3. GPU i 初始化数据为值 i
 * 4. ReduceScatter 后，每个 GPU 应该得到 1/N 的总和结果
 *
 * 学习目标：
 * - 理解 ReduceScatter 操作：先归约再分散
 * - 学习如何计算 recvcount
 * - 掌握归约操作的验证方法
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
    const int TOTAL_SIZE = 1024;

    // ========================================================================
    // TODO 1: 获取 GPU 数量并检查
    // ========================================================================

    // *** 在这里写你的代码 ***


    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    if (TOTAL_SIZE % num_gpus != 0) {
        printf("错误：数据大小 %d 不能被 GPU 数量 %d 整除\n", TOTAL_SIZE, num_gpus);
        return EXIT_FAILURE;
    }

    int recv_count = TOTAL_SIZE / num_gpus;

    printf("使用 %d 个 GPU 进行 ReduceScatter 练习\n", num_gpus);
    printf("每个 GPU 发送 %d 个元素，接收 %d 个元素\n", TOTAL_SIZE, recv_count);

    // ========================================================================
    // TODO 2: 分配必要的数组
    // ========================================================================
    // 需要：comms, streams, sendbuff, recvbuff
    // 注意：sendbuff 大小为 TOTAL_SIZE，recvbuff 大小为 recv_count

    // *** 在这里写你的代码 ***





    // ========================================================================
    // TODO 3: 初始化 NCCL 通信器
    // ========================================================================

    // *** 在这里写你的代码 ***


    printf("NCCL 通信器初始化完成\n");

    // ========================================================================
    // TODO 4: 为每个 GPU 分配内存并初始化数据
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));

        // TODO: 创建流
        // *** 在这里写你的代码 ***


        // TODO: 分配发送缓冲区（大小：TOTAL_SIZE）
        // *** 在这里写你的代码 ***


        // TODO: 分配接收缓冲区（大小：recv_count）
        // *** 在这里写你的代码 ***


        // 初始化发送缓冲区：GPU i 的数据全部为 i
        float *h_send = (float*)malloc(TOTAL_SIZE * sizeof(float));
        for (int j = 0; j < TOTAL_SIZE; j++) {
            h_send[j] = (float)i;
        }
        CUDACHECK(cudaMemcpy(sendbuff[i], h_send, TOTAL_SIZE * sizeof(float),
                            cudaMemcpyHostToDevice));
        free(h_send);

        printf("GPU %d 初始化：发送缓冲区全部为 %.1f\n", i, (float)i);

        // 初始化接收缓冲区为 -1
        CUDACHECK(cudaMemset(recvbuff[i], 0xFF, recv_count * sizeof(float)));
    }

    // ========================================================================
    // TODO 5: 执行 ReduceScatter 操作（核心部分！）
    // ========================================================================
    // 提示:
    // API: ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)
    //
    // 参数说明：
    // - sendbuff: 发送缓冲区（大小 TOTAL_SIZE）
    // - recvbuff: 接收缓冲区（大小 recv_count）
    // - recvcount: 每个 GPU 接收的元素数量（注意不是总数！）
    // - datatype: ncclFloat
    // - op: ncclSum（求和操作）
    //
    // ReduceScatter 会：
    // 1. 将所有 GPU 的数据按位置求和
    // 2. 将结果分成 N 份
    // 3. 每个 GPU 得到其中一份

    printf("\n开始 ReduceScatter 操作...\n");

    // *** 在这里写你的代码 ***






    // 同步所有流
    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }

    printf("ReduceScatter 操作完成\n\n");

    // ========================================================================
    // 验证结果
    // ========================================================================
    float expected_sum = (float)(num_gpus * (num_gpus - 1) / 2);
    printf("验证结果（期望每个元素为 %.1f）:\n", expected_sum);

    bool success = true;

    for (int i = 0; i < num_gpus; i++) {
        float *h_recv = (float*)malloc(recv_count * sizeof(float));
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMemcpy(h_recv, recvbuff[i], recv_count * sizeof(float),
                            cudaMemcpyDeviceToHost));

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
    // TODO 6: 清理资源
    // ========================================================================

    // *** 在这里写你的代码 ***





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
