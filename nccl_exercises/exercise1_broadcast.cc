/*************************************************************************
 * 练习1：Broadcast 操作（基础）
 *
 * 任务：实现一个 Broadcast 操作，将 GPU 0 的数据广播到所有其他 GPU
 *
 * 要求：
 * 1. 使用单进程多 GPU 模式
 * 2. GPU 0 初始化数据为 [1.0, 2.0, 3.0, ..., 1024.0]
 * 3. 其他 GPU 初始化数据为 0
 * 4. 广播后所有 GPU 应该有相同的数据
 *
 * 学习目标：
 * - 理解 Broadcast 操作的含义
 * - 学习 ncclBroadcast API 的使用
 * - 掌握 ncclGroupStart/End 的用法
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
    const int SIZE = 1024;
    const int ROOT = 0;

    // ========================================================================
    // TODO 1: 获取 GPU 数量
    // ========================================================================
    // 提示: 使用 cudaGetDeviceCount(&num_gpus)

    // *** 在这里写你的代码 ***


    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    printf("使用 %d 个 GPU 进行 Broadcast 练习\n", num_gpus);

    // ========================================================================
    // TODO 2: 分配必要的数组
    // ========================================================================
    // 需要分配：通信器数组、流数组、数据缓冲区指针数组
    // 提示：
    //   ncclComm_t *comms = ...
    //   cudaStream_t *streams = ...
    //   float **data = ...

    // *** 在这里写你的代码 ***




    // ========================================================================
    // TODO 3: 初始化 NCCL 通信器
    // ========================================================================
    // 提示: 使用 ncclCommInitAll(comms, num_gpus, NULL)

    // *** 在这里写你的代码 ***


    printf("NCCL 通信器初始化完成\n");

    // ========================================================================
    // TODO 4: 为每个 GPU 创建流并分配内存
    // ========================================================================

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));

        // TODO: 创建 CUDA 流
        // 提示: cudaStreamCreate(&streams[i])

        // *** 在这里写你的代码 ***


        // TODO: 分配 GPU 内存
        // 提示: cudaMalloc(&data[i], SIZE * sizeof(float))

        // *** 在这里写你的代码 ***


        // 初始化数据
        if (i == ROOT) {
            // GPU 0: 初始化为 [1.0, 2.0, 3.0, ..., 1024.0]
            float *h_data = (float*)malloc(SIZE * sizeof(float));
            for (int j = 0; j < SIZE; j++) {
                h_data[j] = (float)(j + 1);
            }
            CUDACHECK(cudaMemcpy(data[i], h_data, SIZE * sizeof(float),
                                cudaMemcpyHostToDevice));
            free(h_data);
            printf("GPU %d 初始化数据: [1.0, 2.0, 3.0, ..., %d.0]\n", i, SIZE);
        } else {
            // 其他 GPU: 初始化为 0
            CUDACHECK(cudaMemset(data[i], 0, SIZE * sizeof(float)));
            printf("GPU %d 初始化数据为 0\n", i);
        }
    }

    // ========================================================================
    // TODO 5: 执行 Broadcast 操作（这是核心部分！）
    // ========================================================================
    // 提示:
    // 1. 使用 ncclGroupStart() 开始组操作
    // 2. 对每个 GPU 调用 ncclBroadcast
    // 3. API: ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)
    //    - sendbuff 和 recvbuff 可以是同一个缓冲区
    //    - count: SIZE
    //    - datatype: ncclFloat
    //    - root: ROOT (0)
    // 4. 使用 ncclGroupEnd() 结束组操作

    printf("\n开始 Broadcast 操作...\n");

    // *** 在这里写你的代码 ***
    // ncclGroupStart();
    // for (int i = 0; i < num_gpus; i++) {
    //     // 调用 ncclBroadcast
    // }
    // ncclGroupEnd();





    // 同步所有流
    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }

    printf("Broadcast 操作完成\n\n");

    // ========================================================================
    // 验证结果（这部分已经写好）
    // ========================================================================
    printf("验证结果:\n");
    bool success = true;

    for (int i = 0; i < num_gpus; i++) {
        float *h_data = (float*)malloc(SIZE * sizeof(float));
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMemcpy(h_data, data[i], SIZE * sizeof(float),
                            cudaMemcpyDeviceToHost));

        bool gpu_ok = true;
        for (int j = 0; j < 10; j++) {
            float expected = (float)(j + 1);
            if (h_data[j] != expected) {
                printf("  GPU %d 数据错误：data[%d] = %.1f，期望 %.1f\n",
                       i, j, h_data[j], expected);
                gpu_ok = false;
                success = false;
                break;
            }
        }

        if (gpu_ok) {
            printf("  GPU %d: ✓ 数据正确 [%.1f, %.1f, %.1f, ..., %.1f]\n",
                   i, h_data[0], h_data[1], h_data[2], h_data[SIZE-1]);
        }

        free(h_data);
    }

    // ========================================================================
    // TODO 6: 清理资源
    // ========================================================================
    // 提示：
    // 1. 销毁通信器: ncclCommDestroy(comms[i])
    // 2. 释放 GPU 内存: cudaFree(data[i])
    // 3. 销毁流: cudaStreamDestroy(streams[i])
    // 4. 释放主机内存: free(...)

    // *** 在这里写你的代码 ***
    // for (int i = 0; i < num_gpus; i++) {
    //     ...
    // }







    // ========================================================================
    // 输出结果
    // ========================================================================
    printf("\n");
    printf("=============================================================\n");
    if (success) {
        printf("✅ 练习1 通过！所有 GPU 都成功接收到广播的数据。\n");
    } else {
        printf("❌ 练习1 失败！请检查你的代码。\n");
    }
    printf("=============================================================\n");

    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
