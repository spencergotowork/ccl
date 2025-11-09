/*************************************************************************
 * 练习3：自定义环形 AllGather（进阶）
 *
 * 任务：使用 Send/Recv 实现一个环形 AllGather 操作
 *
 * 要求：
 * 1. 不使用 ncclAllGather()，只使用 ncclSend 和 ncclRecv
 * 2. 每个 GPU 初始有不同的数据（GPU i 的数据为 i）
 * 3. 最终每个 GPU 收集到所有 GPU 的数据
 *
 * 学习目标：
 * - 理解如何用点对点通信实现集合操作
 * - 掌握环形通信拓扑
 * - 学习复杂的索引计算
 *
 * 算法提示：
 *   在环形拓扑中：GPU 0 -> GPU 1 -> GPU 2 -> ... -> GPU N-1 -> GPU 0
 *   需要 (N-1) 轮通信：
 *     轮次 0: 每个 GPU 将自己的数据发送给下一个
 *     轮次 1: 每个 GPU 将收到的数据继续转发
 *     ...
 *     轮次 N-1: 完成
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

    // *** 在这里写你的代码 ***


    if (num_gpus < 2) {
        printf("此练习需要至少 2 个 GPU，当前只有 %d 个\n", num_gpus);
        return EXIT_FAILURE;
    }

    int total_size = CHUNK_SIZE * num_gpus;

    printf("使用 %d 个 GPU 进行环形 AllGather 练习\n", num_gpus);
    printf("每个 GPU 初始数据块大小: %d，最终大小: %d\n", CHUNK_SIZE, total_size);

    // ========================================================================
    // TODO 2: 分配必要的数组
    // ========================================================================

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


        // TODO: 分配数据缓冲区（大小：total_size）
        // *** 在这里写你的代码 ***


        // 初始化数据：GPU i 的第 i 个数据块设置为 i，其余为 -1
        float *h_data = (float*)malloc(total_size * sizeof(float));
        for (int j = 0; j < total_size; j++) {
            if (j >= i * CHUNK_SIZE && j < (i + 1) * CHUNK_SIZE) {
                h_data[j] = (float)i;
            } else {
                h_data[j] = -1.0f;
            }
        }
        CUDACHECK(cudaMemcpy(data[i], h_data, total_size * sizeof(float),
                            cudaMemcpyHostToDevice));
        free(h_data);

        printf("GPU %d 初始化：位置 [%d-%d) 为 %.1f，其余为 -1\n",
               i, i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE, (float)i);
    }

    // ========================================================================
    // TODO 5: 实现环形 AllGather 算法（核心挑战！）
    // ========================================================================
    //
    // 算法详解：
    //
    // 环形拓扑：GPU 0 -> GPU 1 -> GPU 2 -> ... -> GPU (N-1) -> GPU 0
    //
    // 需要进行 (num_gpus - 1) 轮通信
    //
    // 在第 step 轮（step = 0 到 num_gpus-2）：
    //   - 每个 GPU i 需要：
    //     1. 计算要发送的数据块索引
    //     2. 计算要接收的数据块索引
    //     3. 计算发送目标 peer 和接收源 peer
    //     4. 同时执行 Send 和 Recv
    //
    // 索引计算公式（这是难点！）：
    //   send_chunk_idx = (i - step + num_gpus) % num_gpus
    //   recv_chunk_idx = (i - step - 1 + num_gpus) % num_gpus
    //   send_peer = (i + 1) % num_gpus
    //   recv_peer = (i - 1 + num_gpus) % num_gpus
    //
    // API 提示：
    //   ncclSend(buffer_pointer, count, datatype, peer, comm, stream)
    //   ncclRecv(buffer_pointer, count, datatype, peer, comm, stream)
    //
    // 重要提示：
    //   - 必须使用 ncclGroupStart/End 包裹 Send 和 Recv
    //   - 每轮结束后要同步所有流
    //   - buffer_pointer = data[i] + chunk_idx * CHUNK_SIZE
    //   - count = CHUNK_SIZE

    printf("\n开始环形 AllGather 操作...\n");

    // *** 在这里写你的代码 ***
    // for (int step = 0; step < num_gpus - 1; step++) {
    //     printf("  轮次 %d/%d\n", step + 1, num_gpus - 1);
    //
    //     ncclGroupStart();
    //     for (int i = 0; i < num_gpus; i++) {
    //         // 计算索引
    //         int send_chunk = ...
    //         int recv_chunk = ...
    //         int send_peer = ...
    //         int recv_peer = ...
    //
    //         // 发送和接收
    //         ncclSend(...);
    //         ncclRecv(...);
    //     }
    //     ncclGroupEnd();
    //
    //     // 同步
    //     ...
    // }











    printf("环形 AllGather 操作完成\n\n");

    // ========================================================================
    // 验证结果
    // ========================================================================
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
    // TODO 6: 清理资源
    // ========================================================================

    // *** 在这里写你的代码 ***





    printf("\n");
    printf("=============================================================\n");
    if (success) {
        printf("✅ 练习3 通过！成功使用 Send/Recv 实现了环形 AllGather。\n");
        printf("恭喜！这是最有挑战性的练习。\n");
    } else {
        printf("❌ 练习3 失败！\n");
        printf("提示：仔细检查索引计算和通信轮数\n");
    }
    printf("=============================================================\n");

    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
