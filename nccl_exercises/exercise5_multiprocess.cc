/*************************************************************************
 * 练习5：多进程多GPU通信（PyTorch DDP 模式）
 *
 * 任务：使用多进程模式实现 AllReduce，每个进程管理一个GPU
 *
 * 这是 PyTorch DistributedDataParallel 的实际使用方式！
 *
 * 要求：
 * 1. 使用 fork() 或脚本多次运行来模拟多进程
 * 2. 每个进程只管理一个 GPU
 * 3. 使用 ncclCommInitRank() 而不是 ncclCommInitAll()
 * 4. 进程间需要协调 ncclUniqueId
 *
 * 学习目标：
 * - 理解 PyTorch DDP 的真实工作方式
 * - 掌握多进程 NCCL 编程
 * - 学习进程间协调机制
 *
 * 运行方式：
 *   方法1（手动）：
 *     RANK=0 WORLD_SIZE=2 ./exercise5_multiprocess &
 *     RANK=1 WORLD_SIZE=2 ./exercise5_multiprocess &
 *     wait
 *
 *   方法2（脚本）：见 run_multiprocess.sh
 *
 ************************************************************************/

#include "cuda_runtime.h"
#include "nccl.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <string.h>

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

// 简单的进程间通信：使用文件共享 ncclUniqueId
const char* ID_FILE = "/tmp/nccl_unique_id";

int main(int argc, char* argv[]) {
    // ========================================================================
    // 从环境变量获取进程信息（类似 PyTorch）
    // ========================================================================
    char* rank_env = getenv("RANK");
    char* world_size_env = getenv("WORLD_SIZE");

    if (!rank_env || !world_size_env) {
        fprintf(stderr, "错误：请设置 RANK 和 WORLD_SIZE 环境变量\n");
        fprintf(stderr, "示例：RANK=0 WORLD_SIZE=2 %s\n", argv[0]);
        return EXIT_FAILURE;
    }

    int rank = atoi(rank_env);
    int world_size = atoi(world_size_env);

    printf("进程启动: Rank %d/%d (PID: %d)\n", rank, world_size, getpid());

    // ========================================================================
    // TODO 1: 设置当前进程使用的 GPU
    // ========================================================================
    // 提示：每个进程只使用一个GPU，GPU ID = rank
    // 使用 cudaSetDevice(rank)

    // *** 在这里写你的代码 ***



    printf("Rank %d: 使用 GPU %d\n", rank, rank);

    // ========================================================================
    // TODO 2: 获取或创建 ncclUniqueId（进程间协调的关键！）
    // ========================================================================
    // 这是多进程 NCCL 最关键的部分！
    //
    // 工作原理：
    // 1. Rank 0 生成一个唯一ID
    // 2. Rank 0 将ID写入文件（或通过MPI等方式广播）
    // 3. 其他 ranks 从文件读取这个ID
    // 4. 所有进程使用相同的ID初始化通信器
    //
    // 在 PyTorch 中，这个过程由 torch.distributed 自动完成

    ncclUniqueId id;

    if (rank == 0) {
        // TODO: Rank 0 生成唯一ID并写入文件
        // 提示：
        //   1. ncclGetUniqueId(&id)
        //   2. 打开文件：open(ID_FILE, O_WRONLY | O_CREAT, 0666)
        //   3. 写入：write(fd, &id, sizeof(ncclUniqueId))
        //   4. 关闭文件

        printf("Rank 0: 生成 ncclUniqueId...\n");

        // *** 在这里写你的代码 ***





        printf("Rank 0: ncclUniqueId 已保存到 %s\n", ID_FILE);
    } else {
        // TODO: 其他 ranks 读取ID
        // 提示：
        //   1. 等待文件存在（可能需要 sleep 一下）
        //   2. 打开文件：open(ID_FILE, O_RDONLY)
        //   3. 读取：read(fd, &id, sizeof(ncclUniqueId))
        //   4. 关闭文件

        printf("Rank %d: 等待 ncclUniqueId...\n", rank);

        // 等待 rank 0 创建文件
        int wait_count = 0;
        while (access(ID_FILE, F_OK) != 0 && wait_count < 50) {
            usleep(100000);  // 睡眠 100ms
            wait_count++;
        }

        if (wait_count >= 50) {
            fprintf(stderr, "Rank %d: 超时等待 ncclUniqueId\n", rank);
            return EXIT_FAILURE;
        }

        // *** 在这里写你的代码 ***




        printf("Rank %d: ncclUniqueId 读取成功\n", rank);
    }

    // ========================================================================
    // TODO 3: 使用 ncclCommInitRank 初始化通信器
    // ========================================================================
    // 这是多进程模式的关键 API！
    //
    // API: ncclCommInitRank(&comm, world_size, id, rank)
    //
    // 与 ncclCommInitAll 的区别：
    // - ncclCommInitAll: 单进程初始化所有通信器
    // - ncclCommInitRank: 每个进程初始化自己的通信器

    ncclComm_t comm;

    printf("Rank %d: 初始化 NCCL 通信器...\n", rank);

    // *** 在这里写你的代码 ***



    printf("Rank %d: NCCL 通信器初始化完成\n", rank);

    // ========================================================================
    // TODO 4: 分配内存并初始化数据
    // ========================================================================

    const int SIZE = 1024 * 1024;  // 1M 个浮点数
    float *sendbuff, *recvbuff;
    cudaStream_t stream;

    // TODO: 创建流
    // *** 在这里写你的代码 ***



    // TODO: 分配 GPU 内存
    // *** 在这里写你的代码 ***



    // 初始化数据：每个进程的数据为 rank
    float *h_data = (float*)malloc(SIZE * sizeof(float));
    for (int i = 0; i < SIZE; i++) {
        h_data[i] = (float)rank;
    }
    CUDACHECK(cudaMemcpy(sendbuff, h_data, SIZE * sizeof(float),
                        cudaMemcpyHostToDevice));
    free(h_data);

    printf("Rank %d: 数据初始化完成（全部为 %.1f）\n", rank, (float)rank);

    // ========================================================================
    // TODO 5: 执行 AllReduce
    // ========================================================================
    // 注意：在多进程模式中，每个进程独立调用 AllReduce
    // 不需要 ncclGroupStart/End！

    printf("Rank %d: 执行 AllReduce...\n", rank);

    // *** 在这里写你的代码 ***
    // 提示：ncclAllReduce(sendbuff, recvbuff, SIZE, ncclFloat, ncclSum, comm, stream)



    // 同步
    CUDACHECK(cudaStreamSynchronize(stream));

    printf("Rank %d: AllReduce 完成\n", rank);

    // ========================================================================
    // 验证结果
    // ========================================================================
    float *h_result = (float*)malloc(SIZE * sizeof(float));
    CUDACHECK(cudaMemcpy(h_result, recvbuff, SIZE * sizeof(float),
                        cudaMemcpyDeviceToHost));

    // 期望结果：所有 ranks 的和 = 0+1+2+...+(world_size-1)
    float expected = (float)(world_size * (world_size - 1) / 2);

    bool success = true;
    for (int i = 0; i < 10; i++) {
        if (h_result[i] != expected) {
            printf("Rank %d: 数据错误 result[%d] = %.1f, 期望 %.1f\n",
                   rank, i, h_result[i], expected);
            success = false;
            break;
        }
    }

    if (success) {
        printf("Rank %d: ✓ 验证通过！结果为 %.1f\n", rank, expected);
    }

    free(h_result);

    // ========================================================================
    // TODO 6: 清理资源
    // ========================================================================

    // *** 在这里写你的代码 ***





    // Rank 0 清理临时文件
    if (rank == 0) {
        unlink(ID_FILE);
    }

    printf("Rank %d: 完成！\n", rank);

    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
