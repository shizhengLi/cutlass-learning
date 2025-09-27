# Cutlass 源码解析与技术文档系列

## 文章 2: Cutlass 基础入门 - 安装配置与 Hello World 实践

### 1. 环境要求与安装配置

#### 1.1 系统要求

**硬件要求：**
- NVIDIA GPU 架构：Pascal (SM 6.0) 或更新版本
- 推荐架构：Ampere (SM 8.0)、Hopper (SM 9.0)、Blackwell (SM 10.0)
- 内存：至少 8GB GPU 显存，推荐 16GB+
- 存储空间：至少 5GB 可用空间

**软件要求：**
- CUDA Toolkit：11.0 或更高版本
- cuDNN：8.0 或更高版本（可选）
- CMake：3.18 或更高版本
- C++ 编译器：支持 C++17 标准
- Python：3.8 或更高版本（可选，用于 Python 绑定）

#### 1.2 安装步骤

**步骤 1：获取源码**
```bash
git clone https://github.com/NVIDIA/cutlass.git
cd cutlass
```

**步骤 2：环境配置**
```bash
# 设置 CUDA 路径
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# 验证 CUDA 安装
nvcc --version
```

**步骤 3：构建项目**
```bash
mkdir build
cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=80  # Ampere 架构
make -j$(nproc)
```

#### 1.3 验证安装

```bash
# 运行基础测试
./test/unit/gemm/device/test_gemm_f32n_f32n_f32n_tensor_op_f32_sm80

# 编译示例程序
cd examples/00_basic_gemm
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=80
make -j$(nproc)
```

### 2. Hello World - 第一个 GEMM 程序

让我们创建一个完整的 Cutlass GEMM 程序，实现矩阵乘法 C = αAB + βC。

#### 2.1 完整代码示例

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

// 错误检查宏
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

// 矩阵初始化函数
__global__ void initialize_matrix(float* matrix, int rows, int cols, float value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols) {
        matrix[i + j * rows] = value;
    }
}

// 参考实现（用于验证）
void reference_gemm(int M, int N, int K, float alpha,
                   const float* A, const float* B, float beta, float* C) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i + k * M] * B[k + j * K];
            }
            C[i + j * M] = alpha * sum + beta * C[i + j * M];
        }
    }
}

int main() {
    // 矩阵维度
    const int M = 512;  // A: M x K
    const int N = 512;  // B: K x N
    const int K = 512;  // C: M x N

    // GEMM 参数
    const float alpha = 1.0f;
    const float beta = 0.0f;

    std::cout << "Running Cutlass GEMM with matrix size: " << M << "x" << N << "x" << K << std::endl;

    // 分配主机内存
    std::vector<float> host_A(M * K);
    std::vector<float> host_B(K * N);
    std::vector<float> host_C(M * N);
    std::vector<float> host_C_ref(M * N);

    // 初始化矩阵数据
    for (int i = 0; i < M * K; ++i) host_A[i] = float(i % 100) / 100.0f;
    for (int i = 0; i < K * N; ++i) host_B[i] = float(i % 100) / 100.0f;
    for (int i = 0; i < M * N; ++i) host_C[i] = 0.0f;

    // 分配设备内存
    float *device_A, *device_B, *device_C;
    CHECK_CUDA(cudaMalloc(&device_A, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_B, K * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_C, M * N * sizeof(float)));

    // 拷贝数据到设备
    CHECK_CUDA(cudaMemcpy(device_A, host_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_B, host_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_C, host_C.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));

    // 定义 Cutlass GEMM 类型
    using CutlassGemm = cutlass::gemm::device::Gemm<
        float,                           // Element A
        cutlass::layout::ColumnMajor,    // Layout A
        float,                           // Element B
        cutlass::layout::ColumnMajor,    // Layout B
        float,                           // Element C
        cutlass::layout::ColumnMajor,    // Layout C
        float,                           // Element Accumulator
        cutlass::arch::OpClassSimt,      // SIMT operation
        cutlass::arch::Sm80,             // SM architecture
        cutlass::gemm::GemmShape<128, 128, 32>, // Threadblock shape
        cutlass::gemm::GemmShape<32, 64, 32>,   // Warp shape
        cutlass::gemm::GemmShape<8, 8, 4>,       // Instruction shape
        cutlass::epilogue::thread::LinearCombination<
            float, 1, float, float>,    // Epilogue
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, // Swizzle
        2                                 // Stages
    >;

    // 创建 GEMM 操作符
    CutlassGemm gemm_operator;

    // 准备参数
    CutlassGemm::Arguments args({
        M, N, K                         // Problem size
    }, {
        {device_A, M},                  // Tensor A
        {device_B, K},                  // Tensor B
        {device_C, M},                  // Tensor C
        {device_C, M},                  // Tensor D
        {alpha, beta}                   // Epilogue parameters
    });

    // 执行 GEMM
    std::cout << "Executing Cutlass GEMM..." << std::endl;
    cutlass::Status status = gemm_operator(args);

    if (status != cutlass::Status::kSuccess) {
        std::cerr << "GEMM failed with error: " << cutlassGetStatusString(status) << std::endl;
        return -1;
    }

    // 同步设备
    CHECK_CUDA(cudaDeviceSynchronize());

    // 拷贝结果回主机
    CHECK_CUDA(cudaMemcpy(host_C.data(), device_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // 计算参考结果
    std::cout << "Computing reference result..." << std::endl;
    reference_gemm(M, N, K, alpha, host_A.data(), host_B.data(), beta, host_C_ref.data());

    // 验证结果
    const float epsilon = 1e-5f;
    int errors = 0;
    for (int i = 0; i < M * N; ++i) {
        float diff = std::abs(host_C[i] - host_C_ref[i]);
        if (diff > epsilon) {
            if (errors < 10) {
                std::cout << "Error at index " << i << ": cutlass=" << host_C[i]
                         << ", ref=" << host_C_ref[i] << ", diff=" << diff << std::endl;
            }
            errors++;
        }
    }

    std::cout << "Verification: " << (errors == 0 ? "PASSED" : "FAILED") << std::endl;
    if (errors > 0) {
        std::cout << "Total errors: " << errors << " out of " << M * N << " elements" << std::endl;
    }

    // 清理资源
    CHECK_CUDA(cudaFree(device_A));
    CHECK_CUDA(cudaFree(device_B));
    CHECK_CUDA(cudaFree(device_C));

    return errors == 0 ? 0 : -1;
}
```

#### 2.2 编译和运行

```bash
# 创建 CMakeLists.txt
cmake_minimum_required(VERSION 3.18)
project(CutlassHelloWorld)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# 查找 CUDA
find_package(CUDA REQUIRED)

# 包含 Cutlass
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../include)

# 设置 CUDA 架构
set(CMAKE_CUDA_ARCHITECTURES 80)

# 添加可执行文件
cuda_add_executable(hello_gemm hello_gemm.cu)
target_link_libraries(hello_gemm ${CUDA_CUTENSOR_LIBRARIES})
```

编译运行：
```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=80
make -j$(nproc)
./hello_gemm
```

### 3. 核心概念解析

#### 3.1 GEMM 模板参数详解

```cpp
template <
  typename ElementA,           // 矩阵 A 的数据类型
  typename LayoutA,            // 矩阵 A 的内存布局
  typename ElementB,           // 矩阵 B 的数据类型
  typename LayoutB,            // 矩阵 B 的内存布局
  typename ElementC,           // 矩阵 C 的数据类型
  typename LayoutC,            // 矩阵 C 的内存布局
  typename ElementAccumulator, // 累积器的数据类型
  typename OperatorClass,      // 操作符类别 (SIMT/TensorOp)
  typename ArchTag,           // 架构标签
  typename ThreadblockShape,   // 线程块形状
  typename WarpShape,          // Warp 形状
  typename InstructionShape,   // 指令形状
  typename EpilogueOp,        // 后处理操作
  typename ThreadblockSwizzle, // 线程块调度策略
  int Stages                  // 流水线级数
>
struct Gemm;
```

#### 3.2 形状参数配置

**线程块形状 (ThreadblockShape):**
- 控制每个线程块处理的输出矩阵大小
- 典型值：128x128x8, 256x128x8, 128x256x8
- 影响共享内存使用和线程块数量

**Warp 形状 (WarpShape):**
- 控制每个 Warp 处理的子矩阵大小
- 典型值：32x32x8, 64x32x8, 32x64x8
- 必须是线程块形状的整数约数

**指令形状 (InstructionShape):**
- 控制单个指令的计算单元大小
- 典型值：8x8x4, 16x8x8, 8x16x8
- 依赖于具体的 GPU 架构

#### 3.3 内存布局选项

**ColumnMajor (列主序):**
```cpp
// 访问方式：element[row + column * leading_dimension]
struct ColumnMajor {
  template <typename Index>
  CUTLASS_HOST_DEVICE
  static Index operator()(Index row, Index column, Index ldm) {
    return row + column * ldm;
  }
};
```

**RowMajor (行主序):**
```cpp
// 访问方式：element[column + row * leading_dimension]
struct RowMajor {
  template <typename Index>
  CUTLASS_HOST_DEVICE
  static Index operator()(Index row, Index column, Index ldm) {
    return column + row * ldm;
  }
};
```

### 4. 性能调优基础

#### 4.1 选择合适的 Tile 大小

```cpp
// 小矩阵 (M, N, K < 1024)
using SmallTileConfig = cutlass::gemm::GemmShape<64, 64, 16>;

// 中等矩阵 (1024 < M, N, K < 4096)
using MediumTileConfig = cutlass::gemm::GemmShape<128, 128, 32>;

// 大矩阵 (M, N, K > 4096)
using LargeTileConfig = cutlass::gemm::GemmShape<256, 128, 32>;
```

#### 4.2 流水线级数选择

```cpp
// 少量流水线 (节省共享内存)
int Stages = 2;

// 中等流水线 (平衡性能和内存)
int Stages = 4;

// 大量流水线 (最大化性能，需要更多共享内存)
int Stages = 8;
```

#### 4.3 操作符类选择

```cpp
// SIMT 操作 (传统 CUDA 核心)
using SimtOp = cutlass::arch::OpClassSimt;

// Tensor Core 操作 (需要支持的架构)
using TensorOp = cutlass::arch::OpClassTensorOp;

// WMMA 操作 (更高级的 Tensor Core 接口)
using WmmaOp = cutlass::arch::OpClassWmmaTensorOp;
```

### 5. 常见问题与解决方案

#### 5.1 编译错误

**问题：** undefined reference to `cutlass::gemm::device::Gemm<...>`
**解决：** 确保链接了正确的 CUDA 库，并且架构设置正确

**问题：** CUDA architecture not supported
**解决：** 检查 `-DCMAKE_CUDA_ARCHITECTURES` 参数，使用支持的架构代码

#### 5.2 运行时错误

**问题：** cudaErrorInvalidConfiguration
**解决：** 检查 Tile 大小是否超过硬件限制，减少线程块大小

**问题：** out of memory
**解决：** 减小 Tile 大小或流水线级数，释放不需要的内存

#### 5.3 性能问题

**问题：** 性能不如预期
**解决方案：**
1. 调整 Tile 大小配置
2. 增加流水线级数
3. 使用 Tensor Core 操作
4. 优化内存访问模式

### 6. 扩展示例：混合精度 GEMM

```cpp
// FP16 输入，FP32 累积的混合精度 GEMM
using MixedPrecisionGemm = cutlass::gemm::device::Gemm<
    cutlass::half_t,                  // Element A (FP16)
    cutlass::layout::ColumnMajor,     // Layout A
    cutlass::half_t,                  // Element B (FP16)
    cutlass::layout::ColumnMajor,     // Layout B
    float,                            // Element C (FP32)
    cutlass::layout::ColumnMajor,     // Layout C
    float,                            // Accumulator (FP32)
    cutlass::arch::OpClassTensorOp,   // Tensor Core
    cutlass::arch::Sm80,              // Ampere
    cutlass::gemm::GemmShape<128, 128, 32>, // Threadblock
    cutlass::gemm::GemmShape<64, 64, 32>,   // Warp
    cutlass::gemm::GemmShape<16, 8, 8>,      // Instruction
    cutlass::epilogue::thread::LinearCombination<
        float, 1, float, float>,     // Epilogue
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    4                                 // Stages
>;
```

### 7. 性能基准测试

让我们创建一个简单的性能测试框架：

```cpp
#include <chrono>

void benchmark_gemm(int M, int N, int K, int warmup = 5, int iterations = 100) {
    // ... (内存分配和初始化)

    // Warmup runs
    for (int i = 0; i < warmup; ++i) {
        gemm_operator(args);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Timed runs
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        gemm_operator(args);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();

    // Calculate performance
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    double total_ops = 2.0 * M * N * K * iterations;
    double gflops = total_ops / (duration.count() * 1e-3);

    std::cout << "Matrix size: " << M << "x" << N << "x" << K << std::endl;
    std::cout << "Performance: " << gflops << " GFLOPS" << std::endl;
    std::cout << "Average time: " << duration.count() / iterations << " us" << std::endl;
}
```

### 8. 总结

本篇文章介绍了 Cutlass 的基础安装配置和第一个 GEMM 程序的实现。通过这个 "Hello World" 示例，我们学习了：

1. **环境配置：** 如何设置 Cutlass 开发环境
2. **基础语法：** Cutlass GEMM 模板的使用方法
3. **核心概念：** 理解 Tile 形状、内存布局、操作符类别等关键概念
4. **性能优化：** 初步的性能调优策略
5. **扩展能力：** 混合精度计算等高级特性

在下一篇文章中，我们将深入分析 GEMM 的核心算法实现，探讨 Cutlass 如何通过分层式设计实现高性能矩阵乘法。

### 练习

1. 尝试修改 Tile 大小，观察性能变化
2. 实现不同数据类型的 GEMM (FP16, BF16, INT8)
3. 添加性能分析代码，测量不同配置的 GFLOPS
4. 实现批量 GEMM (Batched GEMM) 功能