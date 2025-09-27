# Cutlass 学习项目

> 高性能 GPU 线性代数库深度解析与实战指南

## 项目简介

本项目是 NVIDIA Cutlass 库的深度学习与解析项目，提供从入门到精通的完整技术文档系列。Cutlass 是 NVIDIA 开发的高性能 GPU 线性代数库，专注于矩阵乘法（GEMM）和相关计算，充分利用现代 GPU 的 Tensor Core 等硬件特性。

## 🎯 项目目标

- **深度解析 Cutlass 源码**：从架构设计到实现细节的全面分析
- **硬核技术文档**：提供高质量、深度的技术内容
- **实战导向**：结合理论与实践，提供可落地的优化方案
- **面试准备**：整理大厂相关面试题，助力职业发展

## 📚 技术文档系列

### 基础篇

1. **[01-cutlass-architecture.md](docs/01-cutlass-architecture.md)** - Cutlass 项目架构深度解析
   - 整体架构设计
   - 核心组件分析
   - 技术特色介绍

2. **[02-cutlass-getting-started.md](docs/02-cutlass-getting-started.md)** - Cutlass 入门指南
   - 环境搭建与配置
   - Hello World 实例
   - 基础 API 使用

### 核心算法篇

3. **[03-cutlass-gemm-core-algorithm.md](docs/03-cutlass-gemm-core-algorithm.md)** - GEMM 核心算法实现剖析
   - 分层架构设计
   - 核心数据流分析
   - 算法实现详解

4. **[04-cutlass-tile-optimization.md](docs/04-cutlass-tile-optimization.md)** - Tile 层级优化与内存管理
   - 内存布局优化
   - Tile 迭代器设计
   - 缓存优化策略

### 优化技术篇

5. **[05-cutlass-warp-thread-optimization.md](docs/05-cutlass-warp-thread-optimization.md)** - Warp 和 Thread 层级并行优化
   - Warp 级并行计算
   - Thread 级计算优化
   - 并行调度策略

6. **[06-cutlass-instruction-optimization.md](docs/06-cutlass-instruction-optimization.md)** - 指令级优化与汇编实现
   - PTX 指令封装
   - Tensor Core 指令优化
   - 汇编级优化技术

7. **[07-cutlass-performance-optimization-guide.md](docs/07-cutlass-performance-optimization-guide.md)** - 性能优化实战指南
   - 性能分析框架
   - 内存优化技术
   - 动态调优策略

### 面试准备篇

8. **[08-cutlass-interview-questions.md](docs/08-cutlass-interview-questions.md)** - 大厂 Cutlass 面试题深度解析
   - 基础概念问题
   - 技术实现问题
   - 系统优化问题
   - 答题技巧与策略

## 🚀 快速开始

### 环境要求

- CUDA Toolkit 11.0+
- 支持的 GPU 架构：Turing (TU1xx), Ampere (GA1xx), Ada Lovelace (AD1xx)
- C++17 编译器
- CMake 3.18+

### 克隆项目

```bash
git clone https://github.com/your-username/cutlass-learning.git
cd cutlass-learning
```

### 编译 Cutlass

```bash
# 进入 Cutlass 目录
cd cutlass

# 创建构建目录
mkdir build && cd build

# 配置和构建
cmake .. -DCUTLASS_ENABLE_TESTS=ON
make -j$(nproc)
```

### 运行示例

```bash
# 运行基础 GEMM 示例
./cutlass/examples/00_basic_gemm/basic_gemm

# 运行性能测试
./cutlass/test/gemm/test gemm_profiler
```

## 📁 项目结构

```
cutlass-learning/
├── README.md                    # 项目说明文档
├── docs/                        # 技术文档
│   ├── 01-cutlass-architecture.md
│   ├── 02-cutlass-getting-started.md
│   ├── 03-cutlass-gemm-core-algorithm.md
│   ├── 04-cutlass-tile-optimization.md
│   ├── 05-cutlass-warp-thread-optimization.md
│   ├── 06-cutlass-instruction-optimization.md
│   ├── 07-cutlass-performance-optimization-guide.md
│   └── 08-cutlass-interview-questions.md
├── cutlass/                     # Cutlass 源码
    ├── include/                 # 头文件
    ├── examples/                # 示例代码
    ├── test/                    # 测试代码
    └── tools/                   # 工具代码
    └── others/                  # xxxx
    
```

## 🎯 核心技术亮点

### 1. 分层架构设计

Cutlass 采用六层分层架构，从设备层到指令层，每层都经过精心优化：

```
应用层 (Application Level)
    ↓
设备层 (Device Level) - 完整的 GEMM kernel 封装
    ↓
内核层 (Kernel Level) - 线程块调度和共享内存管理
    ↓
线程块层 (Threadblock Level) - 线程块内计算和内存操作
    ↓
Warp 层 (Warp Level) - Warp 级 Tensor Core/SIMT 操作
    ↓
线程层 (Thread Level) - 单个线程的计算操作
    ↓
指令层 (Instruction Level) - 底层 PTX 指令优化
```

### 2. 内存层次优化

- **Bank Conflict 避免**：通过特殊的内存布局算法
- **双缓冲流水线**：重叠计算和内存传输
- **合并访问优化**：最大化内存带宽利用率
- **数据局部性优化**：提高缓存命中率

### 3. Tensor Core 集成

充分利用现代 GPU 的 Tensor Core 硬件：

- 支持 FP16、BF16、TF32、INT8 等多种精度
- 直接使用 PTX 指令调用 Tensor Core
- 性能提升可达传统 CUDA 核心的 8-16 倍

### 4. 模板元编程

使用 C++ 模板元编程实现：

- 编译时优化和类型安全
- 零运行时开销的抽象
- 灵活的算法组合

## 📊 性能特性

### 计算性能

- **FP16 性能**：可达 312 TFLOPS (A100 GPU)
- **BF16 性能**：可达 312 TFLOPS (A100 GPU)
- **TF32 性能**：可达 156 TFLOPS (A100 GPU)
- **INT8 性能**：可达 624 TOPS (A100 GPU)

### 内存性能

- **内存带宽**：可达 1.5 TB/s (A100 GPU)
- **共享内存**：每个 SM 最多 128 KB
- **L2 缓存**：最多 40 MB

### 架构支持

- **Turing (TU1xx)**：基础 Tensor Core 支持
- **Ampere (GA1xx)**：高级 Tensor Core 特性
- **Ada Lovelace (AD1xx)**：最新优化特性

## 🔧 开发指南

### 添加新的 GEMM 内核

```cpp
// 定义自定义 GEMM 配置
using MyGemm = cutlass::gemm::device::Gemm<
    float,                           // Element A
    cutlass::layout::ColumnMajor,     // Layout A
    float,                           // Element B
    cutlass::layout::RowMajor,       // Layout B
    float,                           // Element C
    cutlass::layout::ColumnMajor,    // Layout C
    float,                           // Element Accumulator
    cutlass::arch::OpClassSimt,      // Operation class
    cutlass::arch::Sm80,             // GPU architecture
    cutlass::gemm::GemmShape<128, 128, 32>,  // Threadblock shape
    cutlass::gemm::GemmShape<64, 64, 32>,    // Warp shape
    cutlass::gemm::GemmShape<32, 8, 8>,      // Instruction shape
    cutlass::epilogue::thread::LinearCombination<
        float,                        // Element output
        float,                        // Element accumulator
        float,                        // Element compute
        cutlass::epilogue::thread::ScaleType::NoBetaScaling
    >,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,  // Swizzling
    2                                // Stages
>;
```

### 性能优化建议

1. **选择合适的 Tile 大小**
   - 小问题：64×64×32
   - 中等问题：128×128×16
   - 大问题：256×128×16

2. **优化内存访问模式**
   - 使用合并访问
   - 避免 Bank Conflict
   - 合理使用共享内存

3. **利用硬件特性**
   - 启用 Tensor Core（如果支持）
   - 使用混合精度计算
   - 优化寄存器使用

## 📈 学习路径

### 初学者（1-2周）

1. 阅读 [入门指南](docs/02-cutlass-getting-started.md)
2. 运行基础示例代码
3. 理解基本 GEMM 概念

### 中级开发者（2-4周）

1. 深入学习 [GEMM 核心算法](docs/03-cutlass-gemm-core-algorithm.md)
2. 掌握 [Tile 优化技术](docs/04-cutlass-tile-optimization.md)
3. 实践自定义 GEMM 内核

### 高级开发者（1-2个月）

1. 学习 [指令级优化](docs/06-cutlass-instruction-optimization.md)
2. 掌握 [性能优化策略](docs/07-cutlass-performance-optimization-guide.md)
3. 实现大规模性能优化

### 面试准备（1周）

1. 系统学习 [面试题解析](docs/08-cutlass-interview-questions.md)
2. 练习代码实现
3. 准备项目经验分享

## 🤝 贡献指南

我们欢迎各种形式的贡献：

### 报告问题

如果您发现文档错误或有改进建议，请创建 Issue。

### 提交改进

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

### 文档贡献

- 修正错别字和语法错误
- 补充示例代码
- 添加新的技术文章
- 翻译文档到其他语言

## 📄 许可证

本项目基于 MIT 许可证开源。详情请参阅 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [NVIDIA Cutlass 团队](https://github.com/NVIDIA/cutlass) - 提供了优秀的高性能线性代数库
- [CUDA 开发社区](https://developer.nvidia.com/cuda-zone) - 提供了丰富的开发资源
- 所有为本项目贡献代码和文档的开发者

## 🌟 Star History

如果这个项目对您有帮助，请考虑给个 ⭐️ Star！

---

**⚡ 让我们一起探索 GPU 高性能计算的奥秘！**