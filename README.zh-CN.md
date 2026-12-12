# tLLM

[![CI](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml/badge.svg)](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[English](README.md)

**tLLM** 是我从零手写的独立 C++20/CUDA 大模型推理引擎与纯 Rust 伴生网关，目标是把消费级硬件上的 LLM / MoE 推理性能压到实测物理上限附近，并把踩过的硬件坑、精度规律和实验数据完整留档。

整个推理与服务链路上没有 `llama.cpp`、`ggml`、`cudart`、`cuBLAS`、Python，也没有任何第三方 Rust crate。引擎编出来是单个 `9.6 MB` 二进制（运行时只动态加载 `nvcuda.dll`）；前面配的纯 Rust 网关编出来只有 `603 KB`（常驻 `4.9 MB` 内存），原生支持 OpenAI Chat、OpenAI Responses 和 Anthropic Messages，配置文件改完 1 秒内热生效。

在单张 **RTX 4060 8 GB** 桌面机（`i5-14600KF`、`32 GB` DDR5、PCIe 4.0 NVMe、Windows 11 WDDM）上跑 **`Qwen4-35B-A3B`**（`IQ3_XXS` `15.5 GB` + `40.96 GB` 外置 BF16 N-gram 表 + MTP 草稿头）：

- **解码 73.0 tok/s**（端到端 `66.4 tok/s`）—— 同分母下比 `llama.cpp b13171` 快 **1.73× / 1.77×**，数学题快 **2.04× / 2.06×**。
- **8 GB 显存跑通 1M 上下文（`1,047,451` tokens）**：精确 FP16 KV 下 5 根高熵针 **5/5 全中**（`llama.cpp` 过 64K 即 OOM），WDDM 共享显存零溢出，峰值内存 `12.6 GB`。
- **不掉精度**：相对精确 FP32 基准 `KL = 6.24e-10`，英文文本困惑度比 `llama.cpp`（`Q8_1` 激活）低 `23.7%`，贪心 MTP 逐字 `100%` 一致。
- **日常多轮 Agent 实测**：`18.4K` 上下文对话经纯 Rust 网关，前缀缓存命中 `99.9%`，热首字 **475 ms**，随机采样解码 `53.5 tok/s`。

---

## 实测对比（RTX 4060 8 GB WDDM vs `llama.cpp b13171`）

同权重、同五领域测试集、同分母口径（`Pred Core` 对齐 `llama.cpp` 的 `predicted_per_second`，包含草稿/验证/IO 等待；`E2E` 为端到端总墙钟）、默认零先验（`--expert-prior none`）、默认 `fp32` 预填、同温区（`|ΔT| <= 1.6 °C`）。

| 场景（未另注均为 `5800 MB` 显存上限） | tLLM (`qwen4-native`) | `llama.cpp b13171` | 加速比 | 备注 |
|---|---:|---:|---:|---|
| 5 领域解码，MTP 关 | `51.40 / 47.93` tok/s | `31.62 / 28.86` tok/s | **1.63× / 1.66×** | 零溢出，WDDM 共享增量 `0 MB` |
| 5 领域解码，MTP 开（`d=3, K=32K`） | **73.04 / 66.39** tok/s | `42.23 / 37.51` tok/s | **1.73× / 1.77×** | 数学：`86.34 / 77.36`（**2.04× / 2.06×**） |
| 低显存档（`4500 MB`，MTP 开） | `62.44 / 57.30` tok/s | `42.23 / 37.51` tok/s | **1.48× / 1.53×** | 给桌面/游戏留出 `2.3 GB` 空闲显存 |
| 2 路并发聚合（E2E） | `57.55` (关) · `59.99` (开) · `62.74` (fast) | `33.78` tok/s | **1.70×–1.86×** | 墙钟闭合误差 `<= 0.011%` |
| 32K 冷预填（`fp32` / `split_bf16` / `selective_bf16`） | `483.8` / `687.4` / `873.5` tok/s | `395.9` tok/s | **1.22× / 1.74× / 2.21×** | 默认 `fp32`；`selective_bf16` 仅限 `<= 512K` |
| **1M 精确 FP16 5 针大海捞针** | **5/5 (100%)** | > 64K OOM | **16× 上下文** | `12.61 GB` 内存，实读 `4.70 GB` N-gram |
| 多轮 Agent（`18.4K` 上下文，经 Rust 网关） | `727` 冷填 → **475 ms** 热首字 | — | **99.9% 命中** | `53.5 tok/s`（`T > 0`），MTP 接受率 `80%` |

完整报告与校验记录：[Study 01 技术报告](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) · [独立复核报告](studies/2026-12_ada-sm89-8gb-qwen4-35b/WAVE6_REDTEAM_AUDIT.md) · [结构化数据 JSON](studies/2026-12_ada-sm89-8gb-qwen4-35b/data/certified_benchmarks.json)。

---

## 核心设计

```mermaid
flowchart LR
    C["OpenAI Chat / Responses<br/>Anthropic Messages"] --> GW["纯 Rust 网关<br/>603 KB, 0 crate, 4.9 MB 内存<br/>TOML 热重载"]
    GW --> ENG["C++20 / CUDA 引擎<br/>9.6 MB, 仅动态加载 nvcuda.dll<br/>前缀缓存 + 无偏随机 MTP"]
    ENG --> VRAM["显存 8 GB (255 GB/s)<br/>.q4pack v2 SoA 热专家<br/>0 溢出 sm_89 核 + CUDA Graph"]
    ENG --> RAM["内存 32 GB (实测 67 GB/s)<br/>NCL-4 线性冷专家<br/>14T (6P+8E 2.2:1) + Tier-2 KV"]
    ENG --> NVME["NVMe Direct-IO (7.0 GB/s)<br/>40.96 GB BF16 N-gram 表<br/>8 KB 双扇区 Tier-3 FP16 KV"]
```

实际把性能拉出来的几处关键改动：

- **显存和内存用两套权重格式（[q4pack.cpp](engines/qwen4-sm89/src/q4pack.cpp)、[ops_cpu_avx2.cpp](engines/qwen4-sm89/src/ops_cpu_avx2.cpp)）**：8 GB 显存寸土寸金，热专家用零膨胀的 `128 B` SoA 格式（`.q4pack v2`）多塞权重；内存侧则利用 `IQ3_S` 码本刚好满足精确线性关系 `2n - 15`（0 ULP），把冷专家预展开为 4-bit 线性格式 `NCL-4`，彻底绕开 AVX2 `vgather` 查表瓶颈，把 DDR5 实测带宽从 **25 GB/s 拉到了 67 GB/s**。
- **干掉 Ada 常量缓存串行化（[qwen4_sm89_soa.cu](engines/qwen4-sm89/kernels/qwen4_sm89_soa.cu)、[qwen4_sm89_fused.cu](engines/qwen4-sm89/kernels/qwen4_sm89_fused.cu)）**：反汇编 `cuobjdump` 时发现，反量化查表放 `__constant__` 会生成 `LDC c[0x3]`，在 `sm_89` 上把 warp 打成 32 路串行。改放 `__device__` 并用 `LDG.E.128 → STS.128` 协同搬进 shared memory 后，清零全部 `c[0x3]`，同时保持 `0 B` 栈帧和 `0` 寄存器溢出。Top-512 块稀疏注意力上，`2Q×8H` 刚好卡在 `4Q` 栈溢出和 `8Q` 并集膨胀之间。
- **冷专家何时留 CPU、何时过总线（[prefill_sched.cpp](engines/qwen4-sm89/src/prefill_sched.cpp)、[het_pool.cpp](engines/qwen4-sm89/src/het_pool.cpp)）**：`480` token 以下（解码和小增量），走 `12.6 GB/s` PCIe 搬权重血亏，直接留 DDR5 里用 CPU 原地算（每层只跨 PCIe 传 `12 KB` 激活）；大块冷预填（`>= 2048` token）每个专家能复用 64–128 个 token，双缓冲流式搬去 GPU 跑 `BF16-TC` 反而比 CPU 快近 4 倍。显存与内存严格无重复分区（`VRAM_HOT ⊔ RAM_COLD`），按固定周期动态晋升热专家，域外速度提了 `24.2%` 且贪心 MTP 依然逐位一致。
- **在 32 GB 内存里稳跑 40.96 GB N-gram 表和 1M FP16 KV（[kv_cache_tiered.cpp](engines/qwen4-sm89/src/kv_cache_tiered.cpp)、[ple_ngram_iocp.cpp](engines/qwen4-sm89/src/ple_ngram_iocp.cpp)）**：对超过物理内存的大表用 `mmap` 会把 Windows Standby 缓存挤爆（`112 µs` 缺页）。N-gram 表和 Tier-3 KV 全部走 Win32 `FILE_FLAG_NO_BUFFERING|OVERLAPPED` 异步 Direct-IO（`8 KB` 双扇区），配 `640 MB` 无损 8× 池化索引器和 CPU/GPU 统一 `double fmod` IMRoPE（1M 位置相位误差 `0.000013°`）。
- **补齐日常 Agent 链路（[model.cpp](engines/qwen4-sm89/src/model.cpp)、[mtp_shortlist.cpp](engines/qwen4-sm89/src/mtp_shortlist.cpp)、[gateway/tri-protocol-rs/](gateway/tri-protocol-rs/)）**：真实多轮对话里查出一个 `5.4 s` 首字回退——原本每 `64` token 存一次解码快照把 `prefill_end` 挤出了环形槽。改为固定系统锚点 + 保护最近一轮 `prefill_end` + 6 槽 `512` 步长后，热首字降回 `475 ms`。采样侧补了零分配批量 Leviathan 拒绝采样，开 `temperature > 0` 也能跑出贪心 `94.3%` 的速度。纯 Rust 网关把默认输出放宽到 `16,384`、支持断连和 `stop` 秒停上游，并带语法校验失败自动回滚的 TOML 热重载。

---

## 踩过的坑（实测不成立的方案）

下面这些点子纸面上看着很合理，实际写完在卡上测下来都翻车了，直接记在这里防重复踩坑（详见 [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md)）：

- **CPU 侧用 `VNNI` / `INT16` 低精度算冷专家**：MoE 激活离群点高达 `±120,000`，叠加 `256 选 8` 离散路由，一降激活精度 `KL` 直接炸到 `1.59e-2`，而且反而慢了 `8.8%`。老实守住“低比特权重 × FP32 激活”又快又准。
- **把 6P+8E 的 20 个逻辑核全绑满自旋**：把 Windows 调度器和 CUDA 提交线程饿死了，吞吐暴跌 `10×`。改用 `14` 个物理核按 `2.2:1` 分块后恢复满血。
- **`__constant__` 放查表 & 硬上 `smem[2]` 双缓冲**：`__constant__` 触发 `LDC c[0x3]` 32 路串行；`smem[2]` 寄存器溢出反慢 `+8 s`；`4Q` 稀疏核栈溢出 `272 B`，`8Q` 并集膨胀到 ~`1,500` 块。
- **`selective_bf16` 拉到 1M 上下文**：`512K` 下 NIAH 稳过 `5/5` 且预填快一倍，但到 `1M` 时 7-bit 尾数在 30 层非重置 GDN 里跨 256 块累积漂移，直接崩成 `0/5`；切回 `fp32` 立刻变回 `5/5`。
- **拿测试集统计静态专家先验（`q4ep`）**：一换域外问题就露馅，已删掉默认加载，改成零先验在线动态晋升。
- **用 `mmap` 挂 40.96 GB 表 & 用内部 `Pure Core` 算加速比**：`mmap` 拖垮桌面内存；把扣掉草稿/回滚/IO 等待的内部 `83.27` 去除以 `llama.cpp` 的全口径 `42.23` 会吹出 `1.97×`，实际同分母是 `1.73× / 1.77×`。

---

## 仓库结构

代码按源码层积木化复用、编译期按目标裁剪成独立瘦运行时的思路来管，硬件实测规律单独沉淀在 `knowledge/`，方便后续持续加新卡和新实验：

- [engines/qwen4-sm89/](engines/qwen4-sm89/) — C++20/CUDA 引擎源码、单元测试与 Windows 构建脚本
- [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) — 模型无关纯 Rust 网关（0 外部 crate，OpenAI Chat/Responses + Anthropic Messages）
- [harness/](harness/) — 基准测试、双锚点精度核验、NVML 温控采集与离线单测
- [studies/2026-12_ada-sm89-8gb-qwen4-35b/](studies/2026-12_ada-sm89-8gb-qwen4-35b/) — Study 01 技术报告、独立复核记录与结构化 JSON 数据
- [knowledge/](knowledge/) — [硬件物理与配置联动总账](knowledge/HARDWARE_PHYSICS_LEDGER.md) · [已证否方案记录](knowledge/FALSIFIED_IDEAS.md)
- [docs/](docs/) — [架构说明](docs/ARCHITECTURE.md) · [测量与精度方法](docs/METHODOLOGY.md)
- [STATUS.md](STATUS.md) · [ROADMAP.md](ROADMAP.md) · [AGENTS.md](AGENTS.md) · [tools/validate_repo.py](tools/validate_repo.py)

---

## 本地构建与测试

无需 GPU，在 macOS / Linux / Windows 上都能直接跑完仓库校验、Rust 网关编测和 Python 测试框架单测：

```bash
python3 tools/validate_repo.py
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
cargo build --release --manifest-path gateway/tri-protocol-rs/Cargo.toml
python3 -m unittest discover -s harness -v
```

Windows + CUDA（`sm_89`）引擎编译与 50 项 C++20 单测见 [engines/qwen4-sm89/README.md](engines/qwen4-sm89/README.md)。

---

## 边界与后续计划

当前版本只面向单卡消费级主机（1–2 路本地并发），不涉及多卡集群并行（TP/EP/RDMA）或百路高并发调度；定位偏向底层工程与实验复现仓，而不是给普通用户开箱即用的客户端。

下一步（见 [ROADMAP.md](ROADMAP.md)）：把核心模块迁到 **RTX 5060 Ti 16 GB（Blackwell `sm_120`）**，实测 GDDR7、原生 FP8/NVFP4 和跨代扩展表现，之后再从轻量微调（比如重训 0.4B MTP 草稿头）切入。

本仓采用 [Apache-2.0](LICENSE) 协议。
