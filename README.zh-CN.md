# tLLM（裸金属大模型推理引擎与硬件物理实验室）

[![CI](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml/badge.svg)](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%20(零框架依赖)-76B900.svg)](#架构总览)
[![Gateway](https://img.shields.io/badge/Gateway-纯%20Rust%20(0%20外部%20Crate%20%7C%20603%20KiB)-DEA584.svg)](gateway/tri-protocol-rs/)
[![1M Context](https://img.shields.io/badge/1M%20FP16%20NIAH-5%2F5%20on%208%20GiB%20VRAM-brightgreen.svg)](#核心实测成绩study-01rtx-4060-8-gib-wddm)
[![English](https://img.shields.io/badge/Docs-English-blue.svg)](README.md)

**第一性原理零依赖 C++20/CUDA LLM & MoE 推理引擎、603 KiB 纯 Rust 三协议热配置网关、跨硬件物理认知总账与零退化对抗红队实证仓。**

我从零构建了 **`tLLM`**（*Tony's Targeted LLM Inference Lab*）——全栈**零 `llama.cpp`、`ggml`、`cudart`、`cuBLAS`、Python 与第三方 Rust crate 依赖**，在消费级异构硬件上不靠牺牲任何精度，从硬件物理账出发逼近真实硅片上限。

在单张 **RTX 4060 8 GiB（Windows 11 WDDM）+ 32 GiB DDR5** 桌面主机上运行 **`Qwen4-35B-A3B`（`IQ3_XXS` + `40.96 GB` 外置 BF16 N-gram 大表 + MTP 投机解码）**：

- **同分母同温区硬超 `llama.cpp b13171`**：5 领域单路解码达 **`1.73× Core / 1.77× E2E`**（`73.04 / 66.39 tok/s`，数学域 **`2.04× / 2.06×`**，`|ΔT| = 0.07 °C`）；2 路并发 **`1.86×`**（`62.74 E2E tok/s`）；显式 opt-in 32K 预填 **`2.21×`**（`873.5 tok/s`）；
- **`8 GiB` 显存打穿 `1M (1,047,451 tok)` 精确 FP16 5 针 NIAH = `5/5 (100.00%)`**：相对 `llama.cpp 64K` 触墙上限提升 **`16×`**，全程 `96,259` 行 PDH 采样 **`wddmDelta = 0.0 MiB`**、`RSS = 12.606 GiB`、实测 Win32 Direct-IO 读取 **`4.697 GB`** N-gram 字节；
- **零精度退化铁证**：相对精确 FP32 主锚达 **`KL = 6.242e-10`**，`prose` 困惑度反超 `llama.cpp Q8_1` **`-23.73%`**，贪心 MTP **`100.00% BIT-EXACT`**（`27/27 + 2/2` 跨 16 轮动态晋升周期），4/4 N-gram 反绕过金丝雀投毒验真，全核 SASS `0 B` 栈帧、`0` 寄存器溢出；
- **真实日常多轮 Agent 闭环**：在 `18.4K` 上下文原生 Agent 会话中，经自研 **`603.5 KiB` 零 crate 纯 Rust 网关**（常驻仅 `4.86 MiB` RSS，原生支持 **OpenAI Chat / OpenAI Responses / Anthropic Messages** 与真实分词 `/count_tokens`）实现 **`99.9%` 前缀缓存命中、`475 ms` 首字延迟、`53.5 tok/s` 解码（`mtp 80%`）**。

> [!NOTE]
> **学术级研究与工程实证仓（Research Artifact），而非小白一键启动器。**
> 我将 `tLLM` 定位为一座**持续演进的裸金属推理实验室**——沉淀可复用源码积木、按模型裁剪拼装的极瘦专用运行时、跨代硬件物理账本、可复现红队门禁以及**坦荡公开的已证否死路清单**；它不追求取代 `llama.cpp` 或 `Ollama` 成为全能消费级安装包。架构哲学与贡献边界见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 核心实测成绩（Study 01：RTX 4060 8 GiB WDDM）

**硬件**：RTX 4060 8 GiB Ada（`sm_89`，穿透 L2 实测带宽 `255.1 GB/s`，WDDM `572.16`）· Intel i5-14600KF（`6P+8E`，DDR5-6000 `74–79 GB/s`）· 32 GiB RAM（硬红线 `<= 13.50 GiB` RSS）· PCIe 4.0×8（单 DMA `12.60 GB/s`）· PCIe 4.0 NVMe（Direct-IO 顺序 `7.04 GB/s`）。  
**测量护栏**：严守完全同分母（`Pred Core` 对 `llama.cpp predicted_per_second`，`E2E` 对完整端到端墙钟，严禁拿剥离草稿/回滚/IO 等待的内部 `Pure Core` 除参考全口径）、默认 `--expert-prior none`（零测试集过拟合）、默认 `--prefill-tc fp32`、同温区 `|ΔT| <= 5.0 °C`。

| 实测场景（`RTX 4060 8 GiB WDDM`，`5800M` 除非另注） | `tLLM` (`qwen4-native`) | `llama.cpp b13171` | 同分母加速比 | 核验门禁与温区证据 |
|---|---:|---:|---:|---|
| 5 领域单路解码 MTP-OFF（零先验） | `51.40 / 47.93` tok/s | `31.62 / 28.86` tok/s | **`1.63× / 1.66×`** | 0 溢出，`wddmDelta = 0.0 MiB` |
| 5 领域单路解码 MTP-ON（`d3 K=32K` 零先验） | **`73.04 / 66.39`** tok/s | `42.23 / 37.51` tok/s | **`1.73× / 1.77×`** | `math 86.34 / 77.36`（**`2.04× / 2.06×`**），`ΔT = 0.07 °C` |
| 游戏共存档（`4500M` 限额，MTP-ON） | `62.44 / 57.30` tok/s | `42.23 / 37.51` tok/s | **`1.48× / 1.53×`** | `vFree = 2,312 MiB`，`ΔT = 0.02 °C` |
| 2 路并发聚合吞吐（`OFF / ON / fast`） | `57.55 / 59.99 / 62.74` E2E | `33.78` E2E | **`1.70×–1.86×`** | 墙钟闭合误差 `<= 0.011%` |
| Cold-32K 冷预填（默认 `fp32` / opt-in `split_bf16` / `selective_bf16 <=512K`） | `483.8 / 687.4 / 873.5` | `395.9` tok/s | **`1.22× / 1.74× / 2.21×`** | 默认严锁精确 `fp32`；`selective_bf16` 严格限定 `<=512K` |
| **`1M (1,047,451 tok)` 精确 FP16 5 针 NIAH** | **`5/5 (100.00%)`** | `64K` 触墙 OOM | **`16×` 上下文上限** | `RSS 12.606 GiB`，`vFree 1,187 MiB`，`wddmDelta 0.0 MiB` |
| 真实多轮 Agent（`18.4K` 经纯 Rust 网关） | `727` 冷填 → **`475 ms` 首字** | — | **`99.9%` 前缀命中** | `dec 53.5 tok/s`，`mtp 80%`，网关常驻仅 `4.86 MiB` |

完整研究报告与独立红队终审见：[STUDY_REPORT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) · [WAVE6_REDTEAM_AUDIT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/WAVE6_REDTEAM_AUDIT.md) · [certified_benchmarks.json](studies/2026-12_ada-sm89-8gb-qwen4-35b/data/certified_benchmarks.json)。

---

## 架构总览

`tLLM` 坚持**“源码层积木化复用 × 编译期按模型裁剪拼装极瘦专用运行时 × 全栈配置热切换”**哲学（详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：

```mermaid
flowchart LR
    C["客户端<br/>OpenAI Chat / Responses / Anthropic"] --> GW["纯 Rust 三协议网关<br/>603.5 KiB | 0 外部 Crate | 4.86 MiB RSS<br/>TOML 无停机热加载与语法错回退"]
    GW --> ENG["零依赖 C++20/CUDA 引擎<br/>9.59 MiB | 仅动态加载 nvcuda.dll<br/>三层防挤出前缀缓存 + 无偏随机 MTP"]
    ENG --> VRAM["Tier 1: 显存 8 GiB (255 GB/s)<br/>.q4pack v2 128B SoA 热专家<br/>0 溢出 sm_89 核 + 静态 CUDA Graph"]
    ENG --> RAM["Tier 2: DDR5 32 GiB (67 GB/s 实测)<br/>NCL-4 0-ULP 无查表冷专家<br/>6P+8E 非对称 14T (2.2:1) + Tier-2 KV"]
    ENG --> NVME["Tier 3: NVMe Direct-IO (7.0 GB/s)<br/>40.96 GB BF16 N-gram 大表 (IOCP)<br/>8 KiB 双扇区 Tier-3 FP16 KV (1M)"]
```

---

## 八项实测验证的底层突破与七条已证否死路

### 八项有效突破
1. **硅片匹配 0-ULP 双表示（`.q4pack v2` ⊔ `NCL-4`）**：显存用 128 B SoA 零膨胀多塞热专家，内存把 `IQ3_S`（`2n-15`）无损预展开为 4-bit 线性 nibble 彻底干掉 AVX2 `vgather`，实测 DDR5 有效吞吐从 **`25.1` 拉至 `67 GB/s`**（[q4pack.cpp](engines/qwen4-sm89/src/q4pack.cpp)、[ops_cpu_avx2.cpp](engines/qwen4-sm89/src/ops_cpu_avx2.cpp)）。
2. **无重复分区（`VRAM_HOT ⊔ RAM_COLD`）+ 确定性周期动态晋升**：消除双份权重拷贝，零域外先验下域外提速 **`+24.2%` E2E** 同时严守 16 周期 **`100.00%` BIT-EXACT** MTP（[het_pool.cpp](engines/qwen4-sm89/src/het_pool.cpp)）。
3. **Ada `sm_89` 零常量缓存序列化与 0 溢出高占用单缓冲核**：将反量化查找表迁出 `__constant__`（消除 `LDC c[0x3]` 32-way 串行化），改用 `__device__` + 协同 `LDG.E.128 → STS.128` 进 SMEM，全核 `0 B` 栈帧、`0` spill（[qwen4_sm89_soa.cu](engines/qwen4-sm89/kernels/qwen4_sm89_soa.cu)）。
4. **块稀疏多查询并集膨胀律（`2Q×8H` 最优）**：避开 `8Q` 并集暴涨至 ~1,500 块与 `4Q` `272 B` 栈溢出（[qwen4_sm89_fused.cu](engines/qwen4-sm89/kernels/qwen4_sm89_fused.cu)）。
5. **异构 MoE 物理翻转调度（`B_cross ≈ 480 tok`）+ 混合 `6P+8E` `14T` 非对称加权**：小批原地 CPU 算（仅跨 PCIe 传 `12 KiB/层` 激活），大块预填走双缓冲流式送 GPU `BF16-TC`（[prefill_sched.cpp](engines/qwen4-sm89/src/prefill_sched.cpp)）。
6. **WDDM 200 Hz `<= 1.0 ms` 分片 + CUDA Graph 寄存器回放**：绕开桌面 `>= 2.0 ms` 抢占悬崖并将发射开销从 `7.12 µs` 压至 `0.638 µs`（[cuda_graph.cpp](engines/qwen4-sm89/src/cuda_graph.cpp)）。
7. **8 GiB 原生 `1M` 精确 FP16 三级 NVMe KV + 统一 `double fmod` IMRoPE**：`8.0×` 无损池化索引器（`1M` 仅 `640 MiB`）+ `8 KiB` 双扇区 Direct-IO + 百万位置相位误差仅 `0.000013°`（[kv_cache_tiered.cpp](engines/qwen4-sm89/src/kv_cache_tiered.cpp)）。
8. **三层防挤出前缀缓存 + 无偏随机 MTP + 纯 Rust 三协议热配置网关**：固定锚点 + `is_turn_start` 保护 `prefill_end`（步长 `512`、6 槽）+ 批量 Leviathan 无偏采样（`T>0` 达贪心 `94.3%`）+ `603.5 KiB` 零 crate 网关（[gateway/tri-protocol-rs/](gateway/tri-protocol-rs/)）。

### 七条坦荡公开的已证否死路（详见 [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md)）
1. **CPU 低比特激活近似（`--cpu-vnni` / `INT16`）**：离散 MoE 路由遇极端离群点（`±120,000`）触发临界翻转（`KL = 1.59e-2`）且反慢 `-8.8%` → 确立 **`W_low × A_high`** 铁律；
2. **`20/20` 全逻辑线程自旋**：饿死 OS/WDDM 提交线程引发 **`10×` 崩塌** → 改为 `14T` 物理核 `2.2:1` 权重；
3. **`__constant__` 存放逐 lane 查表**：Ada `sm_89` 编译为 `LDC c[0x3]` 32-way 串行化；
4. **高寄存器压强硬上 `smem[2]` 双缓冲与 `4Q`/`8Q` 稀疏核**：触发寄存器溢出（`+8 s` 倒退）或并集膨胀；
5. **`selective_bf16`（7-bit 尾数）用于 `1M` 长程递推**：30 层非重置 GDN 跨 256 块舍入累积致 `1M` NIAH **`0/5` 崩溃**，切回默认 `fp32` 立刻反转为 **`5/5 (100.00%)`**；
6. **静态测试域专家先验 `q4ep`**：导致域外过拟合，永久移除默认加载；
7. **大表走 OS `mmap` 与跨引擎不等分母比速**：`mmap` 挤爆 32 GiB Windows 页缓存，内部 `Pure Core` 除参考全口径属口径通胀，永久封杀。

---

## 活体仓库导航与离线复核

`tLLM` 按 [AGENTS.md](AGENTS.md) 活体维护规范组织，后续 `v0.2`（Blackwell `sm_120` 16 GiB 跨代迁移）与轻量微调研究可直接按模块化目录自然生长：

- 治理与路线：[AGENTS.md](AGENTS.md) · [STATUS.md](STATUS.md) · [ROADMAP.md](ROADMAP.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- 活体认知总账：[knowledge/HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md) · [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md)
- 方法与架构：[docs/METHODOLOGY.md](docs/METHODOLOGY.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 源码与实证：[engines/qwen4-sm89/](engines/qwen4-sm89/) · [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) · [harness/](harness/) · [studies/2026-12_ada-sm89-8gb-qwen4-35b/](studies/2026-12_ada-sm89-8gb-qwen4-35b/)

无 GPU 环境下即可在 macOS / Linux / Windows 本地跑通全部离线校验、零泄漏取证、纯 Rust 网关编测与红队框架单测：

```bash
python3 tools/validate_repo.py
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
python3 -m unittest discover -s harness -v
```

---

## 诚实边界与协议

- **适用范围**：Study 01 聚焦单机单卡消费级异构系统（`8 GiB` VRAM + `32 GiB` DDR5 + NVMe，1–2 路并发），不宣称覆盖多卡/多机数据中心并行（TP/EP/PD 分离、NVLink/RDMA）或百路高并发调度；跨代迁移（RTX 5060 Ti 16 GiB Blackwell `sm_120`）规划为下一阶段 **Study 02 (`v0.2`)**。
- **许可协议**：本仓代码与研究文档采用 [Apache-2.0](LICENSE) 许可；模型权重与外部基线工具归各自上游版权所有。
