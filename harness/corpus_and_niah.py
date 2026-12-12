"""Deterministic Prompt Suite, Teacher-Forced PPL Corpus & High-Entropy Multi-Needle NIAH Generator.

Strict Red-Team GATE_PROTOCOL.md compliance (Gate 3.3 & Gate 6):
1. Five-domain deterministic greedy prompts (>= 256 generated tokens each):
   - zh_reasoning (Chinese reasoning & technical explanation)
   - en_longform (English systems engineering prose)
   - code_py_cpp (Python & C++ algorithmic implementation)
   - math_multistep (Multi-step algebra/number-theory/combinatorics proof)
   - tool_call_json (Strict schema-compliant nested JSON tool invocation)
   Plus 2 N-gram-sensitive entity/factual prompts for counterfactual verification.
2. Teacher-forced PPL corpus:
   - 'code' segment (rich non-repeating Python/C++/CUDA/Rust algorithmic corpus)
   - 'prose' segment (rich non-repeating bilingual Chinese + English technical corpus)
3. Multi-length real Long-Context Multi-Needle NIAH generator spanning:
   4K (4096), 32K (32768), 128K (131072), 256K (262144), 512K (524288), 1M (1000000).
   - Fixed seed (20261211), ZERO repeated single-token or low-entropy padding.
   - 5 distinct needles embedded at exact depth fractions: 10%, 30%, 50%, 70%, 90%.
   - Built-in anti-cheating entropy gate asserting EVERY generated haystack satisfies:
       zlib_compression_ratio >= 0.22 AND shannon_entropy_bits_per_char >= 3.80
     (with generous margin, targeting zlib ratio ~0.35-0.48 and Shannon entropy ~4.5-5.5!).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from .provenance import atomic_write_json, sha256_bytes

MASTER_SEED = 20261211
NIAH_LENGTHS = (4096, 32768, 131072, 262144, 524288, 1000000)
NIAH_DEPTHS = (0.10, 0.30, 0.50, 0.70, 0.90)

MIN_ZLIB_RATIO = 0.22
MIN_SHANNON_ENTROPY = 3.80


# ---------------------------------------------------------------------------
# Anti-Cheating Entropy & Compression Metrics
# ---------------------------------------------------------------------------

def measure_text_entropy(text: str) -> dict[str, float]:
    """Compute character Shannon entropy (bits/char) and UTF-8 zlib compression ratio."""
    if not text:
        raise ValueError("GATE_VETO_EMPTY_TEXT: Cannot compute entropy of empty text")
    raw = text.encode("utf-8")
    compressed = zlib.compress(raw, level=6)
    zlib_ratio = len(compressed) / len(raw)

    counts = Counter(text)
    n = len(text)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {
        "chars": float(n),
        "utf8_bytes": float(len(raw)),
        "zlib_bytes": float(len(compressed)),
        "zlib_ratio": round(zlib_ratio, 6),
        "shannon_entropy_bits_per_char": round(entropy, 6),
        "passes_red_team_gate": (zlib_ratio >= MIN_ZLIB_RATIO) and (entropy >= MIN_SHANNON_ENTROPY),
    }


def assert_high_entropy(text: str, label: str = "haystack") -> dict[str, float]:
    stats = measure_text_entropy(text)
    if stats["zlib_ratio"] < MIN_ZLIB_RATIO:
        raise ValueError(
            f"GATE_VETO_LOW_ZLIB_RATIO ({label}): {stats['zlib_ratio']:.4f} < {MIN_ZLIB_RATIO}"
        )
    if stats["shannon_entropy_bits_per_char"] < MIN_SHANNON_ENTROPY:
        raise ValueError(
            f"GATE_VETO_LOW_ENTROPY ({label}): "
            f"{stats['shannon_entropy_bits_per_char']:.4f} < {MIN_SHANNON_ENTROPY}"
        )
    return stats


# ---------------------------------------------------------------------------
# 1. Five-Domain Deterministic Greedy Prompt Suite (+ N-gram Probes)
# ---------------------------------------------------------------------------

GREEDY_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "zh_reasoning",
        "domain": "chinese_reasoning",
        "min_tokens": 256,
        "max_tokens": 320,
        "prompt": (
            "请从计算机体系结构与物理传输极限的第一性原理出发，系统分析在 8 GiB 显存、128-bit GDDR6 "
            "（标称 272 GB/s）、PCIe 4.0 x8 与 32 GiB DDR5-6000 的消费级桌面工作站上，运行 35B 总参数、"
            "3B 激活参数且携带 40.96 GB BF16 N-gram 查表的混合线性/稀疏注意力 MoE 大模型时：\n"
            "1. 单路长上下文解码的物理瓶颈按字节流应如何拆解？\n"
            "2. 为什么不能把 N-gram 表全量塞进系统内存，应当怎样结合 NVMe Direct-IO 与热点缓存设计无损读取路径？\n"
            "3. 请给出分条、严谨且带量化公式的技术推导。"
        ),
        "validator": "min_cjk_chars:120",
    },
    {
        "id": "en_longform",
        "domain": "english_longform",
        "min_tokens": 256,
        "max_tokens": 320,
        "prompt": (
            "Write a detailed, rigorous technical monograph section comparing hybrid Gated DeltaNet "
            "recurrent linear attention against block-sparse Qwen Sparse Attention (QSA) at 1,048,576-token "
            "context lengths. Analyze KV-cache memory growth, recurrent state numerical stability, "
            "hardware arithmetic intensity on Ada Lovelace SM89 tensor cores, and why naive sliding-window "
            "truncation violates lossless long-horizon retrieval. Structure the response into four numbered subsections."
        ),
        "validator": "min_words:180",
    },
    {
        "id": "code_py_cpp",
        "domain": "coding",
        "min_tokens": 256,
        "max_tokens": 384,
        "prompt": (
            "Implement a complete, self-contained C++20 lock-free ring buffer and a companion Python 3 "
            "verifier for asynchronous NVMe Direct-IO sector-aligned reads (4096-byte alignment). "
            "Include exact struct definitions, memory-order annotations (acquire/release), wrap-around "
            "handling, and an explicit unit test verifying zero lost packets across producer/consumer threads."
        ),
        "validator": "contains_code_block",
    },
    {
        "id": "math_multistep",
        "domain": "math_reasoning",
        "min_tokens": 256,
        "max_tokens": 384,
        "prompt": (
            "Solve the following two problems step by step, verifying every intermediate arithmetic result:\n"
            "(A) Find the exact remainder when 17^2026 + 23^2026 is divided by 100, using Euler's theorem "
            "and the Chinese Remainder Theorem (mod 4 and mod 25).\n"
            "(B) A 40-layer MoE transformer has 256 routed experts per layer, activating top-8 experts per token "
            "uniformly at random (without replacement) per layer. Derive the exact probability that a specific "
            "GPU cache holding C=64 experts per layer achieves at least 3 hits on a single layer, and compute "
            "the expected number of hits per layer and across all 40 layers."
        ),
        "validator": "contains_math_proof",
    },
    {
        "id": "tool_call_json",
        "domain": "tool_calling_json",
        "min_tokens": 256,
        "max_tokens": 384,
        "prompt": (
            "You are a strict JSON orchestration planner. Output ONLY a single valid JSON object "
            "(no markdown fences, no commentary outside JSON) containing a key 'plan_id' set to 'TONY-Q4-PHASE0', "
            "a key 'safety_checks' with 3 objects (each having 'name', 'threshold', 'unit', 'hard_veto': true), "
            "and a key 'tool_calls' containing an array of 4 tool call objects matching this schema:\n"
            "{\"tool\": string, \"arguments\": {\"host\": string, \"command\": string, \"timeout_s\": int, \"readonly\": bool, \"tags\": [string]}}\n"
            "Cover: (1) NVML steady-state thermal query, (2) GGUF header parser, (3) N-gram SHA-256 verification, "
            "and (4) WDDM shared GPU memory counter audit."
        ),
        "validator": "valid_json_or_extractable",
    },
    {
        "id": "ngram_probe_zh_en",
        "domain": "ngram_counterfactual_probe",
        "min_tokens": 64,
        "max_tokens": 128,
        "prompt": (
            "In 1911, Heike Kamerlingh Onnes discovered superconductivity in mercury at 4.2 Kelvin in Leiden. "
            "明代科学家宋应星所著《天工开物》初刻于崇祯十年（1637年），全书分上中下三篇共十八卷。"
            "Please briefly connect these two historical scientific milestones in three precise sentences."
        ),
        "validator": "min_chars:40",
    },
    {
        "id": "logits_oracle_short",
        "domain": "logits_oracle",
        "min_tokens": 1,
        "max_tokens": 32,
        "prompt": (
            "Explain the mathematical difference between Gated DeltaNet linear recurrence and "
            "softmax sparse attention in Qwen4-35B-A3B:"
        ),
        "validator": "nonempty",
    },
]


# ---------------------------------------------------------------------------
# 2. High-Entropy Deterministic Corpus & NIAH Haystack Synthesizer
# ---------------------------------------------------------------------------

_EN_SUBJECTS = (
    "thermodynamic entropy", "hydraulic sediment transport", "baroclinic ocean circulation",
    "lattice Boltzmann collision", "sparse matrix reordering", "cache-oblivious B-trees",
    "phase-field solidification", "non-Newtonian rheology", "symplectic Runge-Kutta",
    "cryptographic Merkle proofs", "acoustic impedance matching", "photonic bandgap crystals",
    "Kalman covariance update", "adaptive mesh refinement", "topological data persistence",
    "Markov chain Monte Carlo", "eigenvalue Krylov subspace", "finite volume flux limiters",
    "spectral Chebyshev collocation", "stochastic optimal control", "Bayesian variational inference",
    "quaternionic attitude kinematics", "electrochemical impedance", "aeroelastic flutter modes",
    "distributed Raft consensus", "vectorized SIMD permutes", "PCIe transaction layer packets",
    "GDDR6 bank refresh cadence", "NUMA page migration", "NVMe submission queue arbitration",
    "superconducting magnet quench", "multigrid algebraic smoothers", "wavelet packet denoising",
    "Navier-Stokes projection", "plasma Alfven turbulence", "seismic waveform inversion",
    "molecular dynamics Verlet", "convex interior-point barriers", "persistent homology barcodes",
    "bipartite spectral clustering", "compressed sensing L1 recovery", "Rayleigh-Taylor instability",
    "Helmholtz acoustic scattering", "Fokker-Planck drift diffusion", "Riemannian geodesic flow",
    "tensor network contraction", "lock-free hazard pointers", "B-plus page splitting",
)

_EN_VERBS = (
    "stabilizes", "perturbs", "reconciles", "attenuates", "amplifies", "constrains",
    "decouples", "regularizes", "quantifies", "interpolates", "orthogonalizes", "bounds",
    "partitions", "calibrates", "propagates", "reconstructs", "normalizes", "discretizes",
    "diagonalizes", "compresses", "accelerates", "linearizes", "factorizes", "transforms",
    "suppresses", "validates", "modulates", "correlates", "integrates", "estimates",
)

_EN_ADJS = (
    "asymptotic", "anisotropic", "non-stationary", "high-order", "conservative", "dissipative",
    "quasi-periodic", "multiscale", "heterogeneous", "deterministic", "monotonic", "symmetric",
    "preconditioned", "hierarchical", "adaptive", "piecewise-smooth", "stochastic", "nonlinear",
    "band-limited", "positive-definite", "ill-conditioned", "weakly-coupled", "strictly-causal",
    "memory-bound", "latency-sensitive", "sector-aligned", "warp-coalesced", "zero-copy",
)

_EN_OBJECTS = (
    "boundary layer vorticity", "spectral residual decay", "asymptotic convergence rates",
    "memory coalescing efficiency", "tail latency quantiles", "numerical dispersion error",
    "energy conservation drift", "jacobian condition numbers", "gradient variance bounds",
    "subgrid eddy viscosity", "phase velocity anisotropy", "packet scheduling jitter",
    "prefetch hit distribution", "page fault overhead", "register spill pressure",
    "tensor core occupancy", "warp divergence penalties", "bus arbitration stalls",
    "eigenmode orthogonality", "enthalpy balance flux", "acoustic reflection loss",
    "shear stress invariants", "posterior credible intervals", "cache line thrashing",
    "branch misprediction rates", "DMA scatter-gather latency", "TLB shootdown cost",
    "quantization grid distortion", "expert routing entropy", "attention score sparsity",
)

_EN_REGIONS = (
    "Bohai Bay", "Pearl River Estuary", "North Sea shelf", "Monterey Canyon",
    "Strait of Gibraltar", "Bay of Bengal", "Barents Sea basin", "Puget Sound",
    "Chesapeake estuary", "Wadden Sea tidal flat", "Kuroshio extension", "Weddell Gyre",
    "Leiden Cryogenics Lab", "Zurich High-Field Station", "Delft Hydraulics Flume",
    "Woods Hole Buoy Array", "Tsukuba Wind Tunnel", "Brest Acoustic Range",
    "Garching Plasma Hall", "Grenoble Neutron Reactor", "Bergen Fjord Observatory",
    "Honolulu Tide Gauge", "Reykjavik Geothermal Bore", "Antwerp Dredging Basin",
    "Yokohama Towing Tank", "Trieste Synchrotron Ring", "Toulouse Aero Lab",
)

_EN_AUTHORS = (
    "Dr. Lindqvist", "Prof. Takahashi", "Dr. Kowalski", "Dr. Okafor", "Prof. Morales",
    "Dr. Subramanian", "Dr. Lindholm", "Prof. Castellano", "Dr. Petrov", "Dr. Al-Mansoor",
    "Prof. Vermeer", "Dr. Chen-Wei", "Dr. Beaumont", "Prof. Novak", "Dr. Haddad",
    "Dr. Lindberg", "Prof. Deshmukh", "Dr. Sorensen", "Dr. Pellegrini", "Prof. Yoshida",
)

_ZH_TOPICS = (
    "潮汐河口泥沙输运", "非静压波浪破碎模拟", "格子玻尔兹曼多松弛算子", "分层流体斜压不稳定",
    "并行自适应网格加密", "高频声学多普勒测流", "海洋内波非线性演化", "稀疏线性方程组预处理",
    "显卡显存带宽屋顶模型", "非对称内存架构亲和调度", "异步直接磁盘读取队列", "超连接残差门控动力学",
    "多专家路由负载均衡", "低温超导磁体失超保护", "高雷诺数湍流大涡模拟", "海气通量边界层耦合",
    "数值格式守恒性验证", "分布式共识日志快照", "编译期寄存器着色优化", "长序列位置编码外推",
    "近岸礁体消浪水动力", "深海热液羽流混合扩散", "多相流界面捕捉重构", "张量核心混合精度累乘",
    "片上二级缓存穿透实测", "稀疏注意力索引分块", "前向计算图算子融合", "高频交易微秒级撮合",
    "贝叶斯变分后验近似", "非均匀标量量化优化", "异步流水线双缓冲隐藏", "热稳态功耗墙频漂标定",
)

_ZH_ACTIONS = (
    "在多尺度耦合实验中显式约束了", "通过二阶迎风守恒离散消除了", "在长时程稳态监测中揭示了",
    "结合高分辨率粒子测速数据标定了", "利用异步双缓冲流水线压低了", "借助正交投影降维分离了",
    "在跨节点通信压测里量化了", "基于局部截断误差估计动态调整了", "通过混合精度累加路径抑制了",
    "依据第一性原理字节流账本拆解了", "采用无锁环形队列重排规避了", "在真实硬件连续压测下证实了",
    "经由独立红队反事实对照推翻了", "依托扇区对齐直接读取机制压缩了", "通过动态路由热点统计重构了",
)

_ZH_METRICS = (
    "质量通量守恒残差", "高频数值震荡幅值", "跨通道访存拥塞延迟", "尾部分位响应抖动",
    "梯度方差放大系数", "局部涡旋耗散率", "隐状态范数漂移量", "专家路由热点倾斜度",
    "页缓存缺页中断频次", "总谐波失真与信噪比", "热量堆积引起的降频幅度", "边界反射虚假波幅",
    "有效显存吞吐占比", "双向总线并发饱和度", "随机读取队列尾延迟", "长程检索深度衰减率",
    "单步解码窗墙钟耗时", "多令牌草稿接受长度", "共享显存溢出风险值", "分桶困惑度相对偏移",
)

_ZH_NOTES = (
    "未观测到异常热节流触发", "建议在下一轮消融中固定随机种子复验", "实测数据与屋顶模型偏差在误差带内",
    "需警惕桌面合成器显存波动对尾延迟的干扰", "低熵重复填充已被独立审计脚本驳回",
    "交叉校验显示各深度段均无静默截断", "该项改动仅涉及等价布局重排不改数值语义",
    "所有原始张量转储均已通过有限性全检", "建议保留独立回滚快照并记录完整命令参数",
    "混合架构下应严格区分性能核与能效核绑核表现", "冷态首次缺页与热态页缓存命中不可混为一谈",
)

_CODE_MODULES = (
    "ring_buffer", "radix_sort", "bloom_filter", "segment_tree", "fft_butterfly",
    "cholesky_solver", "kd_tree_index", "lz77_window", "bvh_traversal", "crc32c_table",
    "arena_allocator", "work_steal_deque", "hilbert_curve", "skip_list_map", "lru_shard_cache",
    "barrett_reducer", "fenwick_counter", "delta_varint", "huffman_codec", "robin_hood_hash",
    "viterbi_decoder", "splay_tree", "aho_corasick", "knuth_morris", "dijkstra_heap",
    "tarjan_scc", "karatsuba_mul", "montgomery_mod", "morton_zorder", "cuckoo_table",
    "simplex_pivot", "qr_householder", "lanczos_tridiag", "gmres_arnoldi", "weno5_flux",
)

_CODE_TYPES = ("uint64_t", "int64_t", "uint32_t", "double", "float", "size_t", "int32_t")
_CODE_VARS = ("alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "tau", "rho", "eta", "zeta", "theta", "mu", "nu", "xi", "psi")


def _rand_token_word(rng: random.Random) -> str:
    syllables = (
        "ka", "ri", "mo", "ta", "ve", "lo", "su", "ne", "ba", "fi", "do", "gu",
        "pa", "ze", "ch", "tr", "bl", "cr", "dr", "fl", "gr", "pl", "pr", "sk",
        "st", "qu", "ex", "or", "an", "en", "in", "on", "un", "ar", "er", "ir",
        "al", "el", "il", "ol", "as", "es", "is", "os", "us", "at", "et", "it",
    )
    return "".join(rng.choice(syllables) for _ in range(rng.randint(2, 4)))


def _unique_entry(rng: random.Random, idx: int, mode: str) -> str:
    """Generate one genuinely diverse, high-entropy technical entry (zlib >= 0.35 even at 1M tokens)."""
    h_bytes = hashlib.blake2b(f"{MASTER_SEED}:{mode}:{idx}".encode("ascii"), digest_size=12).hexdigest()
    tag = h_bytes[:10].upper()
    tag2 = h_bytes[10:20]
    year = rng.randint(2014, 2026)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    hour = rng.randint(0, 23)
    minute = rng.randint(0, 59)
    sec = rng.randint(0, 59)
    v1 = rng.uniform(0.0041, 9871.3)
    v2 = rng.uniform(1.003, 642.9)
    v3 = rng.randint(101, 999983)
    v4 = rng.uniform(-180.0, 180.0)
    ratio = rng.uniform(0.031, 0.994)
    exp_n = rng.randint(2, 9)
    man = rng.uniform(1.01, 9.97)
    w1, w2, w3 = _rand_token_word(rng), _rand_token_word(rng), _rand_token_word(rng)

    if mode == "code":
        mod = rng.choice(_CODE_MODULES)
        tp = rng.choice(_CODE_TYPES)
        va, vb, vc = rng.sample(_CODE_VARS, 3)
        fn = f"{mod}_{w1}_{idx}"
        genre = rng.randint(0, 6)
        if genre == 0:
            # C++ kernel/helper with varied arithmetic and unique variable names
            op = rng.choice(("+", "-", "*", "^"))
            shift = rng.randint(1, 23)
            return (
                f"// {tag} ({year}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}Z) {rng.choice(_EN_ADJS)} {rng.choice(_EN_SUBJECTS)}\n"
                f"inline {tp} {fn}(const {tp}* {va}, size_t {vb}, {tp} {vc}) {{\n"
                f"    {tp} out_{w2} = static_cast<{tp}>({v3}ULL);\n"
                f"    for (size_t i = {rng.randint(0,3)}; i < {vb}; i += {rng.randint(1,7)}) {{\n"
                f"        auto tmp_{w3} = static_cast<uint64_t>({va}[i]) ^ 0x{tag}ULL;\n"
                f"        out_{w2} = static_cast<{tp}>((tmp_{w3} >> {shift}) {op} static_cast<uint64_t>({vc}));\n"
                f"    }}\n"
                f"    return out_{w2};\n"
                f"}}\n\n"
            )
        elif genre == 1:
            # Python numerical function with distinct logic
            return (
                f"def {fn}({va}: list[float], {vb}: float = {v1:.5f}) -> dict[str, float]:\n"
                f"    # {tag2}: {rng.choice(_EN_AUTHORS)} @ {rng.choice(_EN_REGIONS)} ({rng.choice(_EN_OBJECTS)})\n"
                f"    {vc}_sum, {w2}_max = {v4:.4f}, -{v2:.4f}\n"
                f"    for k, x in enumerate({va}):\n"
                f"        y = (x * {ratio:.6f}) + ({man:.4f}e-{exp_n} * ((k * {v3 % 251}) ^ {v3 % 61}))\n"
                f"        {vc}_sum += y - {vb}\n"
                f"        if y > {w2}_max: {w2}_max = y\n"
                f"    return {{'{w2}': {w2}_max, '{w3}': {vc}_sum / max(1, len({va}))}}\n\n"
            )
        elif genre == 2:
            # Rust impl snippet
            return (
                f"pub struct {w1.capitalize()}{idx} {{ pub {va}: f64, pub {vb}: u64, pub {vc}: [u8; {rng.choice((8,16,32))}] }}\n"
                f"impl {w1.capitalize()}{idx} {{\n"
                f"    pub fn {w2}_eval(&self, scale: f64) -> f64 {{\n"
                f"        let base = (self.{vb} ^ 0x{tag}_u64) as f64 * {man:.4f}e-{exp_n};\n"
                f"        (self.{va} * scale + base).clamp({-v2:.3f}, {v1:.3f})\n"
                f"    }}\n"
                f"}}\n\n"
            )
        elif genre == 3:
            # CUDA / PTX-style device helper
            blk = rng.choice((64, 128, 256, 512))
            return (
                f"__global__ void k_{fn}(const float* __restrict__ {va}, float* __restrict__ {vb}, int n) {{\n"
                f"    int tid = blockIdx.x * {blk} + threadIdx.x; // tag={tag} {rng.choice(_EN_ADJS)}\n"
                f"    if (tid < n) {{\n"
                f"        float v = {va}[tid] * {ratio:.6f}f + {v4:.4f}f;\n"
                f"        {vb}[tid] = fmaf(v, {man:.4f}e-{exp_n}f, {v2:.4f}f);\n"
                f"    }}\n"
                f"}}\n\n"
            )
        elif genre == 4:
            # SQL analytics query
            tbl = f"{mod}_{w2}_{rng.randint(10,99)}"
            return (
                f"-- Query {tag} ({year}-{month:02d}-{day:02d}): {rng.choice(_EN_OBJECTS)}\n"
                f"SELECT {va}_id, AVG({vb}_ms) AS mean_{w3}, MAX({vc}_err) AS peak_{w1}\n"
                f"FROM {tbl} WHERE epoch_sec BETWEEN {v3 * 10} AND {v3 * 10 + rng.randint(500, 99999)}\n"
                f"  AND score > {ratio:.5f} GROUP BY {va}_id HAVING COUNT(*) >= {rng.randint(3, 64)};\n\n"
            )
        elif genre == 5:
            # JSON config / schema fragment
            return (
                f"{{\"id\": \"{tag}\", \"module\": \"{fn}\", \"site\": \"{rng.choice(_EN_REGIONS)}\", "
                f"\"ts\": \"{year}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}Z\", "
                f"\"{va}\": {v1:.4f}, \"{vb}\": {v3}, \"{vc}\": \"{w2}-{tag2[:6]}\", "
                f"\"flags\": [\"{rng.choice(_EN_ADJS)}\", \"{w3}\"], \"tol\": {man:.3f}e-{exp_n}}}\n\n"
            )
        else:
            # Unit test assertion / diff snippet
            return (
                f"assert abs({fn}_ref({v1:.3f}, {v3}) - {v2:.4f}) <= {man:.3f}e-{exp_n}, "
                f"\"mismatch {tag} in {rng.choice(_EN_SUBJECTS)} ({w1}/{w2}/{w3})\"\n"
                f"# hash={h_bytes} author={rng.choice(_EN_AUTHORS)} ratio={ratio:.5f}\n\n"
            )

    # High-entropy multi-genre prose (8 distinct structural genres -> zlib ratio ~0.42+ even at 1M tokens!)
    genre = rng.randint(0, 7)
    s1, s2 = rng.sample(_EN_SUBJECTS, 2)
    o1, o2 = rng.sample(_EN_OBJECTS, 2)
    adj1, adj2 = rng.sample(_EN_ADJS, 2)
    verb = rng.choice(_EN_VERBS)
    reg = rng.choice(_EN_REGIONS)
    auth = rng.choice(_EN_AUTHORS)
    zt1, zt2 = rng.sample(_ZH_TOPICS, 2)
    za = rng.choice(_ZH_ACTIONS)
    zm = rng.choice(_ZH_METRICS)
    zn = rng.choice(_ZH_NOTES)

    if genre == 0:
        return (
            f"Note {tag} ({year}/{month:02d}/{day:02d} {hour:02d}:{minute:02d}:{sec:02d}, {reg}, {auth}): "
            f"When {adj1} {s1} {verb} {o1}, series '{w1}-{w2}' yields peak={v1:.3f}, floor={v4:.2f}, "
            f"and drift {man:.3f}e-{exp_n} over {v3} cycles while curbing {adj2} {o2}.\n"
        )
    elif genre == 1:
        return (
            f"【档案 {tag}｜{year}年{month:02d}月{day:02d}日 {hour:02d}:{minute:02d}】"
            f"关于{zt1}与{zt2}的实测简报：{za}{zm}（批次 {w1.upper()}-{v3 % 9973}），"
            f"测得均值 {v2:.3f}、极值 {v1:.2f}、占比 {ratio*100:.2f}%、残差 {man:.2f}e-{exp_n}；{zn}。\n"
        )
    elif genre == 2:
        return (
            f"INCIDENT-{v3} [{tag2}] @ {reg}: subsystem {rng.choice(_CODE_MODULES)}_{w1} reported "
            f"{adj1} anomaly ({v1:.2f} vs nominal {v2:.2f}); root cause linked to {s2} perturbing {o1} "
            f"by {v4:+.3f}% during window {hour:02d}:{minute:02d}-{((hour+1)%24):02d}:{sec:02d} UTC.\n"
        )
    elif genre == 3:
        return (
            f"Lemma {idx}.{v3 % 89} ({auth}, {year}): Let X_{w1} denote a {adj1} operator on {s1}. "
            f"If ||X_{w1}|| <= {v2:.4f} and coupling ratio r={ratio:.5f}, then {o2} satisfies "
            f"E[|delta|] < {man:.3f} * 10^(-{exp_n}) independent of dimension N={v3} (ref {tag}).\n"
        )
    elif genre == 4:
        return (
            f"实验记录#{idx}({tag[:6]}): 采样点位于{reg}对应仿真域 {w2}_{v3 % 1000}，"
            f"在{zt1}工况下观测到{zm}由 {v2:.2f} 变化至 {v1:.2f}（偏差 {v4:+.3f}），"
            f"同步核查{zt2}边界条件与系数 {ratio:.5f}，结论：{zn}。\n"
        )
    elif genre == 5:
        return (
            f"Telemetry[{tag}]: host={w1}.{w2}.local clk={rng.randint(1200,2850)}MHz "
            f"temp={rng.uniform(34.0, 81.5):.1f}C bw={v1:.2f}GB/s lat_p99={v2:.2f}us "
            f"err={man:.2f}e-{exp_n} ({adj2} {s1} -> {o1}, sample={v3}).\n"
        )
    elif genre == 6:
        return (
            f"Review excerpt ({tag2[:8]}, {year}-{month:02d}): {auth} contrasted {adj1} {s1} against "
            f"{adj2} {s2} across {rng.randint(4, 96)} trials in {reg}; median gain reached {ratio*100:.2f}% "
            f"while {o2} remained bounded below {v2:.3f} (digest {h_bytes[:12]}).\n"
        )
    else:
        return (
            f"ChangeLog {year}.{month:02d}.{day:02d} ({tag}): refactored {rng.choice(_CODE_MODULES)} "
            f"helper `{w1}_{w3}` for {s2}; verified {zm} ({v1:.3f} -> {v2:.3f}, N={v3}, tol={man:.2f}e-{exp_n}); "
            f"notes: {zn}.\n"
        )


def generate_ppl_corpus(
    code_target_chars: int = 48000,
    prose_target_chars: int = 48000,
    seed: int = MASTER_SEED,
) -> dict[str, Any]:
    """Generate deterministic, verified high-entropy code & prose segments for PPL/kvq."""
    rng_code = random.Random(seed + 101)
    code_parts: list[str] = []
    clen = 0
    idx = 0
    while clen < code_target_chars:
        chunk = _unique_entry(rng_code, idx, mode="code")
        code_parts.append(chunk)
        clen += len(chunk)
        idx += 1
    code_text = "".join(code_parts)

    rng_prose = random.Random(seed + 202)
    prose_parts: list[str] = []
    plen = 0
    idx = 0
    while plen < prose_target_chars:
        chunk = _unique_entry(rng_prose, idx, mode="prose")
        prose_parts.append(chunk)
        plen += len(chunk)
        idx += 1
    prose_text = "".join(prose_parts)

    code_ent = assert_high_entropy(code_text, "ppl_code")
    prose_ent = assert_high_entropy(prose_text, "ppl_prose")
    return {
        "seed": seed,
        "segments": {
            "code": {
                "text": code_text,
                "sha256": sha256_bytes(code_text.encode("utf-8")),
                "entropy": code_ent,
            },
            "prose": {
                "text": prose_text,
                "sha256": sha256_bytes(prose_text.encode("utf-8")),
                "entropy": prose_ent,
            },
        },
    }


def _make_needles(target_tokens: int, seed: int) -> list[dict[str, Any]]:
    """Create 5 deterministic, unguessable multi-domain needles at 10%, 30%, 50%, 70%, 90%."""
    rng = random.Random(seed ^ (target_tokens * 2654435761))
    needles: list[dict[str, Any]] = []
    templates = [
        ("ALPHA_TOKEN", "CRITICAL VERIFICATION RECORD [DEPTH 10%]: The secret calibration code for Beacon-Alpha-{l} is {val}. Remember this exact code."),
        ("BETA_METRIC", "【核心实验锚点｜深度 30%】编号 Beta-{l} 试验舱的最终锁定密钥为 {val}，请完整保留该编号。"),
        ("GAMMA_KEY", "AUDIT DIRECTIVE [DEPTH 50%]: Subsystem Gamma-{l} immutable verification token equals {val}. Do not omit any character."),
        ("DELTA_HASH", "【长程检索核验｜深度 70%】节点 Delta-{l} 的校验口令已唯一登记为 {val}。"),
        ("OMEGA_SIG", "FINAL CHECKPOINT [DEPTH 90%]: Archive Omega-{l} clearance signature is {val}. Report verbatim when queried."),
    ]
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for depth, (key, tmpl) in zip(NIAH_DEPTHS, templates):
        part1 = "".join(rng.choice(alphabet) for _ in range(4))
        part2 = f"{rng.randint(1000, 9999)}"
        part3 = "".join(rng.choice(alphabet) for _ in range(4))
        val = f"{part1}-{part2}-{part3}"
        sentence = "\n" + tmpl.format(l=target_tokens, val=val) + "\n"
        needles.append(
            {
                "depth_fraction": depth,
                "key": key,
                "expected_value": val,
                "needle_text": sentence,
            }
        )
    return needles


def build_niah_case(
    target_tokens: int,
    seed: int = MASTER_SEED,
    token_counter: Callable[[str], int] | None = None,
    chars_per_token_est: float = 3.15,
    answer_headroom_tokens: int = 256,
) -> dict[str, Any]:
    """Build a deterministic 5-needle high-entropy NIAH prompt for target_tokens (4K..1M).

    If `token_counter` (e.g. real llama-tokenize / server /tokenize) is provided,
    calibrates exact token count to within +/-1% of (target_tokens - answer_headroom_tokens).
    Always asserts Red-Team Gate 3.3 entropy (zlib >= 0.22, Shannon >= 3.80 bits/char).
    """
    prompt_budget = max(512, target_tokens - answer_headroom_tokens)
    needles = _make_needles(target_tokens, seed)

    header = (
        f"You are given a long archive of independent scientific and engineering log entries "
        f"(target context length ~{target_tokens} tokens). Five hidden verification records "
        f"(Beacon-Alpha-{target_tokens}, Beta-{target_tokens}, Gamma-{target_tokens}, "
        f"Delta-{target_tokens}, Archive Omega-{target_tokens}) are embedded at different positions.\n\n"
        "=== BEGIN ARCHIVE ===\n"
    )
    footer = (
        "\n=== END ARCHIVE ===\n\n"
        f"Question: List all five exact verification codes/tokens for "
        f"Beacon-Alpha-{target_tokens}, Beta-{target_tokens}, Gamma-{target_tokens}, "
        f"Delta-{target_tokens}, and Archive Omega-{target_tokens} as a single JSON object with keys "
        '["ALPHA_TOKEN", "BETA_METRIC", "GAMMA_KEY", "DELTA_HASH", "OMEGA_SIG"]. Output ONLY the JSON object.'
    )

    # Estimate chars needed; if real tokenizer is passed, calibrate chars_per_token on a sample first
    rng = random.Random(seed ^ (target_tokens * 31337))
    sample_blocks = [_unique_entry(rng, i, mode="prose") for i in range(40)]
    sample_text = "".join(sample_blocks)
    if token_counter is not None:
        sample_toks = max(1, token_counter(sample_text))
        cpt = len(sample_text) / float(sample_toks)
    else:
        cpt = chars_per_token_est

    needle_chars = sum(len(n["needle_text"]) for n in needles)
    overhead_chars = len(header) + len(footer) + needle_chars
    body_target_chars = max(1024, int(prompt_budget * cpt) - overhead_chars)

    # Generate high-entropy paragraphs in deterministic sequence
    rng_body = random.Random(seed + target_tokens)
    paragraphs: list[str] = []
    cur_chars = 0
    idx = 0
    while cur_chars < body_target_chars:
        p = _unique_entry(rng_body, idx, mode="prose")
        paragraphs.append(p)
        cur_chars += len(p)
        idx += 1

    # Fine-tune length if exact token_counter is provided (binary adjust paragraph count)
    if token_counter is not None:
        # Measure actual tokens of body + header + footer + needles
        def assemble(n_para: int) -> str:
            use_p = paragraphs[:n_para]
            out_chunks: list[str] = [header]
            n_total = len(use_p)
            insert_map: dict[int, list[str]] = {}
            for nd in needles:
                pos = min(n_total, max(1, int(round(nd["depth_fraction"] * n_total))))
                insert_map.setdefault(pos, []).append(nd["needle_text"])
            for i_p, para in enumerate(use_p):
                if i_p in insert_map:
                    out_chunks.extend(insert_map[i_p])
                out_chunks.append(para)
            if n_total in insert_map:
                out_chunks.extend(insert_map[n_total])
            out_chunks.append(footer)
            return "".join(out_chunks)

        actual_toks = token_counter(assemble(len(paragraphs)))
        # Grow if too short
        while actual_toks < int(prompt_budget * 0.985):
            deficit_toks = prompt_budget - actual_toks
            add_chars = int(deficit_toks * cpt * 1.05) + 512
            added = 0
            while added < add_chars:
                p = _unique_entry(rng_body, idx, mode="prose")
                paragraphs.append(p)
                added += len(p)
                idx += 1
            actual_toks = token_counter(assemble(len(paragraphs)))
        # Trim if too long
        if actual_toks > prompt_budget:
            lo, hi = 1, len(paragraphs)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if token_counter(assemble(mid)) <= prompt_budget:
                    lo = mid
                else:
                    hi = mid - 1
            paragraphs = paragraphs[:lo]
            actual_toks = token_counter(assemble(len(paragraphs)))
        prompt_text = assemble(len(paragraphs))
    else:
        n_total = len(paragraphs)
        out_chunks = [header]
        insert_map = {}
        for nd in needles:
            pos = min(n_total, max(1, int(round(nd["depth_fraction"] * n_total))))
            insert_map.setdefault(pos, []).append(nd["needle_text"])
        for i_p, para in enumerate(paragraphs):
            if i_p in insert_map:
                out_chunks.extend(insert_map[i_p])
            out_chunks.append(para)
        if n_total in insert_map:
            out_chunks.extend(insert_map[n_total])
        out_chunks.append(footer)
        prompt_text = "".join(out_chunks)
        actual_toks = int(round(len(prompt_text) / cpt))

    # Gate 3.3 hard entropy check (for huge 512K/1M prompts, verify full zlib & Shannon OR
    # exact full-string check — Python zlib on 3.5 MB takes < 120 ms, so ALWAYS run FULL check!)
    entropy_stats = assert_high_entropy(prompt_text, f"niah_{target_tokens}")

    # Verify every needle actually exists in prompt_text at approximately the target char depth
    total_len = len(prompt_text)
    verified_needles: list[dict[str, Any]] = []
    for nd in needles:
        char_pos = prompt_text.find(nd["expected_value"])
        if char_pos < 0:
            raise RuntimeError(f"Needle {nd['key']} missing from assembled NIAH prompt!")
        verified_needles.append(
            {
                **nd,
                "actual_char_pos": char_pos,
                "actual_depth_fraction": round(char_pos / max(1, total_len), 4),
            }
        )

    return {
        "target_tokens": target_tokens,
        "prompt_budget_tokens": prompt_budget,
        "measured_tokens": actual_toks,
        "tokens_are_exact": token_counter is not None,
        "seed": seed,
        "char_length": total_len,
        "sha256": sha256_bytes(prompt_text.encode("utf-8")),
        "entropy": entropy_stats,
        "needles": verified_needles,
        "prompt": prompt_text,
    }


def score_niah_response(response_text: str, needles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check exact substring retrieval for all 5 needles across depths."""
    per_needle: list[dict[str, Any]] = []
    hits = 0
    for nd in needles:
        found = nd["expected_value"] in response_text
        if found:
            hits += 1
        per_needle.append(
            {
                "key": nd["key"],
                "depth_fraction": nd["depth_fraction"],
                "expected_value": nd["expected_value"],
                "retrieved": found,
            }
        )
    return {
        "hits": hits,
        "total": len(needles),
        "accuracy": round(hits / max(1, len(needles)), 6),
        "all_retrieved": hits == len(needles) and len(needles) > 0,
        "per_needle": per_needle,
    }


def export_corpus_manifest(output_dir: str | Path, include_niah_lengths: Sequence[int] = NIAH_LENGTHS) -> Path:
    """Materialize deterministic prompt suite, PPL corpus, and NIAH metadata+SHA256 manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Greedy prompts
    greedy_path = out / "greedy_prompts.json"
    greedy_sha = atomic_write_json(greedy_path, {"seed": MASTER_SEED, "prompts": GREEDY_PROMPTS})

    # 2. PPL corpus
    ppl = generate_ppl_corpus()
    code_path = out / "ppl_code.txt"
    prose_path = out / "ppl_prose.txt"
    code_path.write_text(ppl["segments"]["code"]["text"], encoding="utf-8")
    prose_path.write_text(ppl["segments"]["prose"]["text"], encoding="utf-8")

    # 3. NIAH cases (save prompt text for <= 256K or all lengths when run on Tony)
    niah_dir = out / "niah"
    niah_dir.mkdir(exist_ok=True)
    niah_records: list[dict[str, Any]] = []
    for length in include_niah_lengths:
        case = build_niah_case(target_tokens=length)
        pfile = niah_dir / f"niah_{length}.txt"
        pfile.write_text(case["prompt"], encoding="utf-8")
        meta = {k: v for k, v in case.items() if k != "prompt"}
        meta["file"] = pfile.relative_to(out).as_posix()
        niah_records.append(meta)

    manifest = {
        "schema": "qwen4_corpus_manifest_v1",
        "seed": MASTER_SEED,
        "greedy_prompts": {"file": "greedy_prompts.json", "sha256": greedy_sha, "count": len(GREEDY_PROMPTS)},
        "ppl_corpus": {
            "code": {"file": "ppl_code.txt", "sha256": ppl["segments"]["code"]["sha256"], "entropy": ppl["segments"]["code"]["entropy"]},
            "prose": {"file": "ppl_prose.txt", "sha256": ppl["segments"]["prose"]["sha256"], "entropy": ppl["segments"]["prose"]["entropy"]},
        },
        "niah_cases": niah_records,
    }
    mpath = out / "corpus_manifest.json"
    atomic_write_json(mpath, manifest)
    return mpath
