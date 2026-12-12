#pragma once
// Phase 2 WP-A: 0-ULP Offline/In-Memory .q4pack v2 Repacker ("Q4RP", magic 0x51345250).
// Implements unified TILE_R=32 128B-aligned SoA layout + separate d_plane[nb][32] across
// ALL 11 quantized GGML formats in Qwen4-35B-A3B SC117:
//   IQ3_S, IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_M, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0
// plus zero-bloat TILE_R=4 tail strips for the 82 N=260 hc_*_down_inject tensors,
// output.weight static frequency-permutation metadata + 2/4-slice WDDM anti-preemption ranges,
// and FIPS 180-4 SHA-256 header/TOC/payload tamper rejection.
//
// Zero external dependencies (pure C++20 + OS file I/O).

#include "quant.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

static constexpr uint32_t Q4PACK_MAGIC       = 0x51345250u; // "Q4RP"
static constexpr uint32_t Q4PACK_VERSION     = 2u;
static constexpr uint32_t Q4PACK_TILE_R      = 32u;
static constexpr uint32_t Q4PACK_TAIL_TILE_R = 4u;
static constexpr uint64_t Q4PACK_ALIGN_STRIP = 128u;
static constexpr uint64_t Q4PACK_ALIGN_PAGE  = 4096u;

enum Q4PackFlags : uint32_t {
    Q4PACK_FLAG_SOA_TILE32      = 1u << 0,
    Q4PACK_FLAG_HAS_TAIL_TILE4  = 1u << 1,
    Q4PACK_FLAG_OUTPUT_SLICED   = 1u << 2,
    Q4PACK_FLAG_OUTPUT_PERMUTED = 1u << 3,
};

#pragma pack(push, 1)

struct Q4PackFileHeader {
    uint32_t magic;                  // 0x51345250 ("Q4RP")
    uint32_t version;                // 2
    uint32_t flags;                  // Q4PackFlags bitmask
    uint32_t n_tensors;              // number of repacked quantized tensors
    uint64_t source_gguf_size;       // exact source GGUF shard size in bytes
    uint8_t  source_gguf_sha256[32]; // exact source GGUF SHA-256 digest
    uint64_t toc_offset;             // 4096B-aligned offset of Q4PackTensorEntry[n_tensors]
    uint64_t payload_base_offset;    // 4096B-aligned base offset of tensor payloads
    uint64_t perm_offset;            // 4096B-aligned offset of output.weight permutation tables (0 if none)
    uint32_t perm_count;             // n_vocab (248320) if Q4PACK_FLAG_OUTPUT_PERMUTED, else 0
    uint32_t output_default_slices;  // 2 for M=1 decode, 4 for M=2..4 MTP / gaming
    uint64_t reserved;               // reserved (must be 0)
    uint8_t  header_sha256[32];      // SHA-256 over header metadata + TOC + perm tables
};

struct Q4PackTensorEntry {
    char     name[64];               // exact GGUF tensor name (null-terminated)
    uint32_t orig_type;              // GGMLType enum value
    uint32_t tile_r;                 // 32
    uint32_t tail_r;                 // 0 (or 4 for N=260 hc_*_down_inject, or N%32)
    uint32_t n_slices;               // 1 (default), 2 or 4 for output.weight WDDM split
    int64_t  ne0;                    // K (columns / reduction dim)
    int64_t  ne1;                    // N (rows / output dim)
    int64_t  ne2;                    // E (1 for 2D, 256 for 3D routed experts)
    uint64_t file_offset;            // 4096B-aligned absolute byte offset in .q4pack
    uint64_t packed_bytes;           // exact repacked payload bytes (multiple of 128B)
    uint64_t orig_payload_bytes;     // exact bytes in source GGUF
    uint64_t expert_stride_bytes;    // packed_bytes / ne2 (multiple of 128B)
    uint64_t reserved;               // reserved (must be 0)
    uint8_t  packed_sha256[32];      // SHA-256 of repacked payload bytes
};

#pragma pack(pop)

static_assert(sizeof(Q4PackFileHeader) == 128, "Q4PackFileHeader must be 128 bytes");
static_assert(sizeof(Q4PackTensorEntry) == 176, "Q4PackTensorEntry must be 176 bytes");

// Exact geometry and byte-stride layout for one quantized tensor in .q4pack v2 SoA format.
struct Q4PackLayout {
    GGMLType type                = GGMLType::F32;
    bool     valid               = false;
    bool     has_d_plane         = false;
    bool     tail_uses_tile4     = false; // true for Q8_0 / Q4_K with tail_r == 4 (0B bloat!)
    uint32_t qk                  = 0;     // 32 (Q8_0) or 256 (all other 10 formats)
    uint32_t orig_block_bytes    = 0;     // GGML AoS block size
    uint32_t nb                  = 0;     // K / qk
    int64_t  K                   = 0;
    int64_t  N                   = 0;
    int64_t  E                   = 1;
    uint32_t n_full_strips       = 0;     // N / 32
    uint32_t tail_r              = 0;     // N % 32
    uint64_t d_plane_bytes       = 0;     // align128(nb * 64) if has_d_plane else 0 (0B pad when nb even)
    uint64_t block_body_bytes    = 0;     // exact 128B-aligned body bytes per superblock for TILE_R=32
    uint64_t strip_bytes         = 0;     // d_plane_bytes + nb * block_body_bytes
    uint64_t tail_bytes          = 0;     // exact 128B-aligned tail strip bytes (0 if tail_r == 0)
    uint64_t expert_stride_bytes = 0;     // n_full_strips * strip_bytes + tail_bytes (multiple of 128B)
    uint64_t total_packed_bytes  = 0;     // expert_stride_bytes * E
    uint64_t orig_expert_bytes   = 0;     // N * nb * orig_block_bytes
    uint64_t orig_total_bytes    = 0;     // orig_expert_bytes * E
};

// Row/strip slice descriptor for output.weight WDDM 200Hz anti-preemption slicing (< 1.1 ms/slice).
struct Q4SliceRange {
    uint32_t slice_idx   = 0;
    uint32_t row_start   = 0;
    uint32_t row_count   = 0;
    uint32_t strip_start = 0;
    uint32_t strip_count = 0;
    uint64_t byte_offset = 0; // relative to tensor base, strictly multiple of 128B
    uint64_t byte_size   = 0; // strictly multiple of 128B
};

// Returns true iff `type` is one of the 11 quantized formats supported by .q4pack v2.
bool is_q4pack_supported_type(GGMLType type) noexcept;

// Compute exact deterministic SoA layout & byte offsets for a [K, N, E] tensor.
Q4PackLayout compute_q4pack_layout(GGMLType type, int64_t K, int64_t N, int64_t E = 1) noexcept;

// Compute 2-slice (M=1 decode) or 4-slice (M=2..4 MTP / gaming) row/byte ranges for output.weight.
// Requires N % (32 * n_slices) == 0 (holds for Qwen4 N=248320 with n_slices in {1, 2, 4, 8}).
bool compute_output_slices(const Q4PackLayout& layout, uint32_t n_slices,
                           std::vector<Q4SliceRange>& slices_out, std::string& err);

// Verify that packed_to_orig[0..n-1] and orig_to_packed[0..n-1] form an exact bijection over [0..n-1].
bool verify_permutation_bijection(const uint32_t* packed_to_orig,
                                  const uint32_t* orig_to_packed,
                                  size_t n, std::string& err);

// Build inverse permutation table orig_to_packed from packed_to_orig (validating bijection).
bool invert_permutation(const uint32_t* packed_to_orig, size_t n,
                        std::vector<uint32_t>& orig_to_packed_out, std::string& err);

// Raw 32-byte FIPS 180-4 SHA-256 helpers (zero external dependencies).
void sha256_raw(const void* data, size_t len, uint8_t digest_out[32]) noexcept;
bool sha256_file_raw(const std::string& path, uint8_t digest_out[32], uint64_t* file_size_out, std::string& err);
std::string sha256_to_hex(const uint8_t digest[32]);

// ============================================================================
// Fast In-Memory 0-ULP Tensor Repacker / Unpacker / SoA Row Dequantizer
// ============================================================================

// Repack GGML AoS tensor [K, N, E] into .q4pack v2 128B-aligned SoA layout.
// Optional `packed_to_orig_perm` (length N, valid only when E == 1, e.g., output.weight)
// reorders output rows so packed row `p` receives original row `packed_to_orig_perm[p]`
// with ZERO extra VRAM!
bool repack_tensor_to_soa(GGMLType type, const void* src_ggml, void* dst_soa,
                          int64_t K, int64_t N, int64_t E,
                          std::string& err,
                          const uint32_t* packed_to_orig_perm = nullptr);

// Inverse unpack .q4pack v2 SoA layout back to exact GGML AoS blocks (memcmp == 0!).
// If repacked with `packed_to_orig_perm`, pass the same table to restore original row order.
bool unpack_soa_to_ggml(GGMLType type, const void* src_soa, void* dst_ggml,
                        int64_t K, int64_t N, int64_t E,
                        std::string& err,
                        const uint32_t* packed_to_orig_perm = nullptr);

// Direct 0-ULP FP32 dequantization of a single row `row in [0..N-1]` from one expert's SoA buffer.
// Supports both TILE_R=32 full strips and TILE_R=4 tail strips; matches dequantize_row() bit-for-bit!
bool dequantize_soa_row(GGMLType type, const void* expert_soa,
                        int64_t K, int64_t N, int64_t row, float* dst_f32);

// ============================================================================
// Offline .q4pack v2 Disk Cache Writer & Zero-Copy Direct-IO Reader
// ============================================================================

struct Q4PackTensorBuildInput {
    std::string name;
    GGMLType    type = GGMLType::F32;
    int64_t     ne0  = 0;
    int64_t     ne1  = 0;
    int64_t     ne2  = 1;
    uint32_t    n_slices = 1;
    const void* raw_ggml_data = nullptr;
    uint64_t    raw_ggml_bytes = 0;
};

struct Q4PackBuildOptions {
    bool     verify_roundtrip_memcmp = true;  // mandatory 0-ULP unpack memcmp==0 check
    bool     verify_dequant_0ulp     = true;  // mandatory max_abs_err == 0.0f check
    uint32_t output_default_slices   = 2;     // 2 for M=1 decode (4 for M=2..4 MTP)
    // Optional frequency permutation for output.weight (length == output.weight ne1, e.g. 248320)
    std::vector<uint32_t> output_packed_to_orig;
};

struct Q4PackBuildStats {
    uint32_t n_tensors_packed   = 0;
    uint64_t total_orig_bytes   = 0;
    uint64_t total_packed_bytes = 0;
    uint64_t output_file_bytes  = 0;
    uint32_t tail4_tensors      = 0;
};

// Write a complete .q4pack v2 file from an in-memory list of tensors (also used by test_q4pack).
// Writes atomically via temp file + rename; deletes temp file on any error or self-check failure.
bool write_q4pack_file(const std::string& out_path,
                       uint64_t source_gguf_size,
                       const uint8_t source_gguf_sha256[32],
                       const std::vector<Q4PackTensorBuildInput>& tensors,
                       const Q4PackBuildOptions& opts,
                       Q4PackBuildStats& stats_out,
                       std::string& err);

// Build .q4pack v2 cache directly by streaming quantized tensors from a GGUF v2/v3 file.
// Never buffers the entire 15.5 GB GGUF in RAM (streams one tensor at a time).
bool build_q4pack_from_gguf(const std::string& gguf_path,
                            const std::string& out_q4pack_path,
                            const Q4PackBuildOptions& opts,
                            Q4PackBuildStats& stats_out,
                            std::string& err);

// Reader for .q4pack v2 disk cache with strict SHA-256 tamper rejection and 4096B aligned I/O.
class Q4PackReader {
public:
    Q4PackReader() = default;
    ~Q4PackReader();

    Q4PackReader(const Q4PackReader&) = delete;
    Q4PackReader& operator=(const Q4PackReader&) = delete;

    // Open and verify header magic/version, optional source GGUF size/SHA-256, TOC bounds,
    // header_sha256 digest, and permutation bijection (if present).
    // Pass expected_gguf_size == 0 / expected_gguf_sha256 == nullptr to skip source binding check.
    bool open(const std::string& path,
              uint64_t expected_gguf_size,
              const uint8_t* expected_gguf_sha256,
              std::string& err,
              bool use_direct_io = false);

    void close();

    bool is_open() const noexcept { return open_; }
    const Q4PackFileHeader& header() const noexcept { return header_; }
    const std::vector<Q4PackTensorEntry>& entries() const noexcept { return entries_; }
    const Q4PackTensorEntry* find_tensor(const std::string& name) const noexcept;

    bool has_output_permutation() const noexcept { return !packed_to_orig_.empty(); }
    const std::vector<uint32_t>& output_packed_to_orig() const noexcept { return packed_to_orig_; }
    const std::vector<uint32_t>& output_orig_to_packed() const noexcept { return orig_to_packed_; }

    // Read full tensor payload into `dst` (must have >= entry.packed_bytes capacity).
    // When verify_sha256 == true, rejects tampered payloads with explicit error!
    bool read_tensor_payload(const Q4PackTensorEntry& entry, void* dst,
                             bool verify_sha256, std::string& err) const;

    // Read a single expert `expert_idx in [0..ne2-1]` directly from disk (4 KiB sector-safe).
    bool read_expert_payload(const Q4PackTensorEntry& entry, uint32_t expert_idx,
                             void* dst, std::string& err) const;

private:
    bool read_file_range(uint64_t abs_offset, void* dst, size_t nbytes, std::string& err) const;

    bool                           open_          = false;
    bool                           use_direct_io_ = false;
    std::string                    path_;
    uint64_t                       file_size_     = 0;
    Q4PackFileHeader               header_{};
    std::vector<Q4PackTensorEntry> entries_;
    std::vector<uint32_t>          packed_to_orig_;
    std::vector<uint32_t>          orig_to_packed_;

#ifdef _WIN32
    void* win_handle_ = nullptr;
#else
    int   posix_fd_   = -1;
#endif
};

} // namespace qwen4
