#if defined(__APPLE__) && !defined(OFFRAM_NO_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_backend.hpp"
#include "io_backend.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace offram {

namespace {

// Each row = 16 KiB (1024 x 16-byte chunks = 8192 FP16 weights).
// 1 simdgroup (32 threads) reduces 1 row collaboratively using coalesced 512-byte SIMD transactions.
// 8 simdgroups per threadgroup (256 threads) = 8 rows (128 KiB) per threadgroup.
static NSString* const kMetalGemvSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct Half8 {
    half4 lo;
    half4 hi;
};

kernel void decode_layer_gemv(
    device const Half8* weights      [[buffer(0)]],
    device const Half8* x_in         [[buffer(1)]],
    device Half8*       y_out        [[buffer(2)]],
    constant uint&      num_rows     [[buffer(3)]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    constexpr uint ROW_CHUNKS = 1024; // 1024 * 16B = 16 KiB per row
    const uint row = tg_id * 8 + sg_id;
    if (row >= num_rows) return;

    device const Half8* row_ptr = weights + ulong(row) * ROW_CHUNKS;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    // Coalesced loop: 32 lanes read 32 contiguous 16-byte Half8 elements (512B) per step.
    for (uint c = lane; c < ROW_CHUNKS; c += 32) {
        Half8 w = row_ptr[c];
        Half8 x = x_in[c];
        acc0 = fma(float4(w.lo), float4(x.lo), acc0);
        acc1 = fma(float4(w.hi), float4(x.hi), acc1);
    }

    float sum = (acc0.x + acc0.y + acc0.z + acc0.w) + (acc1.x + acc1.y + acc1.z + acc1.w);
    float row_dot = simd_sum(sum);

    // Lane 0 writes output activation slot (wrapped modulo input vector length so Layer N+1 consumes it).
    if (lane == 0 && row < 8192) {
        uint idx = row >> 3;
        uint comp = row & 7;
        device half* out_scalars = reinterpret_cast<device half*>(y_out);
        out_scalars[idx * 8 + comp] = half(row_dot * 0.001f);
    }
}
)";

} // namespace

class MetalDecodeWorkload final : public GpuDecodeWorkload {
public:
    explicit MetalDecodeWorkload(size_t max_two_layer_bytes)
        : max_bytes_(((max_two_layer_bytes + 32768 - 1) / 32768) * 32768) {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                throw std::runtime_error("MTLCreateSystemDefaultDevice returned nil");
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                throw std::runtime_error("Failed to create MTLCommandQueue");
            }

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            id<MTLLibrary> lib = [device_ newLibraryWithSource:kMetalGemvSource options:opts error:&err];
            if (!lib) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error("Metal shader compile failed: " + msg);
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"decode_layer_gemv"];
            if (!fn) {
                throw std::runtime_error("Metal function decode_layer_gemv not found");
            }
            pso_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
            if (!pso_) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error("Metal PSO creation failed: " + msg);
            }

            // Allocate Unified Memory buffer for 2 layers of weights and fill with finite non-zero FP16 values.
            weights_buf_ = [device_ newBufferWithLength:max_bytes_ options:MTLResourceStorageModeShared];
            if (!weights_buf_) {
                throw std::runtime_error("Failed to allocate Metal weights buffer");
            }
            fill_random_fp16(static_cast<uint16_t*>([weights_buf_ contents]), max_bytes_ / sizeof(uint16_t), 0xA5A5F00D12345678ULL);

            constexpr size_t VEC_BYTES = 16384; // 1024 * 16B = 8192 FP16 activations
            act_x0_ = [device_ newBufferWithLength:VEC_BYTES options:MTLResourceStorageModeShared];
            act_mid_ = [device_ newBufferWithLength:VEC_BYTES options:MTLResourceStorageModeShared];
            act_out_ = [device_ newBufferWithLength:VEC_BYTES options:MTLResourceStorageModeShared];
            if (!act_x0_ || !act_mid_ || !act_out_) {
                throw std::runtime_error("Failed to allocate Metal activation buffers");
            }
            fill_random_fp16(static_cast<uint16_t*>([act_x0_ contents]), VEC_BYTES / sizeof(uint16_t), 0x1122334455667788ULL);
            std::memset([act_mid_ contents], 0, VEC_BYTES);
            std::memset([act_out_ contents], 0, VEC_BYTES);
        }
    }

    bool register_zero_copy_staging(void* aligned_ptr, size_t byte_len) override {
        return aligned_ptr != nullptr && byte_len > 0 &&
               (reinterpret_cast<uintptr_t>(aligned_ptr) % 4096) == 0;
    }

    void submit_two_layers_async(size_t bytes_per_layer) override {
        constexpr size_t ROW_BYTES = 16384;
        if (bytes_per_layer < ROW_BYTES) {
            throw std::invalid_argument("bytes_per_layer must be at least 16384 bytes");
        }
        size_t aligned_layer = (bytes_per_layer / ROW_BYTES) * ROW_BYTES;
        if (aligned_layer * 2 > max_bytes_) {
            throw std::invalid_argument("Requested 2*bytes_per_layer exceeds allocated Metal weights buffer");
        }
        uint32_t num_rows = static_cast<uint32_t>(aligned_layer / ROW_BYTES);
        uint32_t num_tgs = (num_rows + 7) / 8;

        cur_streamed_bytes_ = aligned_layer * 2;

        @autoreleasepool {
            cmd_buf_ = [queue_ commandBuffer];
            if (!cmd_buf_) {
                throw std::runtime_error("Failed to create Metal command buffer");
            }

            // Layer N: act_mid = W_N * act_x0
            {
                id<MTLComputeCommandEncoder> enc = [cmd_buf_ computeCommandEncoder];
                if (!enc) {
                    cmd_buf_ = nil;
                    throw std::runtime_error("Failed to create Metal compute command encoder");
                }
                [enc setComputePipelineState:pso_];
                [enc setBuffer:weights_buf_ offset:0 atIndex:0];
                [enc setBuffer:act_x0_ offset:0 atIndex:1];
                [enc setBuffer:act_mid_ offset:0 atIndex:2];
                [enc setBytes:&num_rows length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            // Layer N+1: act_out = W_{N+1} * act_mid (strict data dependency prevents overlap between N and N+1)
            {
                id<MTLComputeCommandEncoder> enc = [cmd_buf_ computeCommandEncoder];
                if (!enc) {
                    cmd_buf_ = nil;
                    throw std::runtime_error("Failed to create Metal compute command encoder");
                }
                [enc setComputePipelineState:pso_];
                [enc setBuffer:weights_buf_ offset:aligned_layer atIndex:0];
                [enc setBuffer:act_mid_ offset:0 atIndex:1];
                [enc setBuffer:act_out_ offset:0 atIndex:2];
                [enc setBytes:&num_rows length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            submit_ns_ = now_ns();
            [cmd_buf_ commit];
        }
    }

    GpuRunResult wait_two_layers() override {
        @autoreleasepool {
            if (!cmd_buf_) {
                throw std::runtime_error("Metal wait_two_layers called without active command buffer");
            }
            [cmd_buf_ waitUntilCompleted];
            uint64_t end_ns = now_ns();
            if ([cmd_buf_ status] == MTLCommandBufferStatusError) {
                std::string msg = [cmd_buf_ error] ? [[[cmd_buf_ error] localizedDescription] UTF8String] : "unknown";
                cmd_buf_ = nil;
                throw std::runtime_error("Metal command buffer execution error: " + msg);
            }

            double gpu_start = [cmd_buf_ GPUStartTime];
            double gpu_end = [cmd_buf_ GPUEndTime];
            double hw_us = (gpu_end > gpu_start && gpu_start > 0.0) ? (gpu_end - gpu_start) * 1e6 : 0.0;
            cmd_buf_ = nil;

            return GpuRunResult{
                static_cast<double>(end_ns - submit_ns_) / 1000.0,
                hw_us,
                end_ns,
                cur_streamed_bytes_,
            };
        }
    }

    float last_output_sample() const override {
        const auto* h = static_cast<const _Float16*>([act_out_ contents]);
        return static_cast<float>(h[0]);
    }

    std::string device_name() const override {
        return std::string([[device_ name] UTF8String]) + " (Metal Unified Memory)";
    }

private:
    static void fill_random_fp16(uint16_t* dst, size_t count, uint64_t seed) {
        // Build finite normalized FP16 numbers in [-0.5, -0.0625] U [+0.0625, +0.5]:
        // sign (1b) | exp in [11..13] (5b: 0x2C00..0x3400) | mantissa (10b)
        uint64_t rng = seed;
        size_t i = 0;
        while (i + 4 <= count) {
            uint64_t r = splitmix64(rng);
            for (int k = 0; k < 4; ++k) {
                uint16_t raw = static_cast<uint16_t>(r & 0xFFFF);
                uint16_t sign = raw & 0x8000;
                uint16_t exp = static_cast<uint16_t>((11 + ((raw >> 10) & 0x3)) << 10); // 11..14 -> [2^-4 .. 2^-1]
                uint16_t mant = raw & 0x03FF;
                dst[i + k] = sign | exp | mant;
                r >>= 16;
            }
            i += 4;
        }
        for (; i < count; ++i) {
            dst[i] = 0x3400; // 0.25
        }
    }

    size_t max_bytes_ = 0;
    size_t cur_streamed_bytes_ = 0;
    uint64_t submit_ns_ = 0;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_ = nil;
    id<MTLBuffer> weights_buf_ = nil;
    id<MTLBuffer> act_x0_ = nil;
    id<MTLBuffer> act_mid_ = nil;
    id<MTLBuffer> act_out_ = nil;
    id<MTLCommandBuffer> cmd_buf_ = nil;
};

std::unique_ptr<GpuDecodeWorkload> GpuDecodeWorkload::create(size_t max_two_layer_bytes) {
    return std::make_unique<MetalDecodeWorkload>(max_two_layer_bytes);
}

} // namespace offram

#endif // __APPLE__
