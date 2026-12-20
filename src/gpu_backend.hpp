#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace offram {

struct GpuRunResult {
    double wall_us = 0.0;       // Host commit -> completion wall-clock microseconds
    double gpu_hw_us = 0.0;     // Hardware GPUStartTime -> GPUEndTime microseconds (if supported)
    uint64_t finish_ns = 0;     // steady_clock timestamp upon completion
    size_t bytes_streamed = 0;  // Total weight bytes read across 2 layers
};

class GpuDecodeWorkload {
public:
    virtual ~GpuDecodeWorkload() = default;

    // Registers an externally allocated page-aligned buffer for zero-copy GPU visibility (Unified Memory / pinned DMA).
    virtual bool register_zero_copy_staging(void* aligned_ptr, size_t byte_len) = 0;

    // Launches 2 sequential transformer decode layer sweeps (each reading `bytes_per_layer` weights) asynchronously.
    virtual void submit_two_layers_async(size_t bytes_per_layer) = 0;

    // Waits for submitted 2-layer GPU pass to complete.
    virtual GpuRunResult wait_two_layers() = 0;

    // Reads back one scalar checksum from final layer output so nothing can be dead-code eliminated.
    virtual float last_output_sample() const = 0;

    virtual std::string device_name() const = 0;

    static std::unique_ptr<GpuDecodeWorkload> create(size_t max_two_layer_bytes);
};

} // namespace offram
