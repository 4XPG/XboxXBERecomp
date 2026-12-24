#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "app/app.h"
#include "gpu/state.h"

namespace kernel {
struct HostPicture;
}

namespace gpu {

// D3DCLEAR flags as the XDK defines them
enum : uint32_t {
    kClearTarget = 0xF0,  // ARGB channels
    kClearZ = 0x01,
    kClearStencil = 0x02,
};

class Backend {
public:
    virtual ~Backend() = default;
    // the title's back buffer size, the output window may differ
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    // rects: count D3DRECTs (4 x int32), null for the whole viewport
    virtual void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                       uint32_t stencil) = 0;
    // indices: the title's 16 bit indices, null for non indexed draws, then start is the first vertex
    virtual void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) = 0;
    // src_kx, src_ky: the source's guest pixels per pixel of its image, above 1 where the console's frame buffer is
    // multisampled or drawn scaled down
    virtual void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                      uint32_t dst_points_va, float src_kx, float src_ky) = 0;
    virtual void Present(const Surface& front) = 0;
    // Frame interpolation (the render thread's): the title's frames end with EndFrame, which shows nothing, and frames
    // replayed between them are shown instead. While SetReplay is on, draws, clears and copies go to targets of the
    // replay's own, count no pixels and leave guest memory alone; ShowReplay shows the replay's front buffer.
    virtual void EndFrame(const Surface& front) { Present(front); }
    virtual void SetReplay(bool) {}
    // a frame the interpolation cuts (a camera switch, MatchRefs): no history-based resolve (TAA) may
    // carry the view before it into this frame, and its present is held (the previous image stays up
    // one frame): the title drives its water layer to black on the switch frame itself (a fade
    // constant it sets for that frame), so showing it flashes the whole screen dark
    virtual void CutFrame() {}

    // draws of the frame before drawn into a replay (the render thread's Leavers): not the replayed frame's own, they
    // take their geometry from guest memory and leave the replay's count of its draws alone
    virtual void SetReplayExtra(bool) {}
    // the renderer can draw and show the in-between frames at all (D3D12): without it the title's frames just present
    virtual bool Interpolates() const { return false; }
    virtual void ShowReplay(const Surface&) {}
    // the GPU has not finished the in-between frame before the last one shown: the next one waits
    virtual bool ShowBehind() { return false; }
    // RenderHooks::Command
    virtual void Command(const State& /*s*/, uint32_t /*id*/, const float* /*p*/, uint32_t /*n*/) {}
    // the CPU is about to touch this resource's memory: write GPU results back first
    virtual void Sync(uint32_t data_va, uint32_t size) = 0;
    // a target's picture at the size the host drew it, false when there is none
    virtual bool ReadPicture(uint32_t /*data_va*/, kernel::HostPicture& /*out*/) { return false; }
    // a lock that does not wait for the GPU (NOOVERWRITE): a result a frame or two old is what the console gives too
    virtual void SyncLate(uint32_t data_va) = 0;
    // SyncLate in two for the render thread: DeliverLate (any thread) writes the newest finished copy to guest memory,
    // false when there is none recent; RecordLate (in order with the draws) starts a copy for a later lock
    virtual bool DeliverLate(uint32_t) { return false; }
    virtual void RecordLate(uint32_t) {}
    virtual void Flush() = 0;
    virtual void SetGamma(const uint8_t* ramp /*3 x 256*/) = 0;
    // visibility tests: draws count passing pixels while simple[kMCountEnable / 4] is set, ClearReport zeroes the
    // count, GetReport writes it to a 16 byte report once the GPU is past those draws; without them it stays pending
    virtual void ClearReport() {}
    virtual void GetReport(uint32_t /*report*/) {}

    // the XDK's fences and busy checks against the render thread; a backend that draws at once is never behind
    virtual uint32_t Fence() { return ++fence_; }
    virtual bool FencePending(uint32_t) { return false; }
    virtual void WaitFence(uint32_t) {}
    virtual bool Busy(uint32_t /*resource*/) { return false; }
    virtual void WaitResource(uint32_t /*resource*/) {}
    // until the GPU has drawn present number n, counted from 0; any thread
    virtual void WaitGpuFrame(uint64_t /*n*/) {}

    // GPU traces (gpu/trace.h): a recording starts from nothing kept, targets, textures and the frames kept for
    // replays, so its playback starts the same; counters[2] are the present and frame counts, read or set
    virtual void TraceReset() {}
    // the in-between frames counted in two windows: their number, their draws, and the draws that took the geometry
    // their title frame uploaded. why: what the logged line begins with; null turns the windows and logs nothing
    virtual void LogInterpStats(const char* /*why*/) {}
    virtual void TraceCounters(uint64_t* /*counters*/, bool /*set*/) {}
    // the render thread's interpolation switch, which the title's frames keep their reads and geometry by
    virtual void SetInterpolation(bool) {}
    // every frame shown, as the window shows it before the overlay, a few frames late
    struct FrameSink {
        virtual ~FrameSink() = default;
        virtual void Shown(uint64_t index, const uint8_t* bgra, uint32_t w, uint32_t h, uint32_t pitch) = 0;
    };
    virtual void SetFrameSink(FrameSink*) {}
    // the frames still in flight to the sink: waits for them
    virtual void DrainFrames() {}
    // frames shown so far (a FrameSink's index counts the same; TraceReset sets it back to 0)
    virtual uint64_t FramesShown() const { return 0; }
    // the last frame shown: how long the swap chain's Present blocked, ms
    virtual float LastSwapMs() const { return 0; }
    // GPU time per frame shown, from timestamps around each command list: while on, the frames the GPU is done
    // with since the last call, oldest first
    struct GpuTime {
        uint64_t frame;  // as FramesShown counts it
        float ms;        // the GPU busy on the lists since the frame before was shown
    };
    virtual void SetGpuTiming(bool) {}
    virtual void TakeGpuTimes(std::vector<GpuTime>&) {}
    // the GPU was removed, hung or reset: nothing drawn shows again; any thread
    virtual bool Lost() { return false; }

private:
    uint32_t fence_ = 0;
};

std::unique_ptr<Backend> CreateBackend();  // Direct3D 12
std::unique_ptr<Backend> CreateD3D11Backend();
std::unique_ptr<Backend> CreateVulkanBackend();
// a feature level 11_0 device on the hardware adapter the Direct3D 12 renderer uses
bool D3D12Supported();
// a Vulkan 1.3 device with what the Vulkan renderer needs
bool VulkanSupported();
// the renderer a setting gets
app::Renderer Renderer(app::Renderer setting);
std::unique_ptr<Backend> CreateRenderer(app::Renderer setting);  // Renderer(setting)'s backend
// the same backend driven from a thread of its own: calls return once recorded
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner);
// XBE_TRACE_PLAY: a recorded trace through inner on this thread, which owns the window; the process exit code
int PlayTrace(std::unique_ptr<Backend> inner, const wchar_t* path);
// as above; inner is the renderer's, read from the setting at boot (a change applies at the next start), and
// gives way to the first of the others that starts when it fails to start or loses the GPU. renderer: inner's
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner, app::Renderer renderer);

// perf diagnostic: the title's thread recording for the render thread, and waiting on it
inline std::atomic<uint64_t> g_perf_capture_ns{0}, g_perf_wait_ns{0}, g_perf_waits{0};
inline std::atomic<uint64_t> g_perf_wait_kind_ns[6];  // read-back, resource, fence, flush, copy, next frame
inline std::atomic<uint64_t> g_wait_total_ns[6];      // the same, never set back: GPU traces take their differences
// the title's present waiting on the GPU to finish the frame before (WaitGpuFrame), never set back: the pacing log's
inline std::atomic<uint64_t> g_gpu_wait_total_ns{0};
inline std::atomic<uint64_t> g_perf_sync_late{0}, g_perf_sync_block{0};  // read-backs the title waited for, by cause

// F3: save the next frame, every draw and target; stays set while the title presents nothing
inline std::atomic<bool> g_capture{false};

}  // namespace gpu
