#pragma once
// GPU traces: a stretch of play's command stream, recorded on the render thread, played back through the same renderer
// without the game. F4 starts and stops a recording (recordings\ beside the exe); XBE_TRACE_PLAY=<file> plays one.
//
// What the render thread's commands read from guest memory is recorded against a shadow of what playback's memory will
// hold: only bytes that differ are written, before the command that reads them. The backend's cache decisions that
// look at memory or lock epochs no read covers (MemSig, Changed, DirtyEpoch) are recorded as their results and
// returned in playback.
//
// The rolling buffer (trace_ring in the settings file, XBE_TRACE_RING=1, or Ctrl+F5) records the same stream without
// clearing anything, into memory, in segments of a second that each start with the render state. Segments older than
// 30 s are folded into a base image of guest memory; F5 writes the base image and the segments as a trace.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gpu::trace {

// F4: start or stop a recording at the next present
inline std::atomic<bool> g_toggle{false};
// Ctrl+F5: the rolling buffer on or off; F5: the rolling buffer saved
inline std::atomic<bool> g_ring_toggle{false}, g_ring_save{false};
// this thread's backend reads are recorded: the render thread, while a trace is written
inline thread_local bool t_record = false;
// a trace is playing: cache decisions come from it
inline bool g_play = false;

// the render thread's time in trace code, ns (the frame hash's apart), for the cost the log reports
inline uint64_t g_cost_ns = 0, g_hash_ns = 0;
struct CostScope {
    uint64_t& to;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit CostScope(uint64_t& n) : to(n) {}
    ~CostScope() { to += uint64_t((std::chrono::steady_clock::now() - t0).count()); }
};

void NoteRead(uint32_t va, uint32_t n);
void NoteWrite(uint32_t va, uint32_t n);
// the backend is about to read guest memory
inline void Read(uint32_t va, uint32_t n) {
    if (t_record && n) NoteRead(va, n);
}
// the backend wrote guest memory: playback writes the same
inline void Wrote(uint32_t va, uint32_t n) {
    if (t_record && n) NoteWrite(va, n);
}

enum Kind : uint8_t { kMemSig, kChanged, kDirtyEpoch };
bool Take(Kind k, uint32_t va, uint64_t& v);
void Put(Kind k, uint32_t va, uint64_t v);
// a cache decision's value: the recorded one in playback, recorded while recording
template <class F>
uint64_t Oracle(Kind k, uint32_t va, F&& compute) {
    uint64_t v;
    if (g_play && Take(k, va, v)) return v;
    v = compute();
    if (t_record) Put(k, va, v);
    return v;
}

// records: u8 type, u32 length, body
enum Rec : uint8_t {
    kHeader = 1,
    kMem,      // u32 va, bytes
    kOracle,   // u8 kind, u32 va, u64 value
    kVs,       // u32 id, VertexShader
    kPs,       // u32 id, PixelShader
    kState,    // u32 vs id, u32 ps id, State without its shader pointers
    kBatch,    // u32 commands, u32 bytes, u32 vs, u32 ps, Cmd[], bytes, vs ids, ps ids
    kAt,       // u32 command: the records up to the next kAt or kEnd are its reads
    kEnd,      // the rest of the batch
    kShow,     // f32 t, u64 ns since the start (not in older traces): an interpolated frame shown, its reads before it
    kHash,     // u64 frame shown, u64 hash: the live picture, for playback to compare
    kTime,     // u64 ns since the start: before each batch
    kGamma,    // 768 bytes
    kInterp,   // u8 on
    // version 2
    kWrote,    // u32 va, bytes: what the backend wrote to guest memory (a target's read-back), after the command
    kSeg,      // Seg: a segment's start, the render state after it
    kPerf,     // Perf: a title frame or an in-between frame, its times
    kSkip,     // u64 ns: a refresh without a frame, the GPU behind
    kGpu,      // GpuTime: a shown frame's GPU time, a few frames late
    kMark,     // Bookmark
    kPace,     // Pace: what paced the frames, at the start, each segment's and on a change (not in older traces)
};

// a segment's start: where playback of a saved rolling buffer begins its counts
struct Seg {
    uint64_t ns = 0;                       // since the recording started
    uint64_t presents = 0, frame = 0;      // the backend's counters
    uint64_t shown = 0;                    // frames shown since the recording started
    uint8_t interp = 0, pad[7] = {};
};
static_assert(sizeof(Seg) == 40);

enum PerfWhat : uint8_t { kTitleFrame, kInBetween };
struct Perf {
    uint64_t ns = 0;
    uint64_t index = ~0ull;  // the frame shown (counted from the recording's start), ~0 for a title frame not shown
    float render_ms = 0;     // the render thread running the frame's commands, or drawing the in-between frame
    float present_ms = 0;    // blocked in the swap chain's Present
    float wait_ms[6] = {};   // the title thread waiting for the render thread since the last title frame, by kind
    float t = 1;             // an in-between frame's place between the two title frames
    uint8_t what = kTitleFrame, pad[3] = {};
};
static_assert(sizeof(Perf) == 56);

struct GpuTime {
    uint64_t index = 0;  // the frame shown
    float ms = 0;        // the GPU busy on its command lists (those since the frame before was shown)
    uint32_t pad = 0;
};
static_assert(sizeof(GpuTime) == 16);

// what paced the frames shown: the settings and rates as they were. Traces from before it paced the title at the
// console's rate and the frames between at the monitor's refresh.
struct Pace {
    uint64_t ns = 0;            // since the recording started
    uint32_t interp_cap = 1;    // interp_fps_cap: 0 unlimited, 1 the monitor's refresh, else frames a second
    uint32_t fps_cap = 2;       // fps_cap, the title's without interpolation: 0 unlimited, 1 the refresh, 2 the console's
    uint32_t monitor_hz = 0, console_hz = 60;
    uint8_t vsync = 1, interp = 0, pad[6] = {};
};
static_assert(sizeof(Pace) == 32);

enum MarkWhy : uint8_t { kMarkUser, kMarkTitleGap, kMarkShowGap, kMarkSkip };
struct Bookmark {
    uint64_t ns = 0;
    float value = 0;  // the gap, ms
    uint8_t why = kMarkUser, pad[3] = {};
};
static_assert(sizeof(Bookmark) == 16);

// Fixed-width fields on disk. Renderer follows app::Renderer, msaa is the settings index.
struct Graphics {
    uint32_t renderer = 0, msaa = 0;
    uint8_t smaa = 0, fsr = 0, taa = 0, wide = 0;
    bool operator==(const Graphics&) const = default;
};
static_assert(sizeof(Graphics) == 12);

struct Header {
    char magic[4] = {'X', 'T', 'R', 'C'};
    uint32_t version = 3;
    uint32_t state_size = 0, cmd_size = 0;
    uint32_t guest_w = 0, guest_h = 0;
    uint32_t window_w = 0, window_h = 0;  // the swap chain's
    uint32_t output_w = 0, output_h = 0;  // app::Output(), which sizes render scale and aspect
    uint32_t render_percent = 100, aniso = 0;
    uint32_t console_hz = 60, monitor_hz = 0;
    uint32_t interp = 0;
    uint32_t ring = 0, ring_size = 0;  // the header ring's guest address
    uint64_t presents = 0, frame = 0;  // the backend's counters at the start
    // version 2: a saved rolling buffer, which starts with the live run's targets and interpolation history as they
    // were, where playback starts from nothing: its first frames can differ
    uint32_t warm = 0, reserved = 0;
    Graphics graphics;
    uint32_t reserved3 = 0;
};
constexpr size_t kHeaderV1 = 88;  // sizeof(Header) before warm
static_assert(offsetof(Header, warm) == kHeaderV1);
static_assert(offsetof(Header, graphics) == 96 && sizeof(Header) == 112);

// recording, render thread
bool Start(const std::filesystem::path& path, const Header& h);
// the rolling buffer: segments in memory, the last seconds of them kept (or fewer, to stay within bytes)
bool StartRing(const Header& h, uint32_t seconds, uint64_t bytes);
// the rolling buffer: what is recorded so far closes a segment, at ns since the recording started
void Segment(uint64_t ns);
// the rolling buffer: closes a segment, then the writer saves the buffer to path
void SaveRing(const std::filesystem::path& path, uint64_t ns);
void Stop();  // a rolling buffer is let go unsaved
bool Recording();
bool Ring();
uint64_t Written();  // bytes so far
struct RingStats {
    double seconds = 0;  // what a save would cover
    uint64_t bytes = 0;  // held in memory: segments and the base image's pages
};
RingStats RingNow();  // any thread
void Emit(Rec type, const void* body, size_t n);
void Emit(Rec type, const std::vector<std::pair<const void*, size_t>>& parts);
// the reads and decisions since the last Mark, after kAt{at} (at >= 0) or as they are (at < 0)
void Mark(int32_t at);

// playback
class Reader {
public:
    bool Open(const std::filesystem::path& path);
    bool Next(Rec& type, std::vector<uint8_t>& body);
    const Header& header() const { return h_; }
    ~Reader();

private:
    void* f_ = nullptr;
    Header h_;
    std::vector<uint8_t> buf_;
    size_t pos_ = 0, end_ = 0;
};
void ApplyMem(const uint8_t* body, size_t n);  // commits the page when it must
void QueueOracle(const uint8_t* body, size_t n);
void ClearOracles();

// a fast hash for shown frames
uint64_t FrameHash(const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch);
// a 32-bit top-down BMP
bool SaveBmp(const std::filesystem::path& path, const uint8_t* bgra, uint32_t w, uint32_t h);

}  // namespace gpu::trace
