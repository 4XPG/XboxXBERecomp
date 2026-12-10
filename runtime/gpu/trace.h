#pragma once
// GPU traces: a stretch of play's command stream, recorded on the render thread, played back through the same renderer
// without the game. F4 starts and stops a recording (recordings\ beside the exe); XBE_TRACE_PLAY=<file> plays one.
//
// What the render thread's commands read from guest memory is recorded against a shadow of what playback's memory will
// hold: only bytes that differ are written, before the command that reads them. The backend's cache decisions that
// look at memory or lock epochs no read covers (MemSig, Changed, DirtyEpoch) are recorded as their results and
// returned in playback.
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gpu::trace {

// F4: start or stop a recording at the next present
inline std::atomic<bool> g_toggle{false};
// this thread's backend reads are recorded: the render thread, while a trace is written
inline thread_local bool t_record = false;
// a trace is playing: cache decisions come from it
inline bool g_play = false;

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
};

struct Header {
    char magic[4] = {'X', 'T', 'R', 'C'};
    uint32_t version = 1;
    uint32_t state_size = 0, cmd_size = 0;
    uint32_t guest_w = 0, guest_h = 0;
    uint32_t window_w = 0, window_h = 0;  // the swap chain's
    uint32_t output_w = 0, output_h = 0;  // app::Output(), which sizes render scale and aspect
    uint32_t render_percent = 100, aniso = 0;
    uint32_t console_hz = 60, monitor_hz = 0;
    uint32_t interp = 0;
    uint32_t ring = 0, ring_size = 0;  // the header ring's guest address
    uint64_t presents = 0, frame = 0;  // the backend's counters at the start
};

// recording, render thread
bool Start(const std::filesystem::path& path, const Header& h);
void Stop();
bool Recording();
uint64_t Written();  // bytes so far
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

}  // namespace gpu::trace
