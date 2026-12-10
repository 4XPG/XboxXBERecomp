// The Direct3D 12 backend on a thread of its own. The title's render thread records each call with what the console
// takes at call time (state changes, resource headers, indices, rects) and goes on; vertex, texture and surface memory
// are read when the draw runs, as the console's GPU reads them after the call returns. The XDK's fences, busy checks
// and locks wait for that.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <smmintrin.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"
#include "gpu/simple_dirty.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

// commands handed over at once, so the render thread keeps close behind and a wait is short
constexpr uint32_t kBatchCommands = 64;

// resource headers the render thread reads: common, data, lock, format, size
constexpr uint32_t kHeaderBytes = 20, kHeaderSlot = 32;
constexpr uint32_t kHeaderRing = 1u << 20;  // guest memory for header copies; a copy is renewed after half a ring

enum class WaitFor : uint8_t { ReadBack, Resource, Fence, Flush, Copy, Frame, Count };

enum class Op : uint8_t { State, Draw, Clear, Copy, Present, Sync, RecordLate, Flush, Gamma, ClearReport, GetReport };

struct Cmd {
    Op op;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    float f = 0, g = 0;
    uint32_t data = 0, size = 0;  // bytes in Batch::bytes
    uint32_t e = 0;               // a draw's indices where the title keeps them
    int32_t vs = -1, ps = -1;     // index in Batch::vs / ps: the shader changed
    Surface s1, s2;
};

struct Batch {
    uint64_t id = 0;
    std::vector<Cmd> cmds;
    std::vector<uint8_t> bytes;
    std::vector<std::shared_ptr<VertexShader>> vs;
    std::vector<std::shared_ptr<PixelShader>> ps;
};

// the plain data in State, around its shader pointers and the resource headers (sent as copies); of the transforms only
// view, projection, texture and world are drawn with
struct Range {
    size_t off, len;
};
size_t At(const State& s, const void* p) { return size_t(static_cast<const uint8_t*>(p) - reinterpret_cast<const uint8_t*>(&s)); }
std::vector<Range> StateRanges() {
    static const State s;
    return {
        {At(s, &s.rs), At(s, &s.textures) - At(s, &s.rs)},  // simple goes by SendSimple
        {At(s, &s.index_buffer), At(s, &s.vs) - At(s, &s.index_buffer)},
        {At(s, &s.vsc), At(s, &s.rt) - At(s, &s.vsc)},
        {At(s, &s.scissor_count), At(s, &s.transforms) - At(s, &s.scissor_count)},
        {At(s, &s.transforms[2]), 2 * sizeof(s.transforms[0])},
        {At(s, &s.transforms[16]), 4 * sizeof(s.transforms[0])},
        {At(s, &s.transforms[256]), sizeof(s.transforms[0])},
        {At(s, &s.material), sizeof(State) - At(s, &s.material)},
    };
}

// equal bytes, 16 at a time: most of the state is compared on every draw
bool Same(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t i = 0;
    __m128i diff = _mm_setzero_si128();
    for (; i + 16 <= n; i += 16)
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
    if (!_mm_testz_si128(diff, diff)) return false;
    return i == n || !std::memcmp(a + i, b + i, n - i);
}

using Clock = std::chrono::steady_clock;
uint64_t Ns(Clock::time_point t) { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count()); }

class Threaded final : public Backend {
public:
    explicit Threaded(std::unique_ptr<Backend> inner) : inner_(std::move(inner)), ranges_(StateRanges()) {
        ring_ = mem::AllocSystem(kHeaderRing, 64);
        cur_ = NewBatch();
        std::thread([this] { Run(); }).detach();
    }
    ~Threaded() override {
        {
            std::lock_guard lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        std::unique_lock lock(m_);
        // at exit the worker may be gone mid-batch: then the inner backend is left, not freed under it
        if (!done_cv_.wait_for(lock, std::chrono::milliseconds(500), [&] { return exited_; })) (void)inner_.release();
    }

    bool Init(uint32_t width, uint32_t height) override { return inner_->Init(width, height); }

    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override {
        auto t = Clock::now();
        SendState(s);
        Cmd c{Op::Draw};
        c.a = prim;
        c.b = start;
        c.c = count;
        if (indices) {
            c.d = 1;
            c.data = Put(indices, size_t(count) * 2);
            c.e = uint32_t(indices - static_cast<const uint8_t*>(kernel::HostPtr(0)));
        }
        cur_->cmds.push_back(c);
        for (uint32_t tex : s.textures) Use(tex);
        for (uint32_t pal : s.palettes) Use(pal);
        for (const auto& st : s.streams) Use(st.vb);
        Use(s.rt.header);
        Use(s.zs.header);
        Written(s.rt);
        if (cur_->cmds.size() >= kBatchCommands) Submit();
        g_perf_capture_ns += Ns(t);
    }

    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z, uint32_t stencil) override {
        auto t = Clock::now();
        SendState(s);
        Cmd c{Op::Clear};
        c.a = count;
        c.b = flags;
        c.c = color;
        c.d = stencil;
        c.f = z;
        if (count && rects) {
            c.data = Put(rects, size_t(count) * 16);
            c.size = count * 16;
        }
        cur_->cmds.push_back(c);
        Use(s.rt.header);
        Use(s.zs.header);
        if (flags & kClearTarget) Written(s.rt);
        g_perf_capture_ns += Ns(t);
    }

    // rects and points are taken now; the copy itself, CPU or GPU, runs in order like the console's
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
              float src_kx, float src_ky) override {
        auto t = Clock::now();
        Cmd c{Op::Copy};
        c.a = count;
        c.f = src_kx;
        c.g = src_ky;
        c.b = count && src_rects ? Scratch(kernel::HostPtr(src_rects), count * 16) : 0;
        c.c = count && dst_points ? Scratch(kernel::HostPtr(dst_points), count * 8) : 0;
        c.s1 = src;
        c.s1.header = Header(src.header);
        c.s2 = dst;
        c.s2.header = Header(dst.header);
        cur_->cmds.push_back(c);
        Use(src.header);
        Use(dst.header);
        Written(dst);
        g_perf_capture_ns += Ns(t);
    }

    void Present(const Surface& front) override {
        auto t = Clock::now();
        Cmd c{Op::Present};
        c.s1 = front;
        c.s1.header = Header(front.header);
        cur_->cmds.push_back(c);
        Use(front.header);
        uint64_t id = Submit();
        g_perf_capture_ns += Ns(t);
        // the title records one frame while the one before it draws, on the GPU too: a GPU bound frame rate then paces
        // the game like a frame rate cap, and the frame times the game measures match the frames shown
        Wait(last_present_, WaitFor::Frame, nullptr);
        if (presents_) inner_->WaitGpuFrame(presents_ - 1);
        presents_++;
        last_present_ = id;
    }

    void Sync(uint32_t data, uint32_t) override { ReadBack(data, false); }

    void SyncLate(uint32_t data) override {
        if (!inner_->DeliverLate(data)) {
            if (diag::Perf()) LOG_FIRST(16, "render thread: no finished copy of %08X for a NOOVERWRITE lock, reading it back now", data);
            written_.insert(data);
            ReadBack(data, true);
        }
        Cmd c{Op::RecordLate};
        c.a = data;
        cur_->cmds.push_back(c);
    }

    void Flush() override {
        cur_->cmds.push_back(Cmd{Op::Flush});
        Wait(Submit(), WaitFor::Flush, "flush");
    }

    void SetGamma(const uint8_t* ramp) override {
        Cmd c{Op::Gamma};
        c.data = Put(ramp, 768);
        cur_->cmds.push_back(c);
    }

    void ClearReport() override { cur_->cmds.push_back(Cmd{Op::ClearReport}); }
    void GetReport(uint32_t report) override {
        Cmd c{Op::GetReport};
        c.a = report;
        cur_->cmds.push_back(c);
    }

    uint32_t Fence() override { return uint32_t(cur_->id); }
    bool FencePending(uint32_t fence) override { return fence > done_.load(); }
    void WaitFence(uint32_t fence) override { Wait(fence, WaitFor::Fence, "fence"); }
    bool Busy(uint32_t resource) override {
        auto it = last_use_.find(resource);
        return it != last_use_.end() && it->second > done_.load();
    }
    void WaitResource(uint32_t resource) override {
        auto it = last_use_.find(resource);
        if (it != last_use_.end()) Wait(it->second, WaitFor::Resource, "resource");
    }

private:
    Batch* NewBatch() {
        Batch* b;
        {
            std::lock_guard lock(m_);
            if (free_.empty()) {
                b = new Batch;
            } else {
                b = free_.back();
                free_.pop_back();
            }
        }
        b->id = ++next_id_;
        return b;
    }

    uint32_t Put(const void* p, size_t n) {
        size_t at = (cur_->bytes.size() + 3) & ~size_t(3);
        cur_->bytes.resize(at + n);
        std::memcpy(cur_->bytes.data() + at, p, n);
        return uint32_t(at);
    }

    void ReadBack(uint32_t data, bool late) {
        // only surfaces the GPU wrote since the last read-back hold anything newer than guest memory
        if (!written_.erase(data)) return;
        (late ? g_perf_sync_late : g_perf_sync_block)++;
        if (diag::Perf() && logged_.insert(uint64_t(data) << 1 | (late ? 1 : 0)).second)
            LOGI("render thread: read-back of %08X for %s", data, late ? "a NOOVERWRITE lock without a finished copy" : "a lock / BlockOnResource");
        Cmd c{Op::Sync};
        c.a = data;
        cur_->cmds.push_back(c);
        Wait(Submit(), WaitFor::ReadBack, "read-back");
    }

    // bytes the render thread reads through a guest address, in the header ring
    uint32_t Scratch(const void* p, uint32_t n) {
        uint32_t size = (n + kHeaderSlot - 1) & ~(kHeaderSlot - 1);
        if (ring_pos_ % kHeaderRing + size > kHeaderRing) ring_pos_ += kHeaderRing - ring_pos_ % kHeaderRing;
        uint32_t at = ring_ + uint32_t(ring_pos_ % kHeaderRing);
        ring_pos_ += size;
        std::memcpy(kernel::HostPtr(at), p, n);
        return at;
    }

    // A header as it is now. The console's push buffer takes a texture's format and address, and a surface's or vertex
    // buffer's address, when they are set; the title points the same header elsewhere before the GPU gets there.
    uint32_t Header(uint32_t header) {
        if (!header || !ring_) return header;
        // vertex buffer, index buffer and palette headers are 12 bytes: reading 20 can run off the end of the heap
        const uint32_t type = kernel::R32(header) & 0x70000;  // 0 vertex, 0x10000 index, 0x30000 palette
        uint8_t now[kHeaderBytes] = {};
        std::memcpy(now, kernel::HostPtr(header), type < 0x20000 || type == 0x30000 ? 12 : kHeaderBytes);
        Recent<HeaderCopy>& r = recent_headers_[(header >> 3) & 63];
        HeaderCopy& c = r.key == header ? *r.value : headers_[header];
        r = {header, &c};
        if (c.made && !std::memcmp(c.bytes, now, kHeaderBytes) && ring_pos_ - c.made < kHeaderRing / 2) return c.at;
        c.at = Scratch(now, kHeaderBytes);
        c.made = ring_pos_;
        std::memcpy(c.bytes, now, kHeaderBytes);
        return c.at;
    }

    // a field of the render thread's State, when it differs from what was sent
    void Delta(const void* field, const void* value, size_t n) {
        uint8_t* sent = reinterpret_cast<uint8_t*>(&sent_) + At(sent_, field);
        if (Same(sent, static_cast<const uint8_t*>(value), n)) return;
        std::memcpy(sent, value, n);
        uint32_t head[2] = {uint32_t(At(sent_, field)), uint32_t(n)};
        size_t at = cur_->bytes.size();
        cur_->bytes.resize(at + 8 + n);
        std::memcpy(cur_->bytes.data() + at, head, 8);
        std::memcpy(cur_->bytes.data() + at + 8, value, n);
    }

    void DeltaRange(const Range& r, const uint8_t* now) {
        for (size_t off = r.off, end = r.off + r.len; off < end; off += 64)
            Delta(reinterpret_cast<const uint8_t*>(&sent_) + off, now + off, std::min<size_t>(64, end - off));
    }

    // simple whole, or only the pieces the title marked when its Direct3D layer marks every write
    void SendSimple(const State& s) {
        static_assert(sizeof(State::simple) == sizeof(g_simple_dirty) * 8 * kSimplePiece * sizeof(uint32_t));
        if (!g_simple_tracked) {
            DeltaRange({At(s, &s.simple), sizeof(s.simple)}, reinterpret_cast<const uint8_t*>(&s));
            return;
        }
        for (size_t w = 0; w < g_simple_dirty.size(); w++) {
            for (uint64_t bits = g_simple_dirty[w]; bits; bits &= bits - 1) {
                size_t first = (w * 64 + size_t(std::countr_zero(bits))) * kSimplePiece;
                Delta(&sent_.simple[first], &s.simple[first], kSimplePiece * sizeof(uint32_t));
            }
            g_simple_dirty[w] = 0;
        }
    }

    // what changed since the last command, in 64 byte pieces
    void SendState(const State& s) {
        const uint8_t* now = reinterpret_cast<const uint8_t*>(&s);
        Cmd c{Op::State};
        size_t first = cur_->bytes.size();
        SendSimple(s);
        for (const Range& r : ranges_) DeltaRange(r, now);
        std::array<uint32_t, 4> textures;
        for (size_t i = 0; i < 4; i++) textures[i] = Header(s.textures[i]);
        Delta(&sent_.textures, &textures, sizeof(textures));
        std::array<uint32_t, 4> palettes;
        for (size_t i = 0; i < 4; i++) palettes[i] = Header(s.palettes[i]);
        Delta(&sent_.palettes, &palettes, sizeof(palettes));
        auto streams = s.streams;
        for (auto& st : streams) st.vb = Header(st.vb);
        Delta(&sent_.streams, &streams, sizeof(streams));
        Surface rt = s.rt, zs = s.zs;
        rt.header = Header(rt.header);
        zs.header = Header(zs.header);
        Delta(&sent_.rt, &rt, sizeof(rt));
        Delta(&sent_.zs, &zs, sizeof(zs));
        if (s.vs.get() != sent_.vs.get()) {
            sent_.vs = s.vs;
            c.vs = int32_t(cur_->vs.size());
            cur_->vs.push_back(s.vs);
        }
        if (s.ps.get() != sent_.ps.get()) {
            sent_.ps = s.ps;
            c.ps = int32_t(cur_->ps.size());
            cur_->ps.push_back(s.ps);
        }
        if (cur_->bytes.size() == first && c.vs < 0 && c.ps < 0) return;
        c.data = uint32_t(first);
        c.size = uint32_t(cur_->bytes.size() - first);
        cur_->cmds.push_back(c);
    }

    // resources by guest header: the batch that last read them
    void Use(uint32_t header) {
        if (!header) return;
        Recent<uint64_t>& r = recent_uses_[(header >> 3) & 63];
        if (r.key != header) r = {header, &last_use_[header]};
        *r.value = cur_->id;
    }
    void Written(const Surface& s) {
        if (s.header) written_.insert(mem::VirtualFromPhysical(s.data));
    }

    uint64_t Submit() {
        uint64_t id = cur_->id;
        {
            std::lock_guard lock(m_);
            queue_.push_back(cur_);
        }
        cv_.notify_one();
        cur_ = NewBatch();
        return id;
    }

    void Wait(uint64_t id, WaitFor kind, const char* why) {
        if (!id || done_.load() >= id) return;
        if (id >= cur_->id) id = Submit();
        auto t = Clock::now();
        {
            std::unique_lock lock(m_);
            done_cv_.wait(lock, [&] { return done_.load() >= id; });
        }
        uint64_t ns = Ns(t);
        g_perf_wait_ns += ns;
        g_perf_wait_kind_ns[size_t(kind)] += ns;
        if (why) {
            g_perf_waits++;
            if (diag::Perf()) LOG_FIRST(32, "render thread: the title waited %.2f ms for a %s", ns / 1e6, why);
        }
    }

    void Run() {
        using SetDescription = HRESULT(WINAPI*)(HANDLE, PCWSTR);
        if (auto set = reinterpret_cast<SetDescription>(
                reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription"))))
            set(GetCurrentThread(), L"render");
        for (;;) {
            interpolate_ = app::Get().frame_interpolation;
            bool showing = interpolate_ && shown_.at != Clock::time_point{};
            // The title's commands go first, replays fill the time between them. A replay that takes longer than a
            // refresh would otherwise be due again as it ends, and the title, waiting on its frame, would never run.
            Batch* b = nullptr;
            {
                std::unique_lock lock(m_);
                auto ready = [&] { return stop_ || !queue_.empty(); };
                if (showing)
                    cv_.wait_until(lock, next_show_, ready);
                else
                    cv_.wait(lock, ready);
                if (!queue_.empty()) {
                    b = queue_.front();
                    queue_.pop_front();
                } else if (stop_) {
                    break;
                }
            }
            if (!b) {
                if (showing && Clock::now() >= next_show_) Show();
                continue;
            }
            for (const Cmd& c : b->cmds) {
                if (interpolate_) Record(*b, c);
                Execute(*b, c);
            }
            uint64_t id = b->id;
            b->cmds.clear();
            b->bytes.clear();
            b->vs.clear();
            b->ps.clear();
            {
                std::lock_guard lock(m_);
                free_.push_back(b);
                done_.store(id);
            }
            done_cv_.notify_all();
        }
        std::lock_guard lock(m_);
        exited_ = true;
        done_cv_.notify_all();
    }

    void Execute(const Batch& b, const Cmd& c) {
        const uint8_t* data = b.bytes.data() + c.data;
        switch (c.op) {
            case Op::State: {
                Apply(state_, data, c.size);
                if (c.vs >= 0) state_.vs = b.vs[size_t(c.vs)];
                if (c.ps >= 0) state_.ps = b.ps[size_t(c.ps)];
                break;
            }
            case Op::Draw:
                if (interpolate_) RecordDraw(c);
                inner_->Draw(state_, c.a, c.b, c.c, c.d ? data : nullptr);
                break;
            case Op::Clear: inner_->Clear(state_, c.a, c.size ? data : nullptr, c.b, c.c, c.f, c.d); break;
            case Op::Copy: inner_->Copy(c.s1, c.s2, c.a, c.b, c.c, c.f, c.g); break;
            case Op::Present:
                if (interpolate_) {
                    KeepFrame(c.s1);
                } else {
                    // switched off: what was kept is stale by the time it is switched on again
                    if (shown_.at != Clock::time_point{} || rec_.open) {
                        rec_ = shown_ = Frame{};
                        before_.clear();
                        older_.clear();
                    }
                    inner_->Present(c.s1);
                }
                break;
            case Op::Sync: inner_->Sync(c.a, 0); break;
            case Op::RecordLate: inner_->RecordLate(c.a); break;
            case Op::Flush: inner_->Flush(); break;
            case Op::Gamma: inner_->SetGamma(data); break;
            case Op::ClearReport: inner_->ClearReport(); break;
            case Op::GetReport: inner_->GetReport(c.a); break;
        }
    }

    // State deltas onto s, as the title's thread sent them
    static void Apply(State& s, const uint8_t* data, uint32_t size) {
        uint8_t* to = reinterpret_cast<uint8_t*>(&s);
        for (const uint8_t* p = data; p < data + size;) {
            uint32_t head[2];
            std::memcpy(head, p, 8);
            std::memcpy(to + head[0], p + 8, head[1]);
            p += 8 + head[1];
        }
    }

    // Frame interpolation. The title's frames run as they come (every effect on guest memory, reports and
    // read-backs happens there) and are kept. At the monitor's refresh the newest whole frame is drawn again to
    // targets of its own: each draw matched to one of the frame before has its transforms (vertex constants, the
    // fixed function's view, projection and world) moved part way back toward it, by how far the display is
    // between the two frames' arrivals. The picture runs one title frame behind.
    struct DrawRec {
        uint64_t key = 0;
        uint64_t loose = 0;  // the key without textures and count: an animated texture, a level of detail
        uint64_t ident = 0;  // the key with the vertex and index data it reads: this part of this mesh
        bool prog = false;   // a vertex program: it reads its constants, the fixed function its transforms
        // a program's constants its oPos comes from, the lanes of each read (x 8 .. w 1); null when not known
        const std::array<uint8_t, 192>* pos = nullptr;
        int32_t match = -1;  // the frame before's draw this one continues
        std::array<std::array<float, 4>, 192> vsc{};
        std::array<std::array<float, 16>, 3> xf{};  // view, projection, world
    };
    struct Frame {
        State start;  // as the frame's first command found it
        std::vector<Cmd> cmds;
        std::vector<uint8_t> bytes;
        std::vector<std::shared_ptr<VertexShader>> vs;
        std::vector<std::shared_ptr<PixelShader>> ps;
        std::vector<DrawRec> draws;
        Surface front;
        Clock::time_point at{};  // when the title presented it; zero for none
        bool open = false;
    };
    static constexpr uint32_t kXf[3] = {2, 3, 256};  // D3DTS_VIEW, D3DTS_PROJECTION, D3DTS_WORLD

    static uint64_t LooseKey(const State& s, uint32_t prim) {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(s.vs_handle);
        mix(s.ps ? s.ps->handle : 0);
        mix(prim);
        mix(s.streams[0].stride);
        mix(s.rt.format);  // the title turns its frame buffers' memory each frame: not their address
        mix(s.rt.size);
        return h;
    }

    uint64_t DrawKey(const State& s, uint32_t prim, uint32_t count) const {
        uint64_t h = LooseKey(s, prim);
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(count);
        // the render thread's textures are header copies, made anew each frame: the texture is its data. A target the
        // title drew is a texture by its place in the frame, not its memory, which turns like the frame buffers'.
        for (uint32_t t : s.textures) {
            uint32_t data = t ? kernel::R32(t + 4) : 0;
            mix(drawn_.count(data & kPhysMask) ? kDrawnTexture : data);
        }
        return h;
    }

    // the live command, kept for replays: those that draw, clear or copy, with their data
    void Record(const Batch& b, const Cmd& c) {
        if (!rec_.open) {
            rec_.start = state_;
            rec_.open = true;
        }
        Cmd r = c;
        const uint8_t* data = b.bytes.data() + c.data;
        size_t n = 0;
        switch (c.op) {
            case Op::State:
                n = c.size;
                if (c.vs >= 0) {
                    r.vs = int32_t(rec_.vs.size());
                    rec_.vs.push_back(b.vs[size_t(c.vs)]);
                }
                if (c.ps >= 0) {
                    r.ps = int32_t(rec_.ps.size());
                    rec_.ps.push_back(b.ps[size_t(c.ps)]);
                }
                break;
            case Op::Draw: n = c.d ? size_t(c.c) * 2 : 0; break;
            case Op::Clear: n = c.size; break;
            case Op::Copy: break;
            default: return;
        }
        if (n) {
            r.data = uint32_t(rec_.bytes.size());
            rec_.bytes.insert(rec_.bytes.end(), data, data + n);
        }
        rec_.cmds.push_back(r);
    }

    // the draw state as the live command list reaches a draw: its key and transforms
    void RecordDraw(const Cmd& c) {
        if (state_.rt.data) drawn_.insert(state_.rt.data & kPhysMask);
        DrawRec& d = rec_.draws.emplace_back();
        d.key = DrawKey(state_, c.a, c.c);
        d.loose = LooseKey(state_, c.a);
        uint64_t h = d.key;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        for (const auto& st : state_.streams) mix(st.vb ? kernel::R32(st.vb + 4) : 0);  // headers are copies
        mix(c.b);
        mix(c.e);
        mix(state_.base_vertex);
        d.ident = h;
        d.prog = (state_.vs_handle & 1) && state_.vs && !state_.vs->program.empty();
        if (d.prog) {
            // the backend's key for the program, made the same way when it has not drawn it yet
            if (!state_.vs->hash) state_.vs->hash = Hash(state_.vs->program.data(), state_.vs->program.size() * 4) | 1;
            auto [it, made] = pos_rows_.try_emplace(state_.vs->hash);
            if (made) it->second = PositionConstants(state_.vs->program);
            if (std::any_of(it->second.begin(), it->second.end(), [](uint8_t l) { return l != 0; })) d.pos = &it->second;
        }
        d.vsc = state_.vsc;
        for (int i = 0; i < 3; i++) d.xf[i] = state_.transforms[kXf[i]];
    }

    void KeepFrame(const Surface& front) {
        rec_.front = front;
        rec_.at = Clock::now();
        Match();
        older_ = std::move(before_);
        before_ = std::move(shown_.draws);
        bool first = shown_.at == Clock::time_point{};
        shown_ = std::move(rec_);
        rec_ = Frame{};
        if (first) next_show_ = Clock::now();
        inner_->EndFrame(front);
    }

    // a draw's row: one vertex constant, or a row of the view, projection or world
    static constexpr size_t kRows = 192 + 12;
    // the rows a draw reads: a program its constants, the fixed function its view, projection and world. The others
    // are whatever an earlier draw left, and must not decide a pair.
    static size_t FirstRow(const DrawRec& d) { return d.prog ? 0 : 192; }
    static size_t EndRow(const DrawRec& d) { return d.prog ? 192 : kRows; }
    static const float* Row(const DrawRec& d, size_t r) {
        return r < 192 ? d.vsc[r].data() : &d.xf[(r - 192) / 4][(r - 192) % 4 * 4];
    }

    // Each of rec_'s draws continues one of shown_'s, in three rounds over the draws not paired yet:
    // - the same draw: its key and the vertex and index data it reads, a part of a mesh drawn again;
    // - the same key: what the title copies anew each frame (sprites, particles), whose memory moves;
    // - the same loose key: a texture that animates, a level of detail that changed, a draw that traded its texture
    //   with another (the sea and a hidden copy of itself, every 10 frames).
    // Within a round the nearest transforms pair first, so copies of one mesh (an aircraft's two flames, the puffs of
    // a trail) continue themselves when one comes or goes, not their neighbours in the frame's order. A pair whose
    // transforms jump, which would not be blended, is not made.
    void Match() {
        std::vector<char> taken(shown_.draws.size());
        Round(&DrawRec::ident, taken);
        Round(&DrawRec::key, taken);
        Round(&DrawRec::loose, taken);
    }

    // the draws not paired yet, grouped by one of their keys, paired within each group
    void Round(uint64_t DrawRec::*by, std::vector<char>& taken) {
        for (auto& [k, g] : groups_) {
            g.first.clear();
            g.second.clear();
        }
        for (size_t i = 0; i < shown_.draws.size(); i++)
            if (!taken[i]) groups_[shown_.draws[i].*by].first.push_back(int32_t(i));
        for (size_t i = 0; i < rec_.draws.size(); i++)
            if (rec_.draws[i].match < 0) groups_[rec_.draws[i].*by].second.push_back(int32_t(i));
        for (auto& [k, g] : groups_) Pair(g.first, g.second, taken);
        if (groups_.size() > 4096) groups_.clear();  // keys come and go with the scene
    }

    // to's draws continue from's, nearest first
    void Pair(const std::vector<int32_t>& from, const std::vector<int32_t>& to, std::vector<char>& taken) {
        if (from.empty() || to.empty()) return;
        if (from.size() == 1 && to.size() == 1) {
            DrawRec& next = rec_.draws[size_t(to[0])];
            if (Continues(shown_.draws[size_t(from[0])], next)) {
                next.match = from[0];
                taken[size_t(from[0])] = 1;
            }
            return;
        }
        // Weighing every pair costs the product of the counts: a crowd (the puffs of many trails) pairs in its order.
        if (from.size() * to.size() > kNearest) {
            for (size_t i = 0, j = 0; i < to.size() && j < from.size(); i++) {
                DrawRec& next = rec_.draws[size_t(to[i])];
                if (!Continues(shown_.draws[size_t(from[j])], next)) continue;
                next.match = from[j];
                taken[size_t(from[j++])] = 1;
            }
            return;
        }
        // A program's draws are weighed by the constant lanes its position comes from. The others can be large and
        // differ from copy to copy without saying where it is: the aircraft program's shadow projection (c16..c19) and
        // c24 spread over thousands between the missiles on one wing, and jump as the aircraft turns, so they decided
        // which missile continued which, and the missiles traded places in the in-between frames. A lane the program
        // does not read can hold anything: c25.w of one of the AV-8B's bombs was -3.7e19, which made every distance
        // in its group the same, and the bombs moved one pylon over.
        const DrawRec& first = shown_.draws[size_t(from[0])];
        rows_.clear();
        row_lanes_.clear();
        for (size_t r = FirstRow(first); r < EndRow(first); r++) {
            uint8_t lanes = first.pos ? (r < 192 ? (*first.pos)[r] : 0) : 0xF;
            if (!lanes) continue;
            const float* a = Row(first, r);
            auto differs = [&](const DrawRec& d) {
                const float* b = Row(d, r);
                for (int i = 0; i < 4; i++)
                    if ((lanes & (8 >> i)) && std::memcmp(&a[i], &b[i], 4)) return true;
                return false;
            };
            bool varies = false;
            for (int32_t i : from) varies = varies || differs(shown_.draws[size_t(i)]);
            for (int32_t i : to) varies = varies || differs(rec_.draws[size_t(i)]);
            if (varies) {
                rows_.push_back(r);
                row_lanes_.push_back(lanes);
            }
        }
        // the lanes compared: read by the position, and numbers (a NaN or infinity says nothing about where it is)
        auto use = [&](size_t k, int i, float x) { return (row_lanes_[k] & (8 >> i)) && std::isfinite(x); };
        // As many draws as before: they moved together by about their mean's move (the parts of one aircraft), which
        // comes out before comparing, so they pair by where they are in the group, not by how near they came. Two
        // flames 1.4 apart on an aircraft that moves 2 a frame are each nearer the other's last place.
        shift_.assign(rows_.size() * 4, 0.0);
        if (from.size() == to.size()) {
            for (size_t k = 0; k < rows_.size(); k++)
                for (int i = 0; i < 4; i++) {
                    double m = 0;
                    size_t n = 0;
                    for (int32_t t : to)
                        if (float v = Row(rec_.draws[size_t(t)], rows_[k])[i]; use(k, i, v)) m += v, n++;
                    for (int32_t f : from)
                        if (float v = Row(shown_.draws[size_t(f)], rows_[k])[i]; use(k, i, v)) m -= v, n++;
                    // every copy's lane a number, or it says nothing of the group's move
                    shift_[k * 4 + size_t(i)] = n == to.size() * 2 ? m / double(to.size()) : 0.0;
                }
        }
        pairs_.clear();
        for (int32_t t : to)
            for (int32_t f : from) {
                double d = 0;
                for (size_t k = 0; k < rows_.size(); k++) {
                    const float *x = Row(rec_.draws[size_t(t)], rows_[k]), *y = Row(shown_.draws[size_t(f)], rows_[k]);
                    for (int i = 0; i < 4; i++) {
                        if (!use(k, i, x[i]) || !use(k, i, y[i])) continue;
                        double v = double(x[i]) - double(y[i]) - shift_[k * 4 + size_t(i)];
                        d += v * v;
                    }
                }
                pairs_.push_back({d, {t, f}});
            }
        std::stable_sort(pairs_.begin(), pairs_.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        for (const auto& [d, tf] : pairs_) {
            DrawRec& next = rec_.draws[size_t(tf.first)];
            if (next.match >= 0 || taken[size_t(tf.second)]) continue;
            if (!Continues(shown_.draws[size_t(tf.second)], next)) continue;
            next.match = tf.second;
            taken[size_t(tf.second)] = 1;
        }
    }

    // from's transforms move on to to's: most of the rows that changed did not jump
    static bool Continues(const DrawRec& from, const DrawRec& to) {
        if (from.prog != to.prog) return false;
        int moved = 0, jumped = 0;
        for (size_t r = FirstRow(to); r < EndRow(to); r++) {
            const float *a = Row(from, r), *b = Row(to, r);
            if (std::memcmp(a, b, 16) == 0) continue;
            moved++;
            jumped += Jumps(a, b);
        }
        return jumped * 2 <= moved;
    }

    // a part (row) moved more than half its own size, in the lanes given (x 8 .. w 1): a camera cut or a new effect,
    // not motion
    static bool Jumps(const float* a, const float* b, uint8_t lanes = 0xF) {
        float d = 0, ma = 0, mb = 0;
        for (int i = 0; i < 4; i++) {
            if (!(lanes & (8 >> i))) continue;
            d += (b[i] - a[i]) * (b[i] - a[i]);
            ma += a[i] * a[i];
            mb += b[i] * b[i];
        }
        return d > 0.25f * std::max(ma, mb) && d > 1e-6f;
    }

    // a row moved on from a to b by about what it moved from older to a: steady motion, however far it went. A row
    // whose largest lane passes through zero moves more than half its size without jumping: c17.z of the aircraft
    // program's second matrix went -549, -359, -168, 24 a frame apart.
    static bool Steady(const float* older, const float* a, const float* b, uint8_t lanes) {
        float dv = 0, d = 0;
        for (int i = 0; i < 4; i++) {
            if (!(lanes & (8 >> i))) continue;
            float now = b[i] - a[i], then = a[i] - older[i];
            dv += (now - then) * (now - then);
            d += now * now;
        }
        return dv <= 0.25f * d;
    }

    // a row jumped from a to b, and did not move as steadily the frame before (older, when known)
    static bool Jumped(const float* older, const float* a, const float* b, uint8_t lanes = 0xF) {
        return Jumps(a, b, lanes) && !(older && Steady(older, a, b, lanes));
    }

    // s's transforms (this frame's) moved back toward from's by 1 - t; false for a cut, drawn as the frame has it.
    // older is the draw from continued, when known.
    // - The rows the position comes from make one transform: one of them jumping is a cut, however many of the draw's
    //   other rows (lights, fog, the shading's) moved on smoothly. Across the replay camera's cuts the F/A-18E's
    //   c4..c6 jumped while c7 and the lights did not; most rows not jumping, the draw blended, the jumped rows stayed
    //   at the new camera and the others went back toward the old, and its parts were drawn apart for a frame.
    // - A row that jumps outside them stays as this frame has it; the others blend.
    // - Without the position rows known, most of the rows that changed jumping is the cut.
    static bool Blend(State& s, const DrawRec& d, const DrawRec& from, const DrawRec* older, float t) {
        auto blend = [&](const float* a, float* b) {
            if (std::memcmp(a, b, 16) == 0) return false;
            for (int i = 0; i < 4; i++) b[i] = a[i] + (b[i] - a[i]) * t;
            return true;
        };
        if (!d.prog) {
            for (int x = 0; x < 3; x++)
                for (int r = 0; r < 4; r++)
                    if (Jumped(older ? &older->xf[x][r * 4] : nullptr, &from.xf[x][r * 4], &s.transforms[kXf[x]][r * 4]))
                        return false;
            bool moved = false;
            for (int x = 0; x < 3; x++)
                for (int r = 0; r < 4; r++) moved |= blend(&from.xf[x][r * 4], &s.transforms[kXf[x]][r * 4]);
            return moved;
        }
        const size_t n = s.vsc.size();
        auto jumped = [&](size_t i, uint8_t lanes) {
            return Jumped(older ? older->vsc[i].data() : nullptr, from.vsc[i].data(), s.vsc[i].data(), lanes);
        };
        if (d.pos) {
            for (size_t i = 0; i < n; i++)
                if (uint8_t lanes = (*d.pos)[i]; lanes && jumped(i, lanes)) return false;
            bool moved = false;
            for (size_t i = 0; i < n; i++)
                if ((*d.pos)[i] || !jumped(i, 0xF)) moved |= blend(from.vsc[i].data(), s.vsc[i].data());
            return moved;
        }
        int moved = 0, jumps = 0;
        for (size_t i = 0; i < n; i++) {
            if (std::memcmp(from.vsc[i].data(), s.vsc[i].data(), 16) == 0) continue;
            moved++;
            jumps += jumped(i, 0xF);
        }
        if (!moved || jumps * 2 > moved) return false;
        for (size_t i = 0; i < n; i++)
            if (!jumped(i, 0xF)) blend(from.vsc[i].data(), s.vsc[i].data());
        return true;
    }

    // the newest whole frame drawn again where the display is between it and the frame before, and shown
    void Show() {
        using namespace std::chrono;
        uint32_t console = app::ConsoleRefresh(), monitor = app::MonitorRefresh();
        auto period = nanoseconds(1000000000ull / (monitor ? monitor : 60));
        auto now = Clock::now();
        next_show_ = std::max(next_show_ + period, now);
        float t = std::clamp(duration<float>(now - shown_.at).count() * float(console), 0.0f, 1.0f);
        State& s = replay_;
        s = shown_.start;
        std::array<std::array<float, 4>, 192> vsc;
        std::array<std::array<float, 16>, 3> xf;
        inner_->SetReplay(true);
        size_t di = 0;
        for (const Cmd& c : shown_.cmds) {
            const uint8_t* data = shown_.bytes.data() + c.data;
            switch (c.op) {
                case Op::State:
                    Apply(s, data, c.size);
                    if (c.vs >= 0) s.vs = shown_.vs[size_t(c.vs)];
                    if (c.ps >= 0) s.ps = shown_.ps[size_t(c.ps)];
                    break;
                case Op::Draw: {
                    const DrawRec& d = shown_.draws[di++];
                    s.simple[kMCountEnable >> 2] = 0;
                    const uint8_t* indices = c.d ? data : nullptr;
                    if (d.match >= 0 && t < 1.0f) {
                        vsc = s.vsc;
                        for (int i = 0; i < 3; i++) xf[i] = s.transforms[kXf[i]];
                        const DrawRec& from = before_[size_t(d.match)];
                        const DrawRec* older = from.match >= 0 && size_t(from.match) < older_.size()
                                                   ? &older_[size_t(from.match)]
                                                   : nullptr;
                        Blend(s, d, from, older, t);
                        inner_->Draw(s, c.a, c.b, c.c, indices);
                        s.vsc = vsc;
                        for (int i = 0; i < 3; i++) s.transforms[kXf[i]] = xf[i];
                    } else {
                        inner_->Draw(s, c.a, c.b, c.c, indices);
                    }
                    break;
                }
                case Op::Clear: inner_->Clear(s, c.a, c.size ? data : nullptr, c.b, c.c, c.f, c.d); break;
                case Op::Copy: inner_->Copy(c.s1, c.s2, c.a, c.b, c.c, c.f, c.g); break;
                default: break;
            }
        }
        inner_->ShowReplay(shown_.front);
        inner_->SetReplay(false);
    }

    std::unique_ptr<Backend> inner_;
    std::vector<Range> ranges_;

    // the title's thread
    struct HeaderCopy {
        uint32_t at = 0;
        uint64_t made = 0;  // ring_pos_ after it was written
        uint8_t bytes[kHeaderBytes];
    };
    std::unordered_map<uint32_t, HeaderCopy> headers_;
    // the last few lookups, in front of the maps (their elements stay put)
    template <typename T>
    struct Recent {
        uint32_t key = 0;
        T* value = nullptr;
    };
    std::array<Recent<HeaderCopy>, 64> recent_headers_{};
    std::array<Recent<uint64_t>, 64> recent_uses_{};
    uint32_t ring_ = 0;
    uint64_t ring_pos_ = 0;
    Batch* cur_ = nullptr;
    State sent_;  // the state as the render thread will have it
    std::unordered_map<uint32_t, uint64_t> last_use_;
    std::unordered_set<uint32_t> written_;  // surfaces drawn since their last read-back, by data address
    std::unordered_set<uint64_t> logged_;   // perf diagnostic: read-backs named once, by address and kind
    uint64_t next_id_ = 0, last_present_ = 0;
    uint64_t presents_ = 0;

    // the render thread
    State state_;
    bool interpolate_ = false;
    Frame rec_, shown_;            // the title's frame being run; the newest whole one, which replays draw
    std::vector<DrawRec> before_;  // the frame before shown_'s draws, what they move from
    std::vector<DrawRec> older_;   // the frame before before_'s, what they moved from: how they were moving
    State replay_;
    Clock::time_point next_show_{};
    std::unordered_map<uint64_t, std::pair<std::vector<int32_t>, std::vector<int32_t>>> groups_;  // Round's
    std::vector<size_t> rows_;  // Pair's
    std::vector<uint8_t> row_lanes_;
    std::unordered_map<uint64_t, std::array<uint8_t, 192>> pos_rows_;  // PositionConstants by program hash
    std::vector<double> shift_;
    std::vector<std::pair<double, std::pair<int32_t, int32_t>>> pairs_;
    static constexpr size_t kNearest = 4096;  // the most pairs Pair weighs in a group
    std::unordered_set<uint32_t> drawn_;  // the targets the title has drawn, by physical address
    static constexpr uint32_t kPhysMask = 0x1FFFFFFF;
    static constexpr uint64_t kDrawnTexture = ~0ull;

    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    std::deque<Batch*> queue_;
    std::vector<Batch*> free_;
    std::atomic<uint64_t> done_{0};
    bool stop_ = false, exited_ = false;
};

}  // namespace

std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner) { return std::make_unique<Threaded>(std::move(inner)); }

}  // namespace gpu
