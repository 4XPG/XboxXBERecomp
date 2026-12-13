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
#include <cstdio>
#include <deque>
#include <filesystem>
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
#include "gpu/trace.h"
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
    uint64_t ring_from = 0, ring_to = 0;  // the header ring bytes written for it, as positions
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
    explicit Threaded(std::unique_ptr<Backend> inner, bool player = false)
        : inner_(std::move(inner)), ranges_(StateRanges()), player_(player) {
        cur_ = NewBatch();
        if (player) return;  // a trace's commands, on the caller's thread
        ring_ = mem::AllocSystem(kHeaderRing, 64);
        std::thread([this] { Run(); }).detach();
    }
    ~Threaded() override {
        if (player_) {
            exited_ = true;
            return;
        }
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
        cur_->ring_from = batch_ring_;
        cur_->ring_to = batch_ring_ = ring_pos_;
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
            SetInterp(app::Get().frame_interpolation);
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
            bool tracing = trace::Recording(), presented = false;
            if (tracing) TraceBatch(*b);
            for (size_t i = 0; i < b->cmds.size(); i++) {
                Step(*b, b->cmds[i]);
                if (tracing) trace::Mark(int32_t(i));
                presented = presented || b->cmds[i].op == Op::Present;
            }
            if (tracing) trace::Emit(trace::kEnd, nullptr, 0);
            if (presented) AtPresent();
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

    void Step(const Batch& b, const Cmd& c) {
        if (interpolate_) Record(b, c);
        Execute(b, c);
    }

    void SetInterp(bool on) {
        if (on == interpolate_ && interp_sent_) return;
        interpolate_ = on;
        interp_sent_ = true;
        inner_->SetInterpolation(on);
        uint8_t v = on;
        if (trace::Recording()) trace::Emit(trace::kInterp, &v, 1);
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
            case Op::Gamma:
                std::memcpy(gamma_, data, sizeof(gamma_));
                have_gamma_ = true;
                inner_->SetGamma(data);
                break;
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
        Clock::time_point steady{};  // the same on the steady clock: a console period after the last, eased toward at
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
        if (shown_.at != Clock::time_point{}) {
            double gap = std::chrono::duration<double, std::milli>(rec_.at - shown_.at).count();
            Stats& st = StatsNow(rec_.at);
            st.frames++;
            st.gap_min = std::min(st.gap_min, gap);
            st.gap_max = std::max(st.gap_max, gap);
        }
        Match();
        SteadyClock(rec_);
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
        // As many draws as before: they moved together by about their median's move (the parts of one aircraft), which
        // comes out before comparing, so they pair by where they are in the group, not by how near they came. Two
        // flames 1.4 apart on an aircraft that moves 2 a frame are each nearer the other's last place. The median, not
        // the mean: the same count can be one draw gone and another come. A terrain tile left the view at one edge as
        // one came in at the other, 80 apart; that moved the group's mean by 10, more than the tiles' spacing, and
        // the tiles paired with their neighbours and were drawn apart for two in-between frames.
        shift_.assign(rows_.size() * 4, 0.0);
        if (from.size() == to.size()) {
            auto median = [](std::vector<double>& v) {
                size_t h = v.size() / 2;
                std::nth_element(v.begin(), v.begin() + ptrdiff_t(h), v.end());
                double m = v[h];
                if (v.size() % 2 == 0) m = (m + *std::max_element(v.begin(), v.begin() + ptrdiff_t(h))) / 2;
                return m;
            };
            for (size_t k = 0; k < rows_.size(); k++)
                for (int i = 0; i < 4; i++) {
                    lane_to_.clear();
                    lane_from_.clear();
                    for (int32_t t : to)
                        if (float v = Row(rec_.draws[size_t(t)], rows_[k])[i]; use(k, i, v)) lane_to_.push_back(v);
                    for (int32_t f : from)
                        if (float v = Row(shown_.draws[size_t(f)], rows_[k])[i]; use(k, i, v)) lane_from_.push_back(v);
                    // every copy's lane a number, or it says nothing of the group's move
                    if (lane_to_.size() == to.size() && lane_from_.size() == from.size())
                        shift_[k * 4 + size_t(i)] = median(lane_to_) - median(lane_from_);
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

    // The steady clock: each title frame a console period after the last, eased an eighth of the way toward when it
    // really came, so the jitter of its arrival (a millisecond or two) does not reach the in-between frames' t. A
    // frame more than a period off (a stall, a load, the first) sets the clock to its arrival.
    void SteadyClock(Frame& f) {
        using namespace std::chrono;
        uint32_t console = app::ConsoleRefresh();
        auto period = nanoseconds(1000000000ull / (console ? console : 60));
        if (steady_at_ == Clock::time_point{}) {
            steady_at_ = f.at;
        } else {
            auto expected = steady_at_ + period;
            auto off = f.at - expected;
            steady_at_ = (off > period || off < -period) ? f.at : expected + off / 8;
        }
        f.steady = steady_at_;
    }

    // the newest whole frame drawn again where the display is between it and the frame before, and shown
    void Show() {
        using namespace std::chrono;
        uint32_t console = app::ConsoleRefresh(), monitor = app::MonitorRefresh();
        auto period = nanoseconds(1000000000ull / (monitor ? monitor : 60));
        auto now = Clock::now();
        // the refresh this frame is for: its slot on the schedule, unless that is more than a refresh gone
        auto slot = now - next_show_ > period ? now : next_show_;
        next_show_ = std::max(next_show_ + period, now);
        // a refresh without a new frame, rather than a backlog the title's frames wait behind
        if (inner_->ShowBehind()) {
            StatsNow(now).skipped++;
            return;
        }
        bool steady = app::Get().steady_interpolation && shown_.steady != Clock::time_point{};
        // steady: sampled a little after the slot. A title frame can come in between a refresh's slot and its show; at
        // the slot itself that refresh would come before the frame's time, its t held at 0 and the next step doubled.
        float t = std::clamp(
            duration<float>(steady ? slot + kSteadyLead - shown_.steady : now - shown_.at).count() * float(console), 0.0f,
            1.0f);
        ShowAt(t);
        Stats& st = StatsNow(now);
        double ms = duration<double, std::milli>(Clock::now() - now).count();
        st.show_ms += ms;
        st.show_ms_max = std::max(st.show_ms_max, ms);
        if (trace::Recording()) {
            trace::Mark(-1);
            uint64_t ns = Ns(trace_t0_);
            trace::Emit(trace::kShow, {{&t, 4}, {&ns, 8}});
        }
    }

    // shown_ drawn again with its draws' transforms at t between before_'s (0) and its own (1)
    void ShowAt(float t) {
        stats_now_.shows++;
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
                    stats_now_.draws++;
                    if (d.match >= 0) stats_now_.paired++;
                    if (d.match >= 0 && t < 1.0f) {
                        vsc = s.vsc;
                        for (int i = 0; i < 3; i++) xf[i] = s.transforms[kXf[i]];
                        const DrawRec& from = before_[size_t(d.match)];
                        const DrawRec* older = from.match >= 0 && size_t(from.match) < older_.size()
                                                   ? &older_[size_t(from.match)]
                                                   : nullptr;
                        stats_now_.blended += Blend(s, d, from, older, t);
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

    // GPU traces (gpu/trace.h), the render thread's: recorded from a present on
    void AtPresent() {
        if (uint32_t what = g_reset.exchange(0)) Reset(what);
        bool toggle = trace::g_toggle.exchange(false);
        if (trace::Recording()) {
            const char* why = toggle ? nullptr
                              : Clock::now() - trace_t0_ > std::chrono::seconds(kTraceSeconds) ? "30 s"
                              : trace::Written() > kTraceBytes                                  ? "the size cap"
                              : app::Get().render_percent != trace_percent_                    ? "a render scale change"
                                                                                                 : "";
            if (!why || *why) StopTrace(why);
        } else if (toggle) {
            StartTrace();
        }
    }

    // F5 / F6: half of what a trace's start clears each, to tell which half a fault that a recording's start clears
    // lives in
    void Reset(uint32_t what) {
        const char* key = what & 1 ? "reset (F5)" : "reset (F6)";
        StatsWaits(stats_now_, false);
        for (const Stats* st : {&stats_last_, &stats_now_}) {
            const uint64_t* w = st->title_wait;
            LOGR("%s: %s the title waited for the render thread: read-back %.1f, resource %.1f, fence %.1f, flush %.1f, "
                 "copy %.1f, next frame %.1f ms",
                 key, st == &stats_last_ ? "2 s before," : "since,", w[0] / 1e6, w[1] / 1e6, w[2] / 1e6, w[3] / 1e6,
                 w[4] / 1e6, w[5] / 1e6);
            uint32_t n = std::max<uint32_t>(st->shows, 1);
            LOGR("%s: %s in-between frames %u (%u skipped, the GPU behind), title frames %u, gap %.1f..%.1f ms, %.2f ms "
                 "each (at most %.2f); a frame's draws %.1f, paired %.1f, blended %.1f",
                 key, st == &stats_last_ ? "2 s before," : "since,", st->shows, st->skipped, st->frames,
                 st->frames ? st->gap_min : 0.0, st->gap_max, st->show_ms / n, st->show_ms_max, double(st->draws) / n,
                 double(st->paired) / n, double(st->blended) / n);
        }
        inner_->LogInterpStats(key);
        if (what & 1) {
            LOGR("reset (F5): interpolation state, %zu draws shown, %zu before, %zu targets drawn, %zu key groups",
                 shown_.draws.size(), before_.size(), drawn_.size(), groups_.size());
            rec_ = shown_ = Frame{};
            before_.clear();
            older_.clear();
            drawn_.clear();
            groups_.clear();
        }
        if (what & 2) {
            LOGR("reset (F6): the backend's targets, textures and kept frames");
            inner_->TraceReset();
        }
    }

    void StartTrace() {
        // nothing kept from before: playback starts from the same nothing
        inner_->TraceReset();
        rec_ = shown_ = Frame{};
        before_.clear();
        older_.clear();
        drawn_.clear();
        groups_.clear();
        trace::Header h;
        h.state_size = sizeof(State);
        h.cmd_size = sizeof(Cmd);
        uint64_t c[4] = {};
        inner_->TraceCounters(c, false);
        h.presents = c[0];
        h.frame = c[1];
        h.guest_w = uint32_t(c[2]);
        h.guest_h = uint32_t(c[3]);
        RECT rc{};
        GetClientRect(static_cast<HWND>(app::Window()), &rc);
        h.window_w = uint32_t(std::max<LONG>(rc.right - rc.left, 1));
        h.window_h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 1));
        app::Mode out = app::Output();
        h.output_w = out.width;
        h.output_h = out.height;
        h.render_percent = trace_percent_ = app::Get().render_percent;
        h.aniso = app::Get().aniso;
        h.console_hz = app::ConsoleRefresh();
        h.monitor_hz = app::MonitorRefresh();
        h.interp = interpolate_;
        h.ring = ring_;
        h.ring_size = kHeaderRing;
        SYSTEMTIME tm;
        GetLocalTime(&tm);
        char name[32];
        snprintf(name, sizeof(name), "%04u%02u%02u_%02u%02u%02u.xtrc", tm.wYear, tm.wMonth, tm.wDay, tm.wHour,
                 tm.wMinute, tm.wSecond);
        if (!trace::Start(app::ExeDir() / "recordings" / name, h)) return;
        trace_ids_.clear();
        trace_keep_.clear();
        trace_t0_ = Clock::now();
        uint32_t ids[2] = {TraceVs(state_.vs), TracePs(state_.ps)};
        const uint8_t* st = reinterpret_cast<const uint8_t*>(&state_);
        size_t vs_at = At(state_, &state_.vs), vsc_at = At(state_, &state_.vsc);
        trace::Emit(trace::kState, {{ids, sizeof(ids)}, {st, vs_at}, {st + vsc_at, sizeof(State) - vsc_at}});
        if (have_gamma_) trace::Emit(trace::kGamma, gamma_, sizeof(gamma_));
        uint8_t on = interpolate_;
        trace::Emit(trace::kInterp, &on, 1);
        // guest memory as it is: physical memory and the header ring, which the state's headers point into
        trace::NoteRead(mem::kContiguousBase, mem::kPhysicalSize);
        trace::NoteRead(ring_, kHeaderRing);
        trace::Mark(-1);
        inner_->SetFrameSink(&hashes_);
        LOGR("trace: F4 again stops it, or %u s", kTraceSeconds);
    }

    void StopTrace(const char* why) {
        inner_->SetFrameSink(nullptr);
        if (why) LOGR("trace: stopped at %s", why);
        trace::Stop();
        trace_keep_.clear();
        trace_ids_.clear();
    }

    // a shader's id in the trace, written the first time
    uint32_t TraceVs(const std::shared_ptr<VertexShader>& vs) {
        if (!vs) return ~0u;
        auto [it, made] = trace_ids_.try_emplace(vs.get(), uint32_t(trace_ids_.size()));
        if (!made) return it->second;
        trace_keep_.push_back(vs);
        uint32_t head[5] = {it->second, vs->handle, vs->program_type, uint32_t(vs->decl.size()), uint32_t(vs->program.size())};
        uint32_t nconst = uint32_t(vs->constants.size());
        trace::Emit(trace::kVs, {{head, sizeof(head)},
                                 {&vs->hash, 8},
                                 {vs->decl.data(), vs->decl.size() * 4},
                                 {vs->program.data(), vs->program.size() * 4},
                                 {vs->inputs.data(), sizeof(vs->inputs)},
                                 {vs->stream_stride.data(), sizeof(vs->stream_stride)},
                                 {&nconst, 4},
                                 {vs->constants.data(), vs->constants.size() * sizeof(vs->constants[0])}});
        return it->second;
    }
    uint32_t TracePs(const std::shared_ptr<PixelShader>& ps) {
        if (!ps) return ~0u;
        auto [it, made] = trace_ids_.try_emplace(ps.get(), uint32_t(trace_ids_.size()));
        if (!made) return it->second;
        trace_keep_.push_back(ps);
        trace::Emit(trace::kPs, {{&it->second, 4}, {&ps->handle, 4}, {ps->def, sizeof(ps->def)}});
        return it->second;
    }

    // a batch as it starts: its commands, its shaders, the header ring bytes written for it
    void TraceBatch(const Batch& b) {
        uint64_t ns = Ns(trace_t0_);
        trace::Emit(trace::kTime, &ns, 8);
        trace_vs_.clear();
        trace_ps_.clear();
        for (const auto& v : b.vs) trace_vs_.push_back(TraceVs(v));
        for (const auto& p : b.ps) trace_ps_.push_back(TracePs(p));
        uint32_t head[4] = {uint32_t(b.cmds.size()), uint32_t(b.bytes.size()), uint32_t(b.vs.size()), uint32_t(b.ps.size())};
        trace::Emit(trace::kBatch, {{head, sizeof(head)},
                                    {b.cmds.data(), b.cmds.size() * sizeof(Cmd)},
                                    {b.bytes.data(), b.bytes.size()},
                                    {trace_vs_.data(), trace_vs_.size() * 4},
                                    {trace_ps_.data(), trace_ps_.size() * 4}});
        uint64_t n = std::min<uint64_t>(b.ring_to - b.ring_from, kHeaderRing);
        for (uint64_t p = b.ring_to - n; p < b.ring_to;) {
            uint64_t piece = std::min<uint64_t>(b.ring_to - p, kHeaderRing - p % kHeaderRing);
            trace::NoteRead(ring_ + uint32_t(p % kHeaderRing), uint32_t(piece));
            p += piece;
        }
        trace::Mark(-1);
    }

    struct HashSink final : FrameSink {
        void Shown(uint64_t index, const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) override {
            uint64_t v[2] = {index, trace::FrameHash(px, w, h, pitch)};
            trace::Emit(trace::kHash, v, sizeof(v));
        }
    };

public:
    // playback: the trace's records in order, on this thread; shows at the recorded t, or at each of ts after each
    // title frame
    int Play(trace::Reader& rd, FrameSink& sink, int interp, const std::vector<float>& ts, bool sync, bool realtime,
             bool& stop) {
        std::unordered_map<uint32_t, std::shared_ptr<VertexShader>> vss;
        std::unordered_map<uint32_t, std::shared_ptr<PixelShader>> pss;
        inner_->SetFrameSink(&sink);
        if (interp >= 0) SetInterp(interp != 0);
        // XBE_TRACE_CAPTURE=n[,m...]: an F3 capture of each of those title frames (needs XBE_CAPTURE_DIR)
        std::vector<uint64_t> captures;
        {
            char v[256];
            DWORD n = GetEnvironmentVariableA("XBE_TRACE_CAPTURE", v, sizeof(v));
            for (char* c = n && n < sizeof(v) ? v : nullptr; c && *c;) {
                captures.push_back(std::strtoull(c, &c, 10));
                while (*c == ',' || *c == ' ') c++;
            }
        }
        uint64_t title_frames = 0;
        Batch b;
        size_t next = 0;
        auto run_to = [&](size_t end) {
            for (; next < end && next < b.cmds.size(); next++) Step(b, b.cmds[next]);
            trace::ClearOracles();
        };
        auto u32 = [](const uint8_t*& p) {
            uint32_t v;
            std::memcpy(&v, p, 4);
            p += 4;
            return v;
        };
        // realtime: each batch and show waits for its time in the recording, from the first one's
        Clock::time_point start{};
        auto wait_for = [&](uint64_t ns) {
            if (!realtime) return;
            if (start == Clock::time_point{}) start = Clock::now() - std::chrono::nanoseconds(ns);
            auto when = start + std::chrono::nanoseconds(ns);
            while (!stop && Clock::now() + std::chrono::milliseconds(2) < when) {
                Sleep(1);
                Pump(stop);
            }
            while (Clock::now() < when) std::this_thread::yield();
        };
        trace::Rec type;
        std::vector<uint8_t> body;
        uint64_t batches = 0;
        while (!stop && rd.Next(type, body)) {
            const uint8_t* p = body.data();
            switch (type) {
                case trace::kMem: trace::ApplyMem(p, body.size()); break;
                case trace::kOracle: trace::QueueOracle(p, body.size()); break;
                case trace::kVs: {
                    auto vs = std::make_shared<VertexShader>();
                    uint32_t id = u32(p);
                    vs->handle = u32(p);
                    vs->program_type = u32(p);
                    uint32_t nd = u32(p), np = u32(p);
                    std::memcpy(&vs->hash, p, 8);
                    p += 8;
                    vs->decl.assign(reinterpret_cast<const uint32_t*>(p), reinterpret_cast<const uint32_t*>(p) + nd);
                    p += nd * 4;
                    vs->program.assign(reinterpret_cast<const uint32_t*>(p), reinterpret_cast<const uint32_t*>(p) + np);
                    p += np * 4;
                    std::memcpy(vs->inputs.data(), p, sizeof(vs->inputs));
                    p += sizeof(vs->inputs);
                    std::memcpy(vs->stream_stride.data(), p, sizeof(vs->stream_stride));
                    p += sizeof(vs->stream_stride);
                    vs->constants.resize(u32(p));
                    std::memcpy(vs->constants.data(), p, vs->constants.size() * sizeof(vs->constants[0]));
                    vss[id] = vs;
                    break;
                }
                case trace::kPs: {
                    auto ps = std::make_shared<PixelShader>();
                    uint32_t id = u32(p);
                    ps->handle = u32(p);
                    std::memcpy(ps->def, p, sizeof(ps->def));
                    pss[id] = ps;
                    break;
                }
                case trace::kState: {
                    uint32_t vi = u32(p), pi = u32(p);
                    uint8_t* st = reinterpret_cast<uint8_t*>(&state_);
                    size_t vs_at = At(state_, &state_.vs), vsc_at = At(state_, &state_.vsc);
                    std::memcpy(st, p, vs_at);
                    std::memcpy(st + vsc_at, p + vs_at, sizeof(State) - vsc_at);
                    state_.vs = vi == ~0u ? nullptr : vss[vi];
                    state_.ps = pi == ~0u ? nullptr : pss[pi];
                    break;
                }
                case trace::kGamma:
                    std::memcpy(gamma_, p, sizeof(gamma_));
                    have_gamma_ = true;
                    inner_->SetGamma(gamma_);
                    break;
                case trace::kInterp:
                    if (interp < 0) SetInterp(p[0] != 0);
                    break;
                case trace::kBatch: {
                    uint32_t nc = u32(p), nb = u32(p), nv = u32(p), np = u32(p);
                    b.cmds.resize(nc);
                    std::memcpy(b.cmds.data(), p, nc * sizeof(Cmd));
                    p += nc * sizeof(Cmd);
                    b.bytes.assign(p, p + nb);
                    p += nb;
                    b.vs.clear();
                    b.ps.clear();
                    for (uint32_t i = 0; i < nv; i++) b.vs.push_back(vss[u32(p)]);
                    for (uint32_t i = 0; i < np; i++) b.ps.push_back(pss[u32(p)]);
                    next = 0;
                    break;
                }
                case trace::kAt: run_to(u32(p)); break;
                case trace::kTime: {
                    uint64_t ns;
                    std::memcpy(&ns, p, 8);
                    wait_for(ns);
                    break;
                }
                case trace::kEnd: {
                    run_to(b.cmds.size());
                    // The GPU idle after each batch: a playback far ahead of it does not show the same frames
                    // twice (a few of 3,955 differed between runs on one trace, late in it; the cause is not found)
                    if (sync) inner_->Flush();
                    bool presented = !b.cmds.empty() && b.cmds.back().op == Op::Present;
                    if (presented && ++title_frames &&
                        std::find(captures.begin(), captures.end(), title_frames + 1) != captures.end()) {
                        LOGR("trace: capturing title frame %llu", (unsigned long long)(title_frames + 1));
                        g_capture = true;  // F3 captures the next frame: set one frame ahead
                    }
                    if (presented && interpolate_ && shown_.at != Clock::time_point{})
                        for (float t : ts) ShowAt(t);
                    if ((++batches & 15) == 0) Pump(stop);
                    break;
                }
                case trace::kShow: {
                    float t;
                    std::memcpy(&t, p, 4);
                    if (body.size() >= 12) {  // older traces have no time on their shows
                        uint64_t ns;
                        std::memcpy(&ns, p + 4, 8);
                        wait_for(ns);
                    }
                    if (ts.empty() && interpolate_ && shown_.at != Clock::time_point{}) ShowAt(t);
                    trace::ClearOracles();
                    break;
                }
                default: break;  // kHash: the caller's
            }
        }
        inner_->DrainFrames();
        inner_->SetFrameSink(nullptr);
        return 0;
    }

private:
    static void Pump(bool& stop) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) stop = true;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    static constexpr uint32_t kTraceSeconds = 30;
    static constexpr uint64_t kTraceBytes = 8ull << 30;
    bool player_ = false;
    bool interp_sent_ = false;
    uint8_t gamma_[768] = {};
    bool have_gamma_ = false;
    Clock::time_point trace_t0_{};
    uint32_t trace_percent_ = 0;
    std::unordered_map<const void*, uint32_t> trace_ids_;
    std::vector<std::shared_ptr<void>> trace_keep_;
    std::vector<uint32_t> trace_vs_, trace_ps_;
    HashSink hashes_;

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
    uint64_t batch_ring_ = 0;  // ring_pos_ at the last Submit
    uint64_t presents_ = 0;

    // the render thread
    State state_;
    bool interpolate_ = false;
    Frame rec_, shown_;            // the title's frame being run; the newest whole one, which replays draw
    std::vector<DrawRec> before_;  // the frame before shown_'s draws, what they move from
    std::vector<DrawRec> older_;   // the frame before before_'s, what they moved from: how they were moving
    State replay_;
    Clock::time_point next_show_{};
    Clock::time_point steady_at_{};  // SteadyClock's
    static constexpr auto kSteadyLead = std::chrono::microseconds(3000);
    // diagnosis (F5, F6): the in-between frames and the title frames they come between, in windows of 2 s
    struct Stats {
        uint32_t shows = 0, frames = 0, skipped = 0;
        double gap_min = 1e9, gap_max = 0, show_ms = 0, show_ms_max = 0;
        uint64_t draws = 0, paired = 0, blended = 0;
        uint64_t title_wait[size_t(WaitFor::Count)] = {};  // the title thread waiting for the render thread, ns
    };
    uint64_t stats_wait_base_[size_t(WaitFor::Count)] = {};
    void StatsWaits(Stats& st, bool rebase) {
        for (size_t k = 0; k < size_t(WaitFor::Count); k++) {
            uint64_t v = g_perf_wait_kind_ns[k].load();
            st.title_wait[k] = v >= stats_wait_base_[k] ? v - stats_wait_base_[k] : 0;
            if (rebase) stats_wait_base_[k] = v;
        }
    }
    Stats stats_now_, stats_last_;
    Clock::time_point stats_window_{};
    Stats& StatsNow(Clock::time_point now) {
        if (now - stats_window_ > std::chrono::seconds(2)) {
            StatsWaits(stats_now_, true);
            stats_last_ = stats_now_;
            stats_now_ = {};
            stats_window_ = now;
        }
        return stats_now_;
    }
    std::unordered_map<uint64_t, std::pair<std::vector<int32_t>, std::vector<int32_t>>> groups_;  // Round's
    std::vector<size_t> rows_;  // Pair's
    std::vector<uint8_t> row_lanes_;
    std::unordered_map<uint64_t, std::array<uint8_t, 192>> pos_rows_;  // PositionConstants by program hash
    std::vector<double> shift_, lane_to_, lane_from_;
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

// playback's frames: their hashes against the recording's, a lossless video through ffmpeg when it is on the path
struct PlaySink final : Backend::FrameSink {
    std::unordered_map<uint64_t, uint64_t> live;  // the recording's hashes by frame shown
    FILE* csv = nullptr;
    FILE* video = nullptr;
    std::wstring video_cmd;
    uint64_t frames = 0, compared = 0, differ = 0, first_differ = ~0ull;

    void Shown(uint64_t index, const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) override {
        uint64_t hash = trace::FrameHash(px, w, h, pitch);
        frames++;
        auto it = live.find(index);
        const char* match = "";
        if (it != live.end()) {
            compared++;
            match = it->second == hash ? "same" : "differs";
            if (it->second != hash) {
                if (!differ) first_differ = index;
                differ++;
            }
        }
        if (csv) {
            if (it != live.end())
                fprintf(csv, "%llu,%016llx,%016llx,%s\n", (unsigned long long)index, (unsigned long long)hash,
                        (unsigned long long)it->second, match);
            else
                fprintf(csv, "%llu,%016llx,,\n", (unsigned long long)index, (unsigned long long)hash);
        }
        if (!video_cmd.empty() && !video) {
            wchar_t size[32];
            swprintf(size, 32, L" -s %ux%u", w, h);
            std::wstring cmd = video_cmd;
            cmd.replace(cmd.find(L"%SIZE%"), 6, size);
            video = _wpopen(cmd.c_str(), L"wb");
            if (!video) video_cmd.clear();
        }
        if (video)
            for (uint32_t y = 0; y < h; y++) fwrite(px + size_t(y) * pitch, 1, size_t(w) * 4, video);
    }
};

}  // namespace

std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner) { return std::make_unique<Threaded>(std::move(inner)); }

// XBE_TRACE_PLAY=<file>, with
// - XBE_TRACE_OUT: the folder for frames.csv, summary.txt and frames.mkv; the trace's name + "_play" by default
// - XBE_TRACE_INTERP=0/1: interpolation off or on, else as recorded
// - XBE_TRACE_T=0,0.5,1: after each title frame, a frame shown at each t, else the recording's shows at theirs
// - XBE_TRACE_VIDEO=0: no video; XBE_TRACE_CROP=w:h:x:y crops it
// - XBE_TRACE_FAST=1: no wait for the GPU after each batch
// - XBE_TRACE_REALTIME=1: played at the recording's pace, to watch in its window
// - XBE_TRACE_CAPTURE=n[,m...]: an F3 capture of title frames n, m (with XBE_CAPTURE_DIR set)
int PlayTrace(std::unique_ptr<Backend> inner, const wchar_t* path) {
    auto env = [](const wchar_t* name) {
        wchar_t v[512];
        DWORD n = GetEnvironmentVariableW(name, v, 512);
        return n && n < 512 ? std::wstring(v, n) : std::wstring();
    };
    trace::Reader rd;
    if (!rd.Open(path)) {
        LOGE("trace: could not read %ls", path);
        return 1;
    }
    const trace::Header& h = rd.header();
    if (h.state_size != sizeof(State) || h.cmd_size != sizeof(Cmd)) {
        LOGE("trace: recorded by another build (state %u, command %u bytes; this one %zu, %zu)", h.state_size,
             h.cmd_size, sizeof(State), sizeof(Cmd));
        return 1;
    }
    std::filesystem::path out = env(L"XBE_TRACE_OUT");
    if (out.empty()) out = std::filesystem::path(path).replace_extension().wstring() + L"_play";
    std::error_code ec;
    std::filesystem::create_directories(out, ec);
    int interp = -1;
    if (auto v = env(L"XBE_TRACE_INTERP"); !v.empty()) interp = v[0] == L'1';
    std::vector<float> ts;
    for (std::wstring v = env(L"XBE_TRACE_T"); !v.empty();) {
        size_t c = v.find(L',');
        ts.push_back(std::wcstof(v.substr(0, c).c_str(), nullptr));
        v = c == std::wstring::npos ? std::wstring() : v.substr(c + 1);
    }
    bool on = interp >= 0 ? interp == 1 : h.interp != 0;
    PlaySink sink;
    // a first pass for the recording's hashes, which come a few frames late
    {
        trace::Reader scan;
        scan.Open(path);
        trace::Rec type;
        std::vector<uint8_t> body;
        while (scan.Next(type, body))
            if (type == trace::kHash && body.size() >= 16) {
                uint64_t v[2];
                std::memcpy(v, body.data(), 16);
                sink.live[v[0]] = v[1];
            }
    }
    // the recording's frames stand for these only when they show the same frames
    bool comparable = ts.empty() && on == (h.interp != 0);
    if (!comparable) sink.live.clear();
    sink.csv = _wfopen((out / L"frames.csv").c_str(), L"w");
    if (sink.csv) fprintf(sink.csv, "frame,hash,live,match\n");
    if (env(L"XBE_TRACE_VIDEO") != L"0") {
        uint32_t rate = on ? (h.monitor_hz ? h.monitor_hz : 60) : h.console_hz;
        std::wstring crop = env(L"XBE_TRACE_CROP");
        sink.video_cmd = L"ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgra%SIZE% -r " + std::to_wstring(rate) +
                         L" -i - " + (crop.empty() ? L"" : L"-vf crop=" + crop + L" ") +
                         L"-c:v libx264rgb -qp 0 -preset ultrafast \"" + (out / L"frames.mkv").wstring() + L"\"";
    }
    LOGR("trace: playing %ls, interpolation %s, into %ls", path, on ? "on" : "off", out.c_str());
    trace::g_play = true;
    uint64_t c[4] = {h.presents, h.frame, 0, 0};
    inner->TraceReset();
    inner->TraceCounters(c, true);
    auto t0 = std::chrono::steady_clock::now();
    bool stop = false;
    {
        Threaded player(std::move(inner), true);
        player.Play(rd, sink, interp, ts, env(L"XBE_TRACE_FAST") != L"1", env(L"XBE_TRACE_REALTIME") == L"1", stop);
    }
    trace::g_play = false;
    if (sink.video) _pclose(sink.video);
    if (sink.csv) fclose(sink.csv);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char summary[256];
    if (sink.compared)
        snprintf(summary, sizeof(summary), "%llu frames in %.1f s; %llu compared with the recording, %llu differ%s",
                 (unsigned long long)sink.frames, secs, (unsigned long long)sink.compared,
                 (unsigned long long)sink.differ,
                 sink.differ ? (", the first is frame " + std::to_string(sink.first_differ)).c_str() : "");
    else
        snprintf(summary, sizeof(summary), "%llu frames in %.1f s; none compared with the recording%s",
                 (unsigned long long)sink.frames, secs, comparable ? "" : " (other shows than it had)");
    LOGR("trace: %s", summary);
    if (FILE* f = _wfopen((out / L"summary.txt").c_str(), L"w")) {
        fprintf(f, "%s\n", summary);
        fclose(f);
    }
    return sink.differ ? 2 : 0;
}

}  // namespace gpu
