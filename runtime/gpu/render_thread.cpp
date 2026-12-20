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
#include <functional>
#include <iterator>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/app.h"
#include "app/notice.h"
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
    // live: inner falls back to the others when it fails to start or loses the GPU; renderer: the one inner is.
    // The setting itself is read once, at boot: changing it in the overlay applies at the next start (swapping
    // the backend under a running title freezes it, as the new swap chain meets the old one's window).
    // player: a trace's commands run on the caller's thread (PlayTrace), no worker thread
    Threaded(std::unique_ptr<Backend> inner, bool live, app::Renderer renderer, bool player = false)
        : inner_(std::move(inner)), live_(live), renderer_(renderer), ranges_(StateRanges()), player_(player) {
        cur_ = NewBatch();
        if (player_) return;  // a trace's commands, on the caller's thread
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

    bool Init(uint32_t width, uint32_t height) override {
        width_ = width;
        height_ = height;
        if (inner_->Init(width, height)) return true;
        if (!live_) return false;
        LOGE("Renderer: %s could not be started", app::RendererName(renderer_));
        return StartOther(renderer_);
    }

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
        if (presents_) {
            auto g = Clock::now();
            inner_->WaitGpuFrame(presents_ - 1);
            g_gpu_wait_total_ns += Ns(g);
        }
        presents_++;
        last_present_ = id;
        if (!live_) return;
        // no swap on a setting change: the renderer is the boot's, and the overlay's choice applies next start
        if (inner_->Lost()) Recover();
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
        ramp_.assign(ramp, ramp + 768);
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


    // the first renderer in order that starts, skip aside, and none an extension rules out; the settings keep it
    bool StartOther(app::Renderer skip) {
        for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
            if (r == skip || Renderer(r) != r) continue;
            inner_.reset();
            inner_ = CreateRenderer(r);
            if (!inner_->Init(width_, height_)) {
                LOGE("Renderer: %s could not be started", app::RendererName(r));
                continue;
            }
            LOGR("Renderer: %s in place of %s", app::RendererName(r), app::RendererName(skip));
            renderer_ = r;
            app::Get().renderer = r;
            app::Save();
            return true;
        }
        return false;
    }

    // the same renderer again only when none of the others starts
    void Recover() {
        app::Renderer lost = renderer_;
        LOGE("Renderer: %s lost the GPU", app::RendererName(lost));
        Wait(Submit(), WaitFor::Flush, nullptr);
        if (!StartOther(lost)) {
            inner_.reset();
            inner_ = CreateRenderer(lost);
            if (!inner_->Init(width_, height_)) LOGE("Renderer: %s could not be started again", app::RendererName(lost));
        }
        Restarted();
    }

    // the new renderer starts without the old one's targets: nothing it holds is newer than guest memory
    void Restarted() {
        if (!ramp_.empty()) inner_->SetGamma(ramp_.data());
        written_.clear();
    }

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
        g_wait_total_ns[size_t(kind)] += ns;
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
        auto env_on = [](const char* name) {
            char v[8];
            DWORD n = GetEnvironmentVariableA(name, v, sizeof(v));
            return n && n < sizeof(v) && v[0] == '1';
        };
        ring_want_ = app::Get().trace_ring || env_on("XBE_TRACE_RING");
        ring_hash_ = env_on("XBE_TRACE_RING_HASH");
        ring_autosave_ = env_on("XBE_TRACE_RING_AUTOSAVE");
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
            auto run_t = Clock::now();
            uint64_t run_cost = trace::g_cost_ns + trace::g_hash_ns;
            if (tracing) TraceBatch(*b);
            for (size_t i = 0; i < b->cmds.size(); i++) {
                Step(*b, b->cmds[i]);
                if (tracing) trace::Mark(int32_t(i));
                presented = presented || b->cmds[i].op == Op::Present;
            }
            if (tracing) {
                trace::Emit(trace::kEnd, nullptr, 0);
                // the batch's time without the trace's own
                frame_render_ns_ += Ns(run_t) - std::min<uint64_t>(Ns(run_t), trace::g_cost_ns + trace::g_hash_ns - run_cost);
            }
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
        // only a backend that replays frames shows in-between ones (D3D12); the others present the title's frames
        // as they are, or the replay's redraw would land on the next presented frame
        on = on && inner_->Interpolates();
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
                        rec_ = shown_ = held_ = Frame{};
                        leavers_.clear();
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
        bool carried = false;  // paired by the camera's move (Pair): one of the pieces of ground that stay put
        int8_t cut = -1;       // for those: 1 drawn as the frame has it, 0 blended, the same for all (Match)
        uint32_t count = 0;    // its primitives: how much of the frame it is (Match)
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
        bool cut = false;  // the camera cut or turned too far to blend: drawn as it is until the next (Match)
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
        d.count = c.c;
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
        older_ = std::move(before_);
        before_ = std::move(shown_.draws);
        bool first = shown_.at == Clock::time_point{};
        held_ = std::move(shown_);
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
        FitFrame();
        arrivals_.clear();
        pair_best_ = 0;
        std::vector<char> taken(shown_.draws.size());
        Round(&DrawRec::ident, taken);
        Round(&DrawRec::key, taken);
        Round(&DrawRec::loose, taken);
        bool gone = MostlyGone(taken);
        StayPut(taken);
        Arrivals();
        CutTogether();
        if (gone) rec_.cut = true;
        Leavers(taken);
    }

    // Most of the frame before has left the view: drawn by none of this frame's draws, it cannot be drawn between
    // them. A camera that swings from the horizon to straight down in two or three title frames (the replay's
    // cockpit view, a fast look down in flight) leaves the ground the frame before showed behind it, and the frame's
    // own ground, blended back toward the frame before's camera, was mostly out of view or past the far plane: the
    // in-between frames showed the sea under a few tall buildings. 46% of the frame before's primitives went at
    // both such swings in the user's city traces; flying about the city, at most 27% did, short of a turn up into
    // the sky (40%), where the ground left early with a hard edge. Such a frame is drawn as it is (a cut).
    static constexpr double kGone = 0.35;
    bool MostlyGone(const std::vector<char>& taken) const {
        uint64_t all = 0, gone = 0;
        for (size_t i = 0; i < shown_.draws.size(); i++) {
            all += shown_.draws[i].count;
            if (!taken[i]) gone += shown_.draws[i].count;
        }
        return all && double(gone) > kGone * double(all);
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
        // the camera's move, when the group's position is one matrix each (below): the draws it carries exactly pair
        // first
        const size_t mrow = MatrixRow(first);
        bool fit = false;
        if (mrow != kNoRow) {
            LoadMatrices(from, to, mrow);
            // the group's own move or one another group showed, whichever carries the most of it exactly, then
            // changes the distances from the eye the least
            size_t best = 0;
            double best_drift = 0;
            if (FitCamera()) best = Carried(move_, move_right_, &best_drift);
            Mat4 own = move_;
            bool own_right = move_right_;
            for (const auto& [move, right] : moves_) {
                double drift = 0;
                size_t n = Carried(move, right, &drift);
                if (n > best || (n && n == best && drift < best_drift)) {
                    best = n;
                    best_drift = drift;
                    own = move;
                    own_right = right;
                }
            }
            fit = best > 0;
            move_ = own;
            move_right_ = own_right;
            // the frame's camera move when FitFrame has none (StayPut): the one that carried the most
            if (best > pair_best_) {
                pair_best_ = best;
                pair_move_ = own;
                pair_right_ = own_right;
                pair_row_ = mrow;
            }
        }
        pairs_.clear();
        for (size_t j = 0; j < to.size(); j++)
            for (size_t i = 0; i < from.size(); i++) {
                int32_t t = to[j], f = from[i];
                double d = 0, other = 0;
                for (size_t k = 0; k < rows_.size(); k++) {
                    const float *x = Row(rec_.draws[size_t(t)], rows_[k]), *y = Row(shown_.draws[size_t(f)], rows_[k]);
                    bool in_matrix = fit && rows_[k] >= mrow && rows_[k] < mrow + 4;
                    for (int l = 0; l < 4; l++) {
                        if (!use(k, l, x[l]) || !use(k, l, y[l])) continue;
                        double v = double(x[l]) - double(y[l]) - shift_[k * 4 + size_t(l)];
                        d += v * v;
                        if (!in_matrix) other += v * v;
                    }
                }
                if (fit) {
                    double e = Dist2(Moved(mat_from_[i]), mat_to_[j]);
                    // carried exactly: first, the rows outside the matrix (a tile's offset) telling apart draws
                    // with the same matrix
                    if (e <= kFit * kFit * Norm2(mat_to_[j])) {
                        pairs_.push_back({0, e + other, t, f});
                        continue;
                    }
                }
                pairs_.push_back({1, d, t, f});
            }
        std::stable_sort(pairs_.begin(), pairs_.end(),
                         [](const Cand& x, const Cand& y) { return x.tier != y.tier ? x.tier < y.tier : x.d < y.d; });
        for (const Cand& c : pairs_) {
            DrawRec& next = rec_.draws[size_t(c.t)];
            if (next.match >= 0 || taken[size_t(c.f)]) continue;
            if (!Continues(shown_.draws[size_t(c.f)], next)) continue;
            next.match = c.f;
            next.carried = c.tier == 0;
            taken[size_t(c.f)] = 1;
        }
        // to's draws the camera's move carried none of from's onto: pieces come into view (Arrivals)
        if (fit)
            for (int32_t t : to)
                if (rec_.draws[size_t(t)].match < 0) arrivals_.push_back({t, mrow, move_, move_right_});
    }

    // A draw paired by its keys alone, its position jumped, would be drawn where the new frame has it, at the new
    // camera among the others blended back toward the old: the sea under the city (vertex program 1f4485d3, one
    // draw, its matrix jumping as the camera swung) was drawn with the new frame's depths, in front of the ground
    // blocks blended back, and covered half the picture but the tall buildings. Moved back by the frame's camera
    // move instead, as a piece that stays put, it is where the new frame puts it as seen from the old camera, among
    // the rest (Arrivals). One whose own rows moved on steadily is blended as before. So is a draw not paired at all
    // that its group's own fit did not place: the city blocks come into view, drawn at the new camera, stood over
    // the sea in the same way.
    // The frame's camera move is FitFrame's, else the one Pair's groups carried the most draws by: FitFrame weighs
    // groups of up to 256 pairings, and in the city a frame can have none that small (2026-12-20, frames 1101 and
    // 1104 of the user's trace 20261219_001745_ring).
    void StayPut(std::vector<char>& taken) {
        const bool own = frame_fit_;
        if (!own && !pair_best_) return;
        const Mat4& move = own ? frame_move_ : pair_move_;
        const bool right = own ? frame_right_ : pair_right_;
        const size_t row = own ? frame_row_ : pair_row_;
        placed_.assign(rec_.draws.size(), 0);
        for (const Arrival& a : arrivals_) placed_[size_t(a.t)] = 1;
        // One its group's fit placed (Pair) and a later round paired, with a draw it jumps from, goes back to its
        // place: Arrivals passes over a draw paired, and it was drawn as the new frame has it, a hole in the ground
        // beside it (frame 1149 of 20261219_001745_ring).
        for (size_t i = 0; i < rec_.draws.size(); i++) {
            DrawRec& d = rec_.draws[i];
            const bool placed = placed_[i];
            if (d.carried || !d.pos || (!placed && MatrixRow(d) != row)) continue;
            if (d.match >= 0) {
                const DrawRec& from = shown_.draws[size_t(d.match)];
                const DrawRec* older =
                    from.match >= 0 && size_t(from.match) < before_.size() ? &before_[size_t(from.match)] : nullptr;
                if (!Cuts(d, from, older)) continue;
                taken[size_t(d.match)] = 0;  // continued by none: it leaves (Leavers)
                d.match = -1;
            }
            if (!placed) arrivals_.push_back({int32_t(i), row, move, right});
        }
    }

    // Pieces of ground come into view at the new frame: the frame before did not draw them, and they were drawn where
    // the new frame has them at every in-between frame, ahead of the ground about them by the camera's move. A piece
    // that stays put was where the camera's move takes back to: it continues a copy of itself put there, added to the
    // frame before's draws. Those that left the view are not in the new frame's draws and cannot be drawn.
    void Arrivals() {
        for (const Arrival& a : arrivals_) {
            DrawRec& d = rec_.draws[size_t(a.t)];
            if (d.match >= 0) continue;  // paired in a later round
            Mat4 back;
            if (!Invert(a.move, back)) continue;
            Mat4 m = Load(d, a.row);
            Mat4 was = a.right ? Mul(m, back) : Mul(back, m);
            DrawRec copy = d;
            copy.match = -1;
            copy.carried = false;
            for (size_t i = 0; i < 16; i++) copy.vsc[a.row + i / 4][i % 4] = float(was[i]);
            d.match = int32_t(shown_.draws.size());
            d.carried = true;
            shown_.draws.push_back(copy);
        }
    }

    // Pieces of ground leave the view: the frame before drew them and the new frame does not, and an in-between
    // frame, its camera between the two, still shows part of where they were. Nothing drew there, and the clear
    // colour showed in a corner on a fast turn (2026-12-20, frames 1103 and 1104 of the user's trace
    // 20261219_001745_ring, a fifth of the frame before's primitives gone). The sea under the city, drawn again each
    // frame to fit the view and moved back as a piece that stays put (StayPut), covered only the new frame's view, and
    // the in-between one reached past it on the old side (frame 1149, and frame 1657 of 20261219_001234_ring). Each
    // such draw of the frame before, on the camera's matrix row, is drawn again in the in-between frames, moved on by
    // the camera's move as a piece that stays put: from where the frame before had it to where the new frame's camera
    // sees that place (ShowLeavers).
    void Leavers(const std::vector<char>& taken) {
        leavers_.clear();
        const bool own = frame_fit_;
        if (rec_.cut || (!own && !pair_best_)) return;
        for (const DrawRec& d : rec_.draws)
            if (d.carried && d.pos && d.cut == 1) return;  // the ground drawn as the new frame has it
        const Mat4& move = own ? frame_move_ : pair_move_;
        const bool right = own ? frame_right_ : pair_right_;
        leave_row_ = own ? frame_row_ : pair_row_;
        // paired or not: the ground's pieces share the camera's matrix and its keys, and the camera's move pairs one
        // that left with one that came, its mesh another. The one it went on in has its matrix moved on by the
        // camera's move; an aircraft's parts, their meshes new each frame, went on by the aircraft's own.
        meshes_.clear();
        taker_.assign(taken.size(), -1);
        for (size_t j = 0; j < rec_.draws.size(); j++) {
            const DrawRec& d = rec_.draws[j];
            meshes_.insert(d.ident);
            if (d.match >= 0 && size_t(d.match) < taken.size()) taker_[size_t(d.match)] = int32_t(j);
        }
        for (size_t i = 0; i < taken.size(); i++) {
            const DrawRec& a = shown_.draws[i];
            if (!a.pos || MatrixRow(a) != leave_row_) continue;
            Mat4 m = Load(a, leave_row_);
            Mat4 fwd = right ? Mul(m, move) : Mul(move, m);
            if (taken[i] && (taker_[i] < 0 || meshes_.count(a.ident) ||
                             !Near(Load(rec_.draws[size_t(taker_[i])], leave_row_), fwd)))
                continue;
            leavers_.push_back({i, fwd});
        }
        // drawn just before the new frame's first draw on that row, into the targets it draws to
        leave_at_ = kNoRow;
        for (size_t i = 0; i < rec_.draws.size() && leave_at_ == kNoRow; i++)
            if (rec_.draws[i].pos && MatrixRow(rec_.draws[i]) == leave_row_) leave_at_ = i;
        if (leave_at_ == kNoRow) leavers_.clear();
    }

    // the frame before's draws that left (Leavers), at t between where it had them (0) and the camera's move on (1),
    // into the targets the new frame's state at has
    void ShowLeavers(const State& at, float t) {
        State& h = leave_state_;
        h = held_.start;
        size_t di = 0, li = 0;
        inner_->SetReplayExtra(true);
        for (const Cmd& c : held_.cmds) {
            if (li == leavers_.size()) break;
            const uint8_t* data = held_.bytes.data() + c.data;
            if (c.op == Op::State) {
                Apply(h, data, c.size);
                if (c.vs >= 0) h.vs = held_.vs[size_t(c.vs)];
                if (c.ps >= 0) h.ps = held_.ps[size_t(c.ps)];
                continue;
            }
            if (c.op != Op::Draw || di++ != leavers_[li].i) continue;
            const Leaver& l = leavers_[li++];
            const Surface rt = h.rt, zs = h.zs;
            const Viewport vp = h.viewport;
            const uint32_t sc = h.scissor_count;
            const auto scissors = h.scissors;
            const float ox = h.ss_offset_x, oy = h.ss_offset_y, zscale = h.zscale;
            const uint32_t count = h.simple[kMCountEnable >> 2];
            std::array<std::array<float, 4>, 4> rows;
            for (size_t r = 0; r < 4; r++) rows[r] = h.vsc[leave_row_ + r];
            h.rt = at.rt, h.zs = at.zs, h.viewport = at.viewport;
            h.scissor_count = at.scissor_count, h.scissors = at.scissors;
            h.ss_offset_x = at.ss_offset_x, h.ss_offset_y = at.ss_offset_y, h.zscale = at.zscale;
            h.simple[kMCountEnable >> 2] = 0;
            for (size_t i = 0; i < 16; i++) {
                float& v = h.vsc[leave_row_ + i / 4][i % 4];
                v += (float(l.fwd[i]) - v) * t;
            }
            inner_->Draw(h, c.a, c.b, c.c, c.d ? data : nullptr);
            h.rt = rt, h.zs = zs, h.viewport = vp, h.scissor_count = sc, h.scissors = scissors;
            h.ss_offset_x = ox, h.ss_offset_y = oy, h.zscale = zscale;
            h.simple[kMCountEnable >> 2] = count;
            for (size_t r = 0; r < 4; r++) h.vsc[leave_row_ + r] = rows[r];
        }
        inner_->SetReplayExtra(false);
    }

    // A draw's position rows jumped from the frame before (Blend's test for a cut): older is the draw from continued
    static bool Cuts(const DrawRec& d, const DrawRec& from, const DrawRec* older) {
        for (size_t i = 0; i < 192; i++)
            if (uint8_t lanes = (*d.pos)[i];
                lanes && Jumped(older ? older->vsc[i].data() : nullptr, from.vsc[i].data(), d.vsc[i].data(), lanes))
                return true;
        return false;
    }

    // The pieces of ground the camera's move paired are cut or blended all together, as most of them would be. Each
    // decided alone, a fast turn of the camera (the camera look, tens of degrees a frame) jumped some pieces' places
    // on screen by more than half and not their neighbours': those were drawn at the new frame and the others blended
    // back, and the sky showed between them. When most cut, the camera cut or turned too far to blend, and so does
    // the whole frame: the far mountains, drawn by the fixed function, and the pieces paired otherwise decide alone
    // too, and a mountainside blended back beside ground drawn at the new frame.
    void CutTogether() {
        size_t carried = 0, cuts = 0;
        for (const DrawRec& d : rec_.draws) {
            if (!d.carried || !d.pos) continue;
            const DrawRec& from = shown_.draws[size_t(d.match)];
            const DrawRec* older =
                from.match >= 0 && size_t(from.match) < before_.size() ? &before_[size_t(from.match)] : nullptr;
            carried++;
            cuts += Cuts(d, from, older);
        }
        if (!carried) return;
        int8_t cut = cuts * 2 > carried ? 1 : 0;
        for (DrawRec& d : rec_.draws)
            if (d.carried && d.pos) d.cut = cut;
        rec_.cut = cut == 1;
    }

    // A program whose position is one matrix of four whole constant rows: the object's place and the camera's,
    // multiplied together by the title, one per draw. Ground that stays put is drawn again with the same object places
    // and the camera's move: each draw's new matrix is its old one times one matrix for the whole group. Taking out the
    // median's move only allows for the camera sliding. When it turns, each piece's place on screen moves by its own
    // distance and direction, by more than the spacing of the pieces (the ground's pieces sit thousands apart): on a
    // fast camera turn the pieces paired with their neighbours and were drawn from a neighbour's place, and a piece
    // the title had turned 90 degrees, paired with one it had not, jumped and was drawn alone at the new frame. A dark
    // band of sky showed along the piece's edges in the in-between frames.
    static constexpr size_t kNoRow = ~size_t(0);
    static constexpr double kFit = 1e-3;  // carried exactly: within 0.1% of the matrix; the next piece is 10% off
    static constexpr size_t kFitSeeds = 4;   // to's draws tried as the one that tells the camera's move
    static constexpr size_t kFitCheck = 8;   // to's draws it is checked against
    static constexpr size_t kFitMost = 256;  // the most pairs of a group the camera's move is looked for in
    static constexpr size_t kFrameMoves = 16;  // the most groups' moves kept for the frame
    using Mat4 = std::array<double, 16>;
    struct Cand {
        int tier;  // 0: carried exactly by the camera's move, paired before the others
        double d;
        int32_t t, f;
    };

    // the first of the only run of exactly four whole rows the position reads, or kNoRow
    static size_t MatrixRow(const DrawRec& d) {
        if (!d.prog || !d.pos) return kNoRow;
        size_t found = kNoRow;
        for (size_t r = 0; r < 192;) {
            if ((*d.pos)[r] != 0xF) {
                r++;
                continue;
            }
            size_t end = r;
            while (end < 192 && (*d.pos)[end] == 0xF) end++;
            if (end - r == 4) {
                if (found != kNoRow) return kNoRow;  // two matrices: no one camera move to find
                found = r;
            }
            r = end;
        }
        return found;
    }
    static Mat4 Load(const DrawRec& d, size_t r) {
        Mat4 m;
        for (size_t i = 0; i < 16; i++) m[i] = d.vsc[r + i / 4][i % 4];
        return m;
    }
    // b is a within kFit of its largest element
    static bool Near(const Mat4& a, const Mat4& b) {
        double big = 0, off = 0;
        for (size_t i = 0; i < 16; i++) {
            big = std::max(big, std::abs(b[i]));
            off = std::max(off, std::abs(a[i] - b[i]));
        }
        return off <= kFit * big;
    }

    static Mat4 Mul(const Mat4& a, const Mat4& b) {
        Mat4 m{};
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 4; j++) m[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
        return m;
    }
    static bool Invert(Mat4 a, Mat4& inv) {
        inv = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        for (int c = 0; c < 4; c++) {
            int p = c;
            for (int r = c + 1; r < 4; r++)
                if (std::fabs(a[r * 4 + c]) > std::fabs(a[p * 4 + c])) p = r;
            if (!std::isfinite(a[p * 4 + c]) || std::fabs(a[p * 4 + c]) < 1e-12) return false;
            for (int j = 0; j < 4; j++) {
                std::swap(a[c * 4 + j], a[p * 4 + j]);
                std::swap(inv[c * 4 + j], inv[p * 4 + j]);
            }
            double s = 1.0 / a[c * 4 + c];
            for (int j = 0; j < 4; j++) {
                a[c * 4 + j] *= s;
                inv[c * 4 + j] *= s;
            }
            for (int r = 0; r < 4; r++) {
                if (r == c) continue;
                double f = a[r * 4 + c];
                for (int j = 0; j < 4; j++) {
                    a[r * 4 + j] -= f * a[c * 4 + j];
                    inv[r * 4 + j] -= f * inv[c * 4 + j];
                }
            }
        }
        return true;
    }
    static double Dist2(const Mat4& a, const Mat4& b) {
        double d = 0;
        for (size_t i = 0; i < 16; i++) d += (a[i] - b[i]) * (a[i] - b[i]);
        return d;
    }
    static double Norm2(const Mat4& a) {
        double d = 0;
        for (double v : a) d += v * v;
        return d;
    }
    // How far a matrix's object is from the eye: its place on screen (the last row: x, y and w, the depth) over the
    // length of the same lane in the rows of its axes (the projection's scale). A turn of the camera keeps it.
    static double EyeDistance(const Mat4& m) {
        double s = 0;
        for (int l : {0, 1, 3}) {
            double n = std::sqrt(m[l] * m[l] + m[4 + l] * m[4 + l] + m[8 + l] * m[8 + l]);
            if (!(n > 0)) return 0;
            s += (m[12 + l] / n) * (m[12 + l] / n);
        }
        return std::sqrt(s);
    }
    // a matrix of the frame before, moved by the camera's move found: the move after it (the object's place first, as
    // these matrices are kept, rows the input's axes) or before it
    Mat4 Moved(const Mat4& m) const { return move_right_ ? Mul(m, move_) : Mul(move_, m); }

    // the matrices of a group's draws, and how far each of from's objects is from the eye
    void LoadMatrices(const std::vector<int32_t>& from, const std::vector<int32_t>& to, size_t mrow) {
        mat_from_.resize(from.size());
        inv_ok_.resize(from.size());
        inv_from_.resize(from.size());
        eye_from_.resize(from.size());
        mat_to_.resize(to.size());
        for (size_t i = 0; i < from.size(); i++) {
            mat_from_[i] = Load(shown_.draws[size_t(from[i])], mrow);
            inv_ok_[i] = Invert(mat_from_[i], inv_from_[i]);
            eye_from_[i] = EyeDistance(mat_from_[i]);
        }
        for (size_t j = 0; j < to.size(); j++) mat_to_[j] = Load(rec_.draws[size_t(to[j])], mrow);
    }
    bool Carries(const Mat4& move, bool right, const Mat4& f, const Mat4& t) const {
        return Dist2(right ? Mul(f, move) : Mul(move, f), t) <= kFit * kFit * Norm2(t);
    }
    // to's draws a move carries exactly onto one of from's (the matrices loaded), and the change in their distance
    // from the eye
    size_t Carried(const Mat4& move, bool right, double* drift = nullptr) const {
        size_t n = 0;
        for (const Mat4& t : mat_to_)
            for (size_t f = 0; f < mat_from_.size(); f++)
                if (Carries(move, right, mat_from_[f], t)) {
                    n++;
                    if (drift) *drift += std::fabs(EyeDistance(t) - eye_from_[f]);
                    break;
                }
        return n;
    }

    // The camera's move in a group (the matrices loaded): from a few of to's draws against each of from's, the move
    // that carries the most of to's checked draws exactly onto one of from's. Found when it carries two or more, and
    // half of those checked. Pieces of ground alike and evenly spaced are carried as well by the move one piece over,
    // as far as their matrices tell: the move that keeps each piece's distance from the eye (which the camera's turn
    // does not change, and its travel changes a little) is the camera's. A piece moved by the spacing changes it by
    // thousands.
    bool FitCamera() {
        const size_t nf = mat_from_.size(), nt = mat_to_.size();
        if (nf < 2 || nt < 2 || nf * nt > kFitMost) return false;
        const size_t seeds = std::min(nt, kFitSeeds), checks = std::min(nt, kFitCheck);
        size_t best = 0;
        double best_drift = 0;  // the change in distance from the eye over the draws carried
        for (size_t s = 0; s < seeds; s++) {
            const Mat4& seed = mat_to_[s * nt / seeds];
            for (size_t i = 0; i < nf; i++) {
                if (!inv_ok_[i]) continue;
                for (bool right : {true, false}) {
                    Mat4 move = right ? Mul(inv_from_[i], seed) : Mul(seed, inv_from_[i]);
                    size_t carried = 0;
                    double drift = 0;
                    for (size_t c = 0; c < checks; c++) {
                        const Mat4& m = mat_to_[c * nt / checks];
                        for (size_t f = 0; f < nf; f++)
                            if (Carries(move, right, mat_from_[f], m)) {
                                carried++;
                                drift += std::fabs(EyeDistance(m) - eye_from_[f]);
                                break;
                            }
                    }
                    if (carried > best || (carried && carried == best && drift < best_drift)) {
                        best = carried;
                        best_drift = drift;
                        move_ = move;
                        move_right_ = right;
                    }
                }
            }
        }
        return best >= 2 && best * 2 >= checks;
    }

    // The camera's moves in the frame, for the groups that cannot show it: the ground's pieces come in groups of a
    // few, and one piece gone and another come leave a small group one exact pair, which tells nothing alone. Groups
    // drawn through the same camera have the same move, those with another depth range or projection (two layers of
    // ground in this title) their own: each group's that it shows (all the frame's draws grouped by their loose key)
    // is kept, and Pair weighs them.
    void FitFrame() {
        for (auto& [k, g] : groups_) {
            g.first.clear();
            g.second.clear();
        }
        for (size_t i = 0; i < shown_.draws.size(); i++) groups_[shown_.draws[i].loose].first.push_back(int32_t(i));
        for (size_t i = 0; i < rec_.draws.size(); i++) groups_[rec_.draws[i].loose].second.push_back(int32_t(i));
        moves_.clear();
        frame_fit_ = false;
        size_t most = 0;
        for (auto& [k, g] : groups_) {
            if (g.first.empty() || g.second.empty() || moves_.size() >= kFrameMoves) continue;
            size_t mrow = MatrixRow(shown_.draws[size_t(g.first[0])]);
            if (mrow == kNoRow) continue;
            LoadMatrices(g.first, g.second, mrow);
            if (!FitCamera()) continue;
            moves_.push_back({move_, move_right_});
            // the frame's camera move (StayPut): the largest group's
            if (size_t n = g.first.size() + g.second.size(); n > most) {
                most = n;
                frame_fit_ = true;
                frame_move_ = move_;
                frame_right_ = move_right_;
                frame_row_ = mrow;
            }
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
            if (d.cut == 1) return false;
            if (d.cut != 0)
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
        uint32_t console = app::ConsoleRefresh(), monitor = app::MonitorRefresh(), cap = app::Get().interp_fps_cap;
        auto refresh = nanoseconds(1000000000ull / (monitor ? monitor : 60));
        // interp_fps_cap: unlimited shows as often as the title's frames leave time for, vsync and ShowBehind
        // holding them to what the display and the GPU take
        auto period = cap == app::kFpsCapRefresh ? refresh : cap ? nanoseconds(1000000000ull / cap) : nanoseconds(0);
        auto now = Clock::now();
        next_show_ = std::max(next_show_ + period, now);
        // a refresh without a new frame, rather than a backlog the title's frames wait behind
        if (inner_->ShowBehind()) {
            // Unlimited, there is no refresh to skip: the GPU still has the frame two back, so look again shortly.
            // Looking at once spun a core, millions of times a second, and filled a trace with skips.
            if (period == nanoseconds(0)) {
                next_show_ = now + kBehindRetry;
                return;
            }
            StatsNow(now).skipped++;
            if (trace::Recording()) {
                uint64_t ns = Ns(trace_t0_);
                trace::Emit(trace::kSkip, &ns, 8);
                if (skip_streak_++ == 0) TraceMark(trace::kMarkSkip, 0, now);
            }
            return;
        }
        skip_streak_ = 0;
        float t = std::clamp(duration<float>(now - shown_.at).count() * float(console), 0.0f, 1.0f);
        ShowAt(t);
        Stats& st = StatsNow(now);
        double ms = duration<double, std::milli>(Clock::now() - now).count();
        st.show_ms += ms;
        st.show_ms_max = std::max(st.show_ms_max, ms);
        if (trace::Recording()) {
            trace::Mark(-1);
            uint64_t ns = Ns(trace_t0_);
            trace::Emit(trace::kShow, {{&t, 4}, {&ns, 8}});
            trace::Perf p;
            p.ns = ns;
            p.what = trace::kInBetween;
            p.index = inner_->FramesShown() - 1 - trace_shown0_;
            p.present_ms = inner_->LastSwapMs();
            p.render_ms = std::max(0.0f, float(ms) - p.present_ms);
            p.t = t;
            trace::Emit(trace::kPerf, &p, sizeof(p));
            if (last_show_ != Clock::time_point{} && now - last_show_ > 2 * std::max(period, refresh))
                TraceMark(trace::kMarkShowGap, float(duration<double, std::milli>(now - last_show_).count()), now);
            last_show_ = now;
            TraceGpu();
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
                    if (di == leave_at_ && !leavers_.empty() && t < 1.0f && !shown_.cut) ShowLeavers(s, t);
                    const DrawRec& d = shown_.draws[di++];
                    s.simple[kMCountEnable >> 2] = 0;
                    const uint8_t* indices = c.d ? data : nullptr;
                    stats_now_.draws++;
                    if (d.match >= 0) stats_now_.paired++;
                    if (d.match >= 0 && t < 1.0f && !shown_.cut) {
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
        bool ring_toggle = trace::g_ring_toggle.exchange(false), save = trace::g_ring_save.exchange(false);
        auto now = Clock::now();
        if (ring_toggle) {
            ring_want_ = !ring_want_;
            if (ring_want_ && trace::Recording() && !trace_ring_) LOGR("trace: the rolling buffer starts once F4's recording ends");
        }
        if (trace::Recording()) {
            TraceFrame(now);
            TracePace(false);
            TraceCost(now);
        }
        // F4's recording
        if (trace::Recording() && !trace_ring_) {
            if (save) {
                LOGR("trace: F7 saves the rolling buffer, which is off while F4 records");
                app::Notify(app::NoticeKind::Failed, "F7: the rolling buffer is off while F4 records");
            }
            const char* why = toggle ? nullptr
                              : now - trace_t0_ > std::chrono::seconds(kTraceSeconds) ? "30 s"
                              : trace::Written() > kTraceBytes                        ? "the size cap"
                              : app::Get().render_percent != trace_percent_          ? "a render scale change"
                                                                                       : "";
            if (!why || *why) StopTrace(why);
            return;
        }
        // the rolling buffer: let go for F4, when turned off, or when the render scale changes (playback can't follow)
        if (trace_ring_) {
            const char* why = toggle                                           ? "F4"
                              : !ring_want_                                    ? ""
                              : app::Get().render_percent != trace_percent_ ? "a render scale change"
                                                                               : nullptr;
            if (why) StopTrace(*why ? why : nullptr);
        }
        if (toggle) {
            StartTrace(false);
            return;
        }
        if (!trace::Recording()) {
            if (ring_want_) StartTrace(true);
            else if (save) {
                LOGR("trace: F7 saves the rolling buffer, which is off: Ctrl+F7 turns it on");
                app::Notify(app::NoticeKind::Failed, "F7: the rolling buffer is off (Ctrl+F7 turns it on)");
            }
            return;
        }
        if (save) {
            TraceMark(trace::kMarkUser, 0, now);
            if (save_at_ == Clock::time_point{}) save_at_ = now + std::chrono::seconds(2);
            LOGR("trace: F7, the rolling buffer is saved in 2 s");
            app::Notify(app::NoticeKind::Info, "F7: saving the rolling buffer in 2 s...");
        }
        trace::Mark(-1);
        if (save_at_ != Clock::time_point{} && now >= save_at_) {
            trace::SaveRing(app::ExeDir() / "recordings" / TraceName("_ring"), Ns(trace_t0_));
            TraceSnapshot();
            seg_t_ = now;
            save_at_ = {};
        } else if (now - seg_t_ >= std::chrono::seconds(1)) {
            trace::Segment(Ns(trace_t0_));
            TraceSnapshot();
            seg_t_ = now;
        }
    }

    // a title frame's times, and a mark when it came late
    void TraceFrame(Clock::time_point now) {
        trace::Perf p;
        p.ns = Ns(trace_t0_);
        p.what = trace::kTitleFrame;
        // shown at once without interpolation; with it, in-between frames show it
        p.index = interpolate_ ? ~0ull : inner_->FramesShown() - 1 - trace_shown0_;
        p.render_ms = float(frame_render_ns_ / 1e6);
        frame_render_ns_ = 0;
        p.present_ms = interpolate_ ? 0.0f : inner_->LastSwapMs();
        for (size_t k = 0; k < 6; k++) {
            uint64_t v = g_wait_total_ns[k].load();
            p.wait_ms[k] = float((v - wait_base_[k]) / 1e6);
            wait_base_[k] = v;
        }
        trace::Emit(trace::kPerf, &p, sizeof(p));
        auto period = std::chrono::nanoseconds(1000000000ull / std::max(app::ConsoleRefresh(), 1u));
        if (last_title_ != Clock::time_point{} && now - last_title_ > period * 3 / 2)
            TraceMark(trace::kMarkTitleGap,
                      float(std::chrono::duration<double, std::milli>(now - last_title_).count()), now);
        last_title_ = now;
        TraceGpu();
    }

    // the GPU times the backend has, by frame shown since the recording started
    void TraceGpu() {
        gpu_times_.clear();
        inner_->TakeGpuTimes(gpu_times_);
        for (const auto& g : gpu_times_) {
            if (g.frame < trace_shown0_) continue;
            trace::GpuTime r;
            r.index = g.frame - trace_shown0_;
            r.ms = g.ms;
            trace::Emit(trace::kGpu, &r, sizeof(r));
        }
    }

    // a bookmark; a hitch saves the rolling buffer 5 s on with XBE_TRACE_RING_AUTOSAVE=1, at most every 30 s
    void TraceMark(trace::MarkWhy why, float value, Clock::time_point now) {
        trace::Bookmark m;
        m.ns = Ns(trace_t0_);
        m.why = why;
        m.value = value;
        trace::Emit(trace::kMark, &m, sizeof(m));
        if (why == trace::kMarkUser || !trace_ring_ || !ring_autosave_ || save_at_ != Clock::time_point{}) return;
        if (last_autosave_ != Clock::time_point{} && now - last_autosave_ < std::chrono::seconds(30)) return;
        last_autosave_ = now;
        save_at_ = now + std::chrono::seconds(5);
        LOGR("trace: a hitch (%s, %.1f ms), the rolling buffer is saved in 5 s",
             why == trace::kMarkSkip ? "a refresh skipped" : why == trace::kMarkTitleGap ? "title frame gap" : "show gap",
             value);
    }

    // what recording costs the render thread, logged every 10 s
    void TraceCost(Clock::time_point now) {
        cost_frames_++;
        double secs = std::chrono::duration<double>(now - cost_window_).count();
        if (secs < 10) return;
        uint64_t bytes = trace::Written();
        char held[96] = "";
        if (trace_ring_) {
            trace::RingStats r = trace::RingNow();
            snprintf(held, sizeof(held), "; holding %.1f s in %.0f MB", r.seconds, double(r.bytes) / 1048576.0);
        }
        LOGR("trace: the last %.0f s, %.2f ms a title frame in trace code, %.2f ms hashing shown frames, %.1f MB/s%s",
             secs, (trace::g_cost_ns - cost_base_) / 1e6 / cost_frames_,
             (trace::g_hash_ns - hash_base_) / 1e6 / cost_frames_, double(bytes - bytes_base_) / 1048576.0 / secs, held);
        TraceCostBase(now);
    }
    void TraceCostBase(Clock::time_point now) {
        cost_window_ = now;
        cost_frames_ = 0;
        cost_base_ = trace::g_cost_ns;
        hash_base_ = trace::g_hash_ns;
        bytes_base_ = trace::Written();
    }

    static std::string TraceName(const char* suffix) {
        SYSTEMTIME tm;
        GetLocalTime(&tm);
        char name[48];
        snprintf(name, sizeof(name), "%04u%02u%02u_%02u%02u%02u%s.xtrc", tm.wYear, tm.wMonth, tm.wDay, tm.wHour,
                 tm.wMinute, tm.wSecond, suffix);
        return name;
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
            rec_ = shown_ = held_ = Frame{};
            leavers_.clear();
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

    // F4's recording (ring false) or the rolling buffer
    void StartTrace(bool ring) {
        if (!ring) {
            // nothing kept from before: playback starts from the same nothing
            inner_->TraceReset();
            rec_ = shown_ = held_ = Frame{};
            leavers_.clear();
            before_.clear();
            older_.clear();
            drawn_.clear();
            groups_.clear();
        }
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
        bool ok = false;
        if (ring) {
            uint64_t mb = 1024;
            char v[32];
            if (DWORD n = GetEnvironmentVariableA("XBE_TRACE_RING_MB", v, sizeof(v)); n && n < sizeof(v))
                mb = std::max<uint64_t>(std::strtoull(v, nullptr, 10), 64);
            ok = trace::StartRing(h, kTraceSeconds, mb << 20);
        } else {
            ok = trace::Start(app::ExeDir() / "recordings" / TraceName(""), h);
        }
        if (!ok) return;
        trace_ring_ = ring;
        trace_ids_.clear();
        trace_keep_.clear();
        trace_t0_ = seg_t_ = Clock::now();
        save_at_ = last_title_ = last_show_ = {};
        skip_streak_ = 0;
        frame_render_ns_ = 0;
        for (size_t k = 0; k < 6; k++) wait_base_[k] = g_wait_total_ns[k].load();
        trace_shown0_ = inner_->FramesShown();
        inner_->SetGpuTiming(true);
        gpu_times_.clear();
        inner_->TakeGpuTimes(gpu_times_);  // from before: not this recording's
        TraceCostBase(trace_t0_);
        TraceSnapshot();
        // guest memory as it is: physical memory and the header ring, which the state's headers point into
        trace::NoteRead(mem::kContiguousBase, mem::kPhysicalSize);
        trace::NoteRead(ring_, kHeaderRing);
        trace::Mark(-1);
        // the shown frames' hashes cost the most of a recording: the rolling buffer leaves them out
        if (!ring || ring_hash_) {
            hashes_.base = trace_shown0_;
            inner_->SetFrameSink(&hashes_);
        }
        if (!ring) LOGR("trace: F4 again stops it, or %u s", kTraceSeconds);
    }

    // where playback can start: the counters, the render state, gamma and the interpolation switch
    void TraceSnapshot() {
        uint64_t c[4] = {};
        inner_->TraceCounters(c, false);
        trace::Seg sg;
        sg.ns = Ns(trace_t0_);
        sg.presents = c[0];
        sg.frame = c[1];
        sg.shown = inner_->FramesShown() - trace_shown0_;
        sg.interp = interpolate_;
        trace::Emit(trace::kSeg, &sg, sizeof(sg));
        uint32_t ids[2] = {TraceVs(state_.vs), TracePs(state_.ps)};
        const uint8_t* st = reinterpret_cast<const uint8_t*>(&state_);
        size_t vs_at = At(state_, &state_.vs), vsc_at = At(state_, &state_.vsc);
        trace::Emit(trace::kState, {{ids, sizeof(ids)}, {st, vs_at}, {st + vsc_at, sizeof(State) - vsc_at}});
        if (have_gamma_) trace::Emit(trace::kGamma, gamma_, sizeof(gamma_));
        uint8_t on = interpolate_;
        trace::Emit(trace::kInterp, &on, 1);
        TracePace(true);
    }

    // what paces the frames shown (playback's late frames and video rate go by it): with a snapshot, and when the
    // settings or the monitor change
    void TracePace(bool always) {
        const app::Settings& s = app::Get();
        trace::Pace p;
        p.interp_cap = s.interp_fps_cap;
        p.fps_cap = s.fps_cap;
        p.monitor_hz = app::MonitorRefresh();
        p.console_hz = app::ConsoleRefresh();
        p.vsync = s.vsync;
        p.interp = interpolate_;
        if (!always && p.interp_cap == pace_.interp_cap && p.fps_cap == pace_.fps_cap &&
            p.monitor_hz == pace_.monitor_hz && p.console_hz == pace_.console_hz && p.vsync == pace_.vsync &&
            p.interp == pace_.interp)
            return;
        p.ns = Ns(trace_t0_);
        pace_ = p;
        trace::Emit(trace::kPace, &p, sizeof(p));
    }

    void StopTrace(const char* why) {
        inner_->SetFrameSink(nullptr);
        inner_->SetGpuTiming(false);
        if (why) LOGR("trace: %s at %s", trace_ring_ ? "rolling buffer let go" : "stopped", why);
        trace::Stop();
        trace_ring_ = false;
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
        uint64_t base = 0;  // FramesShown as the recording started
        void Shown(uint64_t index, const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) override {
            if (index < base) return;
            uint64_t v[2];
            {
                trace::CostScope cost(trace::g_hash_ns);
                v[0] = index - base;
                v[1] = trace::FrameHash(px, w, h, pitch);
            }
            trace::Emit(trace::kHash, v, sizeof(v));
        }
    };

public:
    struct PlayInfo {
        uint64_t unshown = 0;            // in-between frames the recording showed that playback could not yet
        std::vector<GpuTime> gpu;        // playback's own GPU time by frame shown
    };
    // playback: the trace's records in order, on this thread; shows at the recorded t, or at each of ts after each
    // title frame
    int Play(trace::Reader& rd, FrameSink& sink, int interp, const std::vector<float>& ts, bool sync, bool realtime,
             bool& stop, PlayInfo& info) {
        std::unordered_map<uint32_t, std::shared_ptr<VertexShader>> vss;
        std::unordered_map<uint32_t, std::shared_ptr<PixelShader>> pss;
        inner_->SetFrameSink(&sink);
        inner_->SetGpuTiming(true);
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
                case trace::kMem:
                case trace::kWrote: trace::ApplyMem(p, body.size()); break;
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
                    inner_->TakeGpuTimes(info.gpu);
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
                    if (ts.empty() && interpolate_) {
                        if (shown_.at != Clock::time_point{}) ShowAt(t);
                        else info.unshown++;  // a saved rolling buffer: no title frame kept yet
                    }
                    trace::ClearOracles();
                    inner_->TakeGpuTimes(info.gpu);
                    break;
                }
                default: break;  // kHash, kSeg, kPerf, kSkip, kGpu, kMark: the caller's
            }
        }
        inner_->DrainFrames();
        inner_->TakeGpuTimes(info.gpu);
        inner_->SetFrameSink(nullptr);
        inner_->SetGpuTiming(false);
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
    bool trace_ring_ = false;     // the recording running is the rolling buffer
    bool ring_want_ = false;      // the rolling buffer should run (trace_ring, XBE_TRACE_RING, Ctrl+F7)
    bool ring_hash_ = false;      // XBE_TRACE_RING_HASH=1: the rolling buffer hashes shown frames too
    bool ring_autosave_ = false;  // XBE_TRACE_RING_AUTOSAVE=1
    uint64_t trace_shown0_ = 0;   // FramesShown as the recording started
    Clock::time_point seg_t_{}, save_at_{}, last_autosave_{}, last_title_{}, last_show_{}, cost_window_{};
    uint64_t wait_base_[6] = {};
    uint64_t frame_render_ns_ = 0;  // running the title's batches since its last frame
    uint32_t skip_streak_ = 0;
    uint64_t cost_base_ = 0, hash_base_ = 0, bytes_base_ = 0;
    uint32_t cost_frames_ = 0;
    std::vector<GpuTime> gpu_times_;

    std::unique_ptr<Backend> inner_;
    bool live_;
    app::Renderer renderer_;
    uint32_t width_ = 0, height_ = 0;  // the guest size Init had, for a renderer swapped in
    std::vector<Range> ranges_;

    // the title's thread
    struct HeaderCopy {
        uint32_t at = 0;
        uint64_t made = 0;  // ring_pos_ after it was written
        uint8_t bytes[kHeaderBytes];
    };
    std::unordered_map<uint32_t, HeaderCopy> headers_;
    std::vector<uint8_t> ramp_;  // the game's last gamma ramp, given again to a swapped in renderer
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
    Frame held_;                   // the frame before shown_, its commands for Leavers (its draws are before_)
    struct Leaver {
        size_t i;  // held_'s draw
        Mat4 fwd;  // its matrix row moved on by the camera's move
    };
    std::vector<Leaver> leavers_;
    std::unordered_set<uint64_t> meshes_;  // Leavers': the new frame's draws by ident
    std::vector<int32_t> taker_;           // Leavers': the new frame's draw each of the frame before's went on in
    size_t leave_row_ = 0, leave_at_ = 0;  // the camera's matrix row; shown_'s draw they are drawn before
    State replay_, leave_state_;
    Clock::time_point next_show_{};
    trace::Pace pace_;  // the last recorded
    // unlimited in-between frames: how soon a show the GPU is behind for is tried again
    static constexpr std::chrono::microseconds kBehindRetry{500};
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
    std::vector<Cand> pairs_;
    std::vector<Mat4> mat_from_, inv_from_, mat_to_;  // FitCamera's
    std::vector<double> eye_from_;
    std::vector<char> inv_ok_;
    Mat4 move_{};
    bool move_right_ = true;
    std::vector<std::pair<Mat4, bool>> moves_;  // FitFrame's
    struct Arrival {
        int32_t t;
        size_t row;
        Mat4 move;
        bool right;
    };
    std::vector<Arrival> arrivals_;  // Pair's, for Arrivals
    bool frame_fit_ = false;  // FitFrame's: the move of its largest group that fits, for StayPut
    size_t pair_best_ = 0;    // Pair's: the move that carried the most draws, and how many, for StayPut
    Mat4 pair_move_{};
    bool pair_right_ = true;
    size_t pair_row_ = 0;
    std::vector<char> placed_;  // StayPut's: the draws Arrivals has already
    Mat4 frame_move_{};
    bool frame_right_ = true;
    size_t frame_row_ = 0;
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

// playback's frames: hashed, scored for flicker, and sent to ffmpeg for a lossless video when it is on the path
struct PlaySink final : Backend::FrameSink {
    struct Row {
        uint64_t hash = 0;
        float flicker = -1;  // per mille of the picture flickering, -1 for none (the first and last frames)
        bool seen = false;
    };
    std::vector<Row> rows;  // by frame shown in playback
    FILE* video = nullptr;
    std::wstring video_cmd;
    uint64_t frames = 0;
    // flicker: the last three frames' luminance at a quarter of the size
    static constexpr int kFlickerLevel = 12;  // in 0..255 luminance, as heat.py had it
    uint32_t lw = 0, lh = 0;
    std::vector<uint8_t> luma[3], mask;
    uint64_t luma_index[3] = {~0ull, ~0ull, ~0ull};
    // XBE_TRACE_HEAT=n[,m...]: those frames at half size, beside them the same with flickering pixels in magenta
    std::unordered_set<uint64_t> heat;
    std::filesystem::path heat_dir;
    uint32_t hw = 0, hh = 0;
    std::vector<uint8_t> half[2];

    void Shown(uint64_t index, const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) override {
        frames++;
        if (rows.size() <= index) rows.resize(index + 1);
        rows[index].hash = trace::FrameHash(px, w, h, pitch);
        rows[index].seen = true;
        Score(index, px, w, h, pitch);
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

    // The frame before this one: its pixels that differ from both neighbours by more than the neighbours differ from
    // each other. Steady motion and cuts score little; a pixel that flashes for one frame scores.
    void Score(uint64_t index, const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) {
        if (w / 4 != lw || h / 4 != lh) {
            lw = w / 4, lh = h / 4;
            for (auto& i : luma_index) i = ~0ull;
        }
        auto& l = luma[index % 3];
        l.resize(size_t(lw) * lh);
        for (uint32_t y = 0; y < lh; y++)
            for (uint32_t x = 0; x < lw; x++) {
                uint32_t sum = 0;  // four pixels of the 4x4 block
                for (uint32_t dy = 0; dy < 4; dy += 2) {
                    const uint8_t* p = px + size_t(y * 4 + dy) * pitch + size_t(x) * 16;
                    for (int dx = 0; dx < 2; dx++, p += 8) sum += (p[2] * 77u + p[1] * 150u + p[0] * 29u) >> 8;
                }
                l[size_t(y) * lw + x] = uint8_t(sum / 4);
            }
        luma_index[index % 3] = index;
        if (!heat.empty()) {
            hw = w / 2, hh = h / 2;
            auto& hf = half[index % 2];
            hf.resize(size_t(hw) * hh * 4);
            for (uint32_t y = 0; y < hh; y++)
                for (uint32_t x = 0; x < hw; x++)
                    std::memcpy(&hf[(size_t(y) * hw + x) * 4], px + size_t(y * 2) * pitch + size_t(x) * 8, 4);
        }
        if (index < 2 || luma_index[(index - 2) % 3] != index - 2 || luma_index[(index - 1) % 3] != index - 1) return;
        const uint8_t* a = luma[(index - 2) % 3].data();
        const uint8_t* m = luma[(index - 1) % 3].data();
        const uint8_t* b = l.data();
        size_t n = size_t(lw) * lh, count = 0;
        mask.assign(n, 0);
        for (size_t i = 0; i < n; i++) {
            int ma = std::abs(m[i] - a[i]), mb = std::abs(m[i] - b[i]), ab = std::abs(b[i] - a[i]);
            if (std::min(ma, mb) - ab > kFlickerLevel) mask[i] = 1, count++;
        }
        float score = n ? float(count * 1000.0 / double(n)) : 0.0f;
        rows[index - 1].flicker = score;
        if (!heat.count(index - 1)) return;
        const auto& hf = half[(index - 1) % 2];
        std::vector<uint8_t> img(size_t(hw) * 2 * hh * 4);
        for (uint32_t y = 0; y < hh; y++) {
            uint8_t* row = &img[size_t(y) * hw * 2 * 4];
            std::memcpy(row, &hf[size_t(y) * hw * 4], size_t(hw) * 4);
            std::memcpy(row + size_t(hw) * 4, &hf[size_t(y) * hw * 4], size_t(hw) * 4);
            for (uint32_t x = 0; x < hw; x++) {
                uint32_t qx = x / 2, qy = y / 2;
                if (qx < lw && qy < lh && mask[size_t(qy) * lw + qx]) {
                    uint8_t* p = row + (size_t(hw) + x) * 4;
                    p[0] = 255, p[1] = 0, p[2] = 255;
                }
            }
        }
        wchar_t name[48];
        swprintf(name, 48, L"heat_frame_%llu.bmp", (unsigned long long)(index - 1));
        trace::SaveBmp(heat_dir / name, img.data(), hw * 2, hh);
    }
};

// the recording's own records: shown frames' hashes, times, GPU times, skipped refreshes and marks
struct Recorded {
    std::unordered_map<uint64_t, uint64_t> hashes;  // by frame shown
    std::vector<trace::Perf> perf;
    std::unordered_map<uint64_t, float> gpu;
    std::vector<uint64_t> skips;
    std::vector<trace::Bookmark> marks;
    // what paced the frames, by time; a trace from before kPace gets one from its header
    std::vector<trace::Pace> paces;
    bool paces_recorded = false;
    int64_t first_shown = -1;  // the first segment's frames shown before it
    uint64_t first_ns = 0;
};

// the frames a second a recording's frames were paced to: the title's (k 0) or those between (k 1); 0 unpaced
double PacedHz(const trace::Pace& p, int k) {
    double refresh = p.monitor_hz ? p.monitor_hz : 60;
    uint32_t cap = k ? p.interp_cap : p.interp ? app::kFpsCapConsole : p.fps_cap;
    if (!k && cap == app::kFpsCapConsole) return p.console_hz ? p.console_hz : 60;
    if (cap == app::kFpsCapRefresh) return refresh;
    if (!cap) return p.vsync ? refresh : 0;  // unlimited: vsync holds it to the refresh
    return p.vsync ? std::min<double>(cap, refresh) : cap;
}

std::string PaceText(const trace::Pace& p) {
    auto rate = [](double hz) { return hz > 0 ? std::to_string(std::lround(hz)) + " a second" : std::string("unpaced"); };
    char b[256];
    if (p.interp)
        snprintf(b, sizeof(b), "title frames %s, in-between frames %s (interp_fps_cap %u), vsync %s, monitor %u Hz",
                 rate(PacedHz(p, 0)).c_str(), rate(PacedHz(p, 1)).c_str(), p.interp_cap, p.vsync ? "on" : "off",
                 p.monitor_hz);
    else
        snprintf(b, sizeof(b), "title frames %s (fps_cap %u), not interpolated, vsync %s, monitor %u Hz",
                 rate(PacedHz(p, 0)).c_str(), p.fps_cap, p.vsync ? "on" : "off", p.monitor_hz);
    return b;
}

const char* MarkName(uint8_t why) {
    switch (why) {
        case trace::kMarkUser: return "F7";
        case trace::kMarkTitleGap: return "title frame late";
        case trace::kMarkShowGap: return "in-between frame late";
        case trace::kMarkSkip: return "refresh skipped";
        default: return "?";
    }
}

// perf.csv's line for a kPerf record, with what joins it
struct PerfRow {
    const trace::Perf* p;
    double gap = 0;          // ms since the last of its kind
    float gpu = -1;          // ms
    uint32_t skipped = 0;    // refreshes skipped since the last in-between frame
    uint64_t title = 0;      // title frames so far
    double fps = 0;          // frames shown in the second up to it
    bool late = false;
    std::string marks, cause;
};

std::vector<PerfRow> PerfRows(const Recorded& r, const trace::Header& h) {
    std::vector<PerfRow> rows;
    rows.reserve(r.perf.size());
    uint64_t prev[2] = {~0ull, ~0ull}, title = 0;
    size_t skip = 0;
    // each kind's median gap: the period of frames nothing paced
    double median[2] = {};
    {
        std::vector<double> gaps[2];
        uint64_t at[2] = {~0ull, ~0ull};
        for (const auto& p : r.perf) {
            int k = p.what == trace::kInBetween;
            if (at[k] != ~0ull) gaps[k].push_back(double(p.ns - at[k]) / 1e6);
            at[k] = p.ns;
        }
        for (int k = 0; k < 2; k++)
            if (!gaps[k].empty()) {
                auto mid = gaps[k].begin() + gaps[k].size() / 2;
                std::nth_element(gaps[k].begin(), mid, gaps[k].end());
                median[k] = *mid;
            }
    }
    size_t pace = 0;
    for (const auto& p : r.perf) {
        PerfRow row{&p};
        int k = p.what == trace::kInBetween;
        while (pace + 1 < r.paces.size() && r.paces[pace + 1].ns <= p.ns) pace++;
        // unpaced, a frame is late against the median, and the frames between at least a refresh, as live marks go
        const trace::Pace* pc = r.paces.empty() ? nullptr : &r.paces[pace];
        double hz = pc ? PacedHz(*pc, k) : 0, period = hz > 0 ? 1000.0 / hz : median[k];
        if (hz <= 0 && k) period = std::max(period, 1000.0 / (pc && pc->monitor_hz ? pc->monitor_hz : 60));
        if (prev[k] != ~0ull) row.gap = double(p.ns - prev[k]) / 1e6;
        if (k) {
            while (skip < r.skips.size() && r.skips[skip] <= p.ns) {
                if (prev[1] == ~0ull || r.skips[skip] > prev[1]) row.skipped++;
                skip++;
            }
        }
        prev[k] = p.ns;
        if (!k) title++;
        row.title = title;
        if (p.index != ~0ull)
            if (auto it = r.gpu.find(p.index); it != r.gpu.end()) row.gpu = it->second;
        row.late = period > 0 && row.gap > (k ? 2 : 1.5) * period;
        if (row.late) {
            double waits = 0;
            for (float w : p.wait_ms) waits += w;
            std::pair<double, const char*> terms[] = {{row.gpu, "GPU"},
                                                      {p.render_ms, "render thread"},
                                                      {p.present_ms, "Present blocked"},
                                                      {waits, "title waiting on the render thread"}};
            auto top = *std::max_element(std::begin(terms), std::end(terms));
            row.cause = top.first >= 0.4 * row.gap ? top.second : k ? "other" : "title thread itself";
        }
        rows.push_back(row);
    }
    // frames shown in the second up to each
    size_t lo = 0;
    std::vector<size_t> shown;
    for (size_t i = 0; i < rows.size(); i++)
        if (rows[i].p->index != ~0ull) shown.push_back(i);
    for (size_t j = 0; j < shown.size(); j++) {
        uint64_t ns = rows[shown[j]].p->ns;
        while (rows[shown[lo]].p->ns + 1000000000ull <= ns) lo++;
        rows[shown[j]].fps = double(j - lo + 1);
    }
    // each mark on the nearest line
    if (rows.empty()) return rows;
    for (const auto& m : r.marks) {
        auto it = std::lower_bound(rows.begin(), rows.end(), m.ns, [](const PerfRow& x, uint64_t ns) { return x.p->ns < ns; });
        if (it == rows.end() || (it != rows.begin() && m.ns - std::prev(it)->p->ns < it->p->ns - m.ns)) --it;
        if (it == rows.end()) continue;
        if (!it->marks.empty()) it->marks += "+";
        it->marks += MarkName(m.why);
    }
    return rows;
}

std::string SrtTime(double s) {
    uint64_t ms = uint64_t(s * 1000.0 + 0.5);
    char b[32];
    snprintf(b, sizeof(b), "%02llu:%02llu:%02llu,%03llu", (unsigned long long)(ms / 3600000),
             (unsigned long long)(ms / 60000 % 60), (unsigned long long)(ms / 1000 % 60), (unsigned long long)(ms % 1000));
    return b;
}

}  // namespace

std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner) {
    return std::make_unique<Threaded>(std::move(inner), false, app::Renderer::D3D12);
}

std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner, app::Renderer renderer) {
    return std::make_unique<Threaded>(std::move(inner), true, renderer);
}

// XBE_TRACE_PLAY=<file>, with
// - XBE_TRACE_OUT: the folder for frames.csv, perf.csv, summary.txt and frames.mkv; the trace's name + "_play" by
//   default
// - XBE_TRACE_INTERP=0/1: interpolation off or on, else as recorded
// - XBE_TRACE_T=0,0.5,1: after each title frame, a frame shown at each t, else the recording's shows at theirs
// - XBE_TRACE_VIDEO=0: no video; XBE_TRACE_CROP=w:h:x:y crops it
// - XBE_TRACE_LABELS=0: no frame numbers and times as the video's subtitles; =burn also writes frames_labeled.mkv
//   with them in the picture
// - XBE_TRACE_HEAT=n[,m...]: heat images of those frames: where the flicker score counted pixels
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
    // a first pass for the recording's own records; hashes and GPU times come a few frames late
    Recorded rec;
    {
        trace::Reader scan;
        scan.Open(path);
        trace::Rec type;
        std::vector<uint8_t> body;
        while (scan.Next(type, body)) {
            const uint8_t* p = body.data();
            switch (type) {
                case trace::kHash:
                    if (body.size() >= 16) {
                        uint64_t v[2];
                        std::memcpy(v, p, 16);
                        rec.hashes[v[0]] = v[1];
                    }
                    break;
                case trace::kPerf:
                    if (body.size() >= sizeof(trace::Perf)) {
                        rec.perf.emplace_back();
                        std::memcpy(&rec.perf.back(), p, sizeof(trace::Perf));
                    }
                    break;
                case trace::kGpu:
                    if (body.size() >= sizeof(trace::GpuTime)) {
                        trace::GpuTime g;
                        std::memcpy(&g, p, sizeof(g));
                        rec.gpu[g.index] = g.ms;
                    }
                    break;
                case trace::kSkip:
                    if (body.size() >= 8) {
                        uint64_t ns;
                        std::memcpy(&ns, p, 8);
                        rec.skips.push_back(ns);
                    }
                    break;
                case trace::kPace:
                    if (body.size() >= sizeof(trace::Pace)) {
                        rec.paces.emplace_back();
                        std::memcpy(&rec.paces.back(), p, sizeof(trace::Pace));
                    }
                    break;
                case trace::kMark:
                    if (body.size() >= sizeof(trace::Bookmark)) {
                        rec.marks.emplace_back();
                        std::memcpy(&rec.marks.back(), p, sizeof(trace::Bookmark));
                    }
                    break;
                case trace::kSeg:
                    if (body.size() >= sizeof(trace::Seg) && rec.first_shown < 0) {
                        trace::Seg sg;
                        std::memcpy(&sg, p, sizeof(sg));
                        rec.first_shown = int64_t(sg.shown);
                        rec.first_ns = sg.ns;
                    }
                    break;
                default: break;
            }
        }
    }
    // the recording's frames stand for these only when they show the same frames
    bool comparable = ts.empty() && on == (h.interp != 0);
    // before kPace: the title at the console's rate, the frames between at the monitor's refresh
    rec.paces_recorded = !rec.paces.empty();
    if (rec.paces.empty()) {
        trace::Pace p;
        p.monitor_hz = h.monitor_hz;
        p.console_hz = h.console_hz;
        p.interp = uint8_t(h.interp != 0);
        rec.paces.push_back(p);
    }
    // the video at the rate the frames were shown, as paced at the start; unpaced, as many as came a second
    uint32_t rate;
    {
        int k = on ? 1 : 0;
        double hz = PacedHz(rec.paces.front(), k);
        if (hz <= 0) {
            uint64_t n = 0, lo = ~0ull, hi = 0;
            for (const auto& p : rec.perf)
                if ((p.what == trace::kInBetween) == (k == 1)) {
                    n++;
                    lo = std::min(lo, p.ns);
                    hi = std::max(hi, p.ns);
                }
            hz = n > 1 && hi > lo ? double(n - 1) * 1e9 / double(hi - lo) : 60;
        }
        rate = uint32_t(std::max(1L, std::lround(hz)));
    }
    bool video = env(L"XBE_TRACE_VIDEO") != L"0";
    if (video) {
        std::wstring crop = env(L"XBE_TRACE_CROP");
        sink.video_cmd = L"ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgra%SIZE% -r " + std::to_wstring(rate) +
                         L" -i - " + (crop.empty() ? L"" : L"-vf crop=" + crop + L" ") +
                         L"-c:v libx264rgb -qp 0 -preset ultrafast \"" + (out / L"frames.mkv").wstring() + L"\"";
    }
    for (std::wstring v = env(L"XBE_TRACE_HEAT"); !v.empty();) {
        size_t c = v.find(L',');
        sink.heat.insert(std::wcstoull(v.substr(0, c).c_str(), nullptr, 10));
        v = c == std::wstring::npos ? std::wstring() : v.substr(c + 1);
    }
    sink.heat_dir = out;
    std::wstring labels = env(L"XBE_TRACE_LABELS");
    LOGR("trace: playing %ls, interpolation %s, into %ls", path, on ? "on" : "off", out.c_str());
    trace::g_play = true;
    uint64_t c[4] = {h.presents, h.frame, 0, 0};
    inner->TraceReset();
    inner->TraceCounters(c, true);
    auto t0 = std::chrono::steady_clock::now();
    bool stop = false;
    Threaded::PlayInfo info;
    {
        Threaded player(std::move(inner), false, app::Renderer::D3D12, true);
        player.Play(rd, sink, interp, ts, env(L"XBE_TRACE_FAST") != L"1", env(L"XBE_TRACE_REALTIME") == L"1", stop,
                    info);
    }
    trace::g_play = false;
    if (sink.video) _pclose(sink.video);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // a playback frame's number in the recording: a saved rolling buffer starts some frames in, and its first
    // in-between frames can't be drawn before a title frame is kept
    uint64_t offset = uint64_t(std::max<int64_t>(rec.first_shown, 0)) + (comparable ? info.unshown : 0);
    std::unordered_map<uint64_t, float> play_gpu;
    for (const auto& g : info.gpu) play_gpu[g.frame] = g.ms;
    std::vector<PerfRow> perf = PerfRows(rec, h);
    std::unordered_map<uint64_t, const PerfRow*> by_index;
    for (const auto& r : perf)
        if (r.p->index != ~0ull) by_index[r.p->index] = &r;

    // A frame's flicker score above the median of the frames 3 to 10 away on either side: a flash of a frame or two
    // stands out, motion over detailed ground that scores for many frames in a row does not
    std::vector<float> spike(sink.rows.size(), -1);
    {
        std::vector<float> around;
        for (size_t n = 0; n < sink.rows.size(); n++) {
            if (sink.rows[n].flicker < 0) continue;
            around.clear();
            for (size_t j = n >= 10 ? n - 10 : 0; j <= n + 10 && j < sink.rows.size(); j++)
                if ((j + 3 <= n || j >= n + 3) && sink.rows[j].flicker >= 0) around.push_back(sink.rows[j].flicker);
            if (around.empty()) continue;
            std::nth_element(around.begin(), around.begin() + ptrdiff_t(around.size() / 2), around.end());
            spike[n] = std::max(0.0f, sink.rows[n].flicker - around[around.size() / 2]);
        }
    }

    // frames.csv; a saved rolling buffer's frames before the first that matches are its warm-up
    uint64_t compared = 0, differ = 0, first_differ = ~0ull, warm = 0;
    bool matched = !h.warm;
    if (FILE* f = _wfopen((out / L"frames.csv").c_str(), L"w")) {
        fprintf(f, "frame,hash,live,match,flicker,flicker_spike,gpu_ms,live_frame\n");
        for (uint64_t n = 0; n < sink.rows.size(); n++) {
            const PlaySink::Row& r = sink.rows[n];
            if (!r.seen) continue;
            uint64_t live_n = n + offset;
            const char* match = "";
            char live[24] = "";
            if (comparable)
                if (auto it = rec.hashes.find(live_n); it != rec.hashes.end()) {
                    snprintf(live, sizeof(live), "%016llx", (unsigned long long)it->second);
                    bool same = it->second == r.hash;
                    if (!matched && same) matched = true;
                    if (!matched) {
                        match = "warm-up";
                        warm++;
                    } else {
                        compared++;
                        match = same ? "same" : "differs";
                        if (!same && !differ++) first_differ = n;
                    }
                }
            char flick[16] = "", spk[16] = "", gpu[16] = "";
            if (r.flicker >= 0) snprintf(flick, sizeof(flick), "%.2f", r.flicker);
            if (spike[n] >= 0) snprintf(spk, sizeof(spk), "%.2f", spike[n]);
            if (auto it = play_gpu.find(n); it != play_gpu.end()) snprintf(gpu, sizeof(gpu), "%.3f", it->second);
            fprintf(f, "%llu,%016llx,%s,%s,%s,%s,%s,%llu\n", (unsigned long long)n, (unsigned long long)r.hash, live,
                    match, flick, spk, gpu, (unsigned long long)live_n);
        }
        fclose(f);
    }

    // perf.csv: the recording's times
    if (!perf.empty())
        if (FILE* f = _wfopen((out / L"perf.csv").c_str(), L"w")) {
            fprintf(f, "ns,what,index,play_frame,title_frame,t,gap_ms,fps,render_ms,present_ms,gpu_ms,gpu_pct,"
                       "wait_readback,wait_resource,wait_fence,wait_flush,wait_copy,wait_frame,skipped_before,late,"
                       "cause,mark\n");
            for (const auto& r : perf) {
                const trace::Perf& p = *r.p;
                char idx[24] = "", play[24] = "", gpu[16] = "", pct[16] = "";
                if (p.index != ~0ull) {
                    snprintf(idx, sizeof(idx), "%llu", (unsigned long long)p.index);
                    if (p.index >= offset) snprintf(play, sizeof(play), "%llu", (unsigned long long)(p.index - offset));
                }
                if (r.gpu >= 0) {
                    snprintf(gpu, sizeof(gpu), "%.3f", r.gpu);
                    if (r.gap > 0) snprintf(pct, sizeof(pct), "%.0f", 100.0 * r.gpu / r.gap);
                }
                fprintf(f, "%llu,%s,%s,%s,%llu,%.3f,%.3f,%.0f,%.3f,%.3f,%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%d,%s,%s\n",
                        (unsigned long long)p.ns, p.what == trace::kInBetween ? "show" : "title", idx, play,
                        (unsigned long long)r.title, p.t, r.gap, r.fps, p.render_ms, p.present_ms, gpu, pct,
                        p.wait_ms[0], p.wait_ms[1], p.wait_ms[2], p.wait_ms[3], p.wait_ms[4], p.wait_ms[5], r.skipped,
                        r.late ? 1 : 0, r.cause.c_str(), r.marks.c_str());
            }
            fclose(f);
        }

    // the video's subtitles: each frame's numbers and the recording's times
    if (video && sink.frames && labels != L"0") {
        std::filesystem::path srt = out / L"frames.srt";
        if (FILE* f = _wfopen(srt.c_str(), L"w")) {
            uint64_t entry = 0;
            for (uint64_t n = 0; n < sink.rows.size(); n++) {
                if (!sink.rows[n].seen) continue;
                std::string text = "frame " + std::to_string(n);
                if (comparable) {
                    text += "  (recording " + std::to_string(n + offset) + ")";
                    if (auto it = by_index.find(n + offset); it != by_index.end()) {
                        const PerfRow& r = *it->second;
                        char b[200];
                        snprintf(b, sizeof(b), "  title %llu", (unsigned long long)r.title);
                        text += b;
                        if (r.p->what == trace::kInBetween) {
                            snprintf(b, sizeof(b), "  t %.2f", r.p->t);
                            text += b;
                        }
                        snprintf(b, sizeof(b), "\n%.0f fps  %.1f ms", r.fps, r.gap);
                        text += b;
                        if (r.gpu >= 0) {
                            snprintf(b, sizeof(b), "  GPU %.1f ms (%.0f%%)", r.gpu, r.gap > 0 ? 100.0 * r.gpu / r.gap : 0.0);
                            text += b;
                        }
                        if (r.late) text += "  LATE";
                        if (r.skipped) text += "  SKIP " + std::to_string(r.skipped);
                        if (!r.marks.empty()) text += "  [" + r.marks + "]";
                    }
                }
                fprintf(f, "%llu\n%s --> %s\n%s\n\n", (unsigned long long)++entry, SrtTime(double(n) / rate).c_str(),
                        SrtTime(double(n + 1) / rate).c_str(), text.c_str());
            }
            fclose(f);
            std::wstring cd = L"cd /d \"" + out.wstring() + L"\" && ";
            _wsystem((cd + L"ffmpeg -y -loglevel error -i frames.mkv -i frames.srt -map 0 -map 1 -c copy -c:s srt "
                           L"-metadata:s:s:0 title=frame frames_srt.mkv && move /y frames_srt.mkv frames.mkv >nul")
                         .c_str());
            if (labels == L"burn")
                _wsystem((cd + L"ffmpeg -y -loglevel error -i frames.mkv -vf \"subtitles=frames.srt:force_style='FontName="
                               L"Consolas,FontSize=10,Alignment=7',pad=ceil(iw/2)*2:ceil(ih/2)*2\" -c:v libx264 "
                               L"-crf 16 -pix_fmt yuv420p frames_labeled.mkv")
                             .c_str());
        }
    }

    // summary.txt
    std::string summary;
    char b[512];
    if (compared || warm)
        snprintf(b, sizeof(b), "%llu frames in %.1f s; %llu compared with the recording, %llu differ%s",
                 (unsigned long long)sink.frames, secs, (unsigned long long)compared, (unsigned long long)differ,
                 differ ? (", the first is frame " + std::to_string(first_differ)).c_str() : "");
    else
        snprintf(b, sizeof(b), "%llu frames in %.1f s; none compared with the recording%s", (unsigned long long)sink.frames,
                 secs, !comparable ? " (other shows than it had)" : rec.hashes.empty() ? " (it has no hashes)" : "");
    summary += b;
    if (h.warm) {
        snprintf(b, sizeof(b), "\na saved rolling buffer, from frame %lld of its recording: playback starts from nothing "
                               "where the live run did not; %llu frames of warm-up before the first match",
                 (long long)std::max<int64_t>(rec.first_shown, 0), (unsigned long long)warm);
        summary += b;
    }
    summary += "\npaced, as recorded: " + PaceText(rec.paces.front());
    if (!rec.paces_recorded) summary += " (an older trace, which does not say: taken as the defaults)";
    for (size_t i = 1; i < rec.paces.size(); i++) {
        const trace::Pace& p = rec.paces[i];
        const trace::Pace& q = rec.paces[i - 1];
        if (PacedHz(p, 0) == PacedHz(q, 0) && PacedHz(p, 1) == PacedHz(q, 1) && p.interp == q.interp) continue;
        snprintf(b, sizeof(b), "\n  from %.2f s: ", double(int64_t(p.ns - rec.first_ns)) / 1e9);
        summary += b + PaceText(p);
    }
    snprintf(b, sizeof(b), "\nframes.mkv at %u frames a second", rate);
    summary += b;
    std::string detail;
    // the frames that flash most against the frames around them
    {
        std::vector<std::pair<float, uint64_t>> worst;
        for (uint64_t n = 0; n < sink.rows.size(); n++)
            if (spike[n] > 0) worst.push_back({spike[n], n});
        std::sort(worst.begin(), worst.end(), std::greater<>());
        if (!worst.empty())
            detail += "\nflicker spikes, the largest (per mille of the picture above the frames around it; "
                      "XBE_TRACE_HEAT=n,m shows where):";
        for (size_t i = 0; i < worst.size() && i < 10; i++) {
            snprintf(b, sizeof(b), "\n  frame %llu: %.2f (score %.2f)", (unsigned long long)worst[i].second,
                     worst[i].first, sink.rows[worst[i].second].flicker);
            detail += b;
        }
    }
    // the latest frames, by kind, and why
    for (int k = 0; k < 2; k++) {
        std::vector<const PerfRow*> late;
        for (const auto& r : perf)
            if (r.late && (r.p->what == trace::kInBetween) == (k == 1)) late.push_back(&r);
        std::sort(late.begin(), late.end(), [](const PerfRow* x, const PerfRow* y) { return x->gap > y->gap; });
        if (late.empty()) continue;
        snprintf(b, sizeof(b), "\n%s late in the recording: %zu; the latest:", k ? "in-between frames" : "title frames",
                 late.size());
        detail += b;
        for (size_t i = 0; i < late.size() && i < 5; i++) {
            const PerfRow& r = *late[i];
            std::string where = r.p->index != ~0ull && r.p->index >= offset
                                    ? "frame " + std::to_string(r.p->index - offset)
                                    : "title frame " + std::to_string(r.title);
            snprintf(b, sizeof(b), "\n  %s at %.2f s: %.1f ms (render %.1f, Present %.1f, GPU %s), %s", where.c_str(),
                     double(r.p->ns - rec.first_ns) / 1e9, r.gap, r.p->render_ms, r.p->present_ms,
                     r.gpu >= 0 ? std::to_string(r.gpu).substr(0, 5).c_str() : "-", r.cause.c_str());
            detail += b;
        }
    }
    if (!rec.marks.empty()) {
        detail += "\nmarks:";
        for (const auto& m : rec.marks) {
            snprintf(b, sizeof(b), "\n  %s at %.2f s", MarkName(m.why), double(int64_t(m.ns - rec.first_ns)) / 1e9);
            detail += b;
            if (m.value > 0) {
                snprintf(b, sizeof(b), " (%.1f ms)", m.value);
                detail += b;
            }
        }
    }
    LOGR("trace: %s", summary.c_str());
    if (FILE* f = _wfopen((out / L"summary.txt").c_str(), L"w")) {
        fprintf(f, "%s%s\n", summary.c_str(), detail.c_str());
        fclose(f);
    }
    return differ ? 2 : 0;
}

}  // namespace gpu
