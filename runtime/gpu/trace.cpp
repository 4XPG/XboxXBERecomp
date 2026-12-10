#include "gpu/trace.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "core/log.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu::trace {

namespace {

constexpr size_t kChunk = 8u << 20;        // the render thread hands the writer this much at a time
constexpr size_t kQueueMax = 512u << 20;   // then waits for it
constexpr uint32_t kPage = mem::kPage;

// what playback's guest memory will hold: physical memory whole (both of its windows), other pages as read
struct Shadow {
    std::vector<uint8_t> phys;
    std::unordered_map<uint32_t, std::unique_ptr<uint8_t[]>> pages;

    static bool Physical(uint32_t va) {
        return (va >= mem::kContiguousBase && va - mem::kContiguousBase < mem::kPhysicalSize) ||
               (va >= mem::kWriteCombineBase && va - mem::kWriteCombineBase < mem::kPhysicalSize);
    }
    // the address playback writes: physical memory by its first window
    static uint32_t Canon(uint32_t va) {
        return Physical(va) ? mem::kContiguousBase + (va & (mem::kPhysicalSize - 1)) : va;
    }
    uint8_t* At(uint32_t va) {
        if (Physical(va)) return &phys[va & (mem::kPhysicalSize - 1)];
        auto& p = pages[va & ~(kPage - 1)];
        if (!p) p = std::make_unique<uint8_t[]>(kPage), std::memset(p.get(), 0, kPage);
        return p.get() + (va & (kPage - 1));
    }
};

struct Writer {
    FILE* f = nullptr;
    std::vector<uint8_t> out, pending;
    std::mutex m;
    std::condition_variable cv, room;
    std::deque<std::vector<uint8_t>> queue;
    size_t queued = 0;
    bool stop = false;
    std::thread thread;
    uint64_t written = 0;
    Shadow shadow;
    std::filesystem::path path;

    void Push(bool all) {
        if (out.size() < kChunk && !all) return;
        if (out.empty()) return;
        std::unique_lock lock(m);
        room.wait(lock, [&] { return queued < kQueueMax; });
        queued += out.size();
        queue.push_back(std::move(out));
        out = {};
        out.reserve(kChunk + (1u << 20));
        cv.notify_one();
    }
    void Run() {
        for (;;) {
            std::vector<uint8_t> b;
            {
                std::unique_lock lock(m);
                cv.wait(lock, [&] { return stop || !queue.empty(); });
                if (queue.empty()) return;
                b = std::move(queue.front());
                queue.pop_front();
            }
            fwrite(b.data(), 1, b.size(), f);
            {
                std::lock_guard lock(m);
                queued -= b.size();
            }
            room.notify_all();
        }
    }
};
Writer* g_w = nullptr;

void Append(std::vector<uint8_t>& to, Rec type, const std::vector<std::pair<const void*, size_t>>& parts) {
    uint32_t n = 0;
    for (auto& [p, len] : parts) n += uint32_t(len);
    size_t at = to.size();
    to.resize(at + 5 + n);
    to[at] = type;
    std::memcpy(&to[at + 1], &n, 4);
    at += 5;
    for (auto& [p, len] : parts) {
        if (len) std::memcpy(&to[at], p, len);
        at += len;
    }
}

// playback's cache decisions for the command running
struct Decision {
    Kind k;
    uint32_t va;
    uint64_t v;
};
std::deque<Decision> g_decisions;

}  // namespace

bool Start(const std::filesystem::path& path, const Header& h) {
    if (g_w) return false;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) {
        LOGE("trace: could not write %s", path.string().c_str());
        return false;
    }
    g_w = new Writer;
    g_w->f = f;
    g_w->path = path;
    g_w->shadow.phys.assign(mem::kPhysicalSize, 0);
    g_w->out.reserve(kChunk + (1u << 20));
    g_w->thread = std::thread([] { g_w->Run(); });
    Emit(kHeader, &h, sizeof(h));
    t_record = true;
    LOGR("trace: recording to %s", path.string().c_str());
    return true;
}

void Stop() {
    if (!g_w) return;
    t_record = false;
    Mark(-1);
    g_w->written += g_w->out.size();
    g_w->Push(true);
    {
        std::lock_guard lock(g_w->m);
        g_w->stop = true;
    }
    g_w->cv.notify_all();
    g_w->thread.join();
    fclose(g_w->f);
    LOGR("trace: %s written, %.1f MB", g_w->path.string().c_str(), double(g_w->written) / 1048576.0);
    delete g_w;
    g_w = nullptr;
}

bool Recording() { return g_w != nullptr; }
uint64_t Written() { return g_w ? g_w->written + g_w->out.size() : 0; }

void Emit(Rec type, const std::vector<std::pair<const void*, size_t>>& parts) {
    if (!g_w) return;
    Append(g_w->out, type, parts);
    if (g_w->out.size() >= kChunk) {
        g_w->written += g_w->out.size();
        g_w->Push(false);
    }
}
void Emit(Rec type, const void* body, size_t n) { Emit(type, {{body, n}}); }

void Mark(int32_t at) {
    if (!g_w || g_w->pending.empty()) return;
    if (at >= 0) Append(g_w->out, kAt, {{&at, 4}});
    g_w->out.insert(g_w->out.end(), g_w->pending.begin(), g_w->pending.end());
    g_w->pending.clear();
    if (g_w->out.size() >= kChunk) {
        g_w->written += g_w->out.size();
        g_w->Push(false);
    }
}

void NoteRead(uint32_t va, uint32_t n) {
    if (!g_w) return;
    const uint8_t* live = static_cast<const uint8_t*>(kernel::HostPtr(0));
    for (uint64_t a = va, end = uint64_t(va) + n; a < end;) {
        uint32_t piece = uint32_t(std::min<uint64_t>(end - a, kPage - (a & (kPage - 1))));
        uint32_t at = uint32_t(a);
        uint8_t* sh = g_w->shadow.At(at);
        const uint8_t* now = live + at;
        if (std::memcmp(sh, now, piece)) {
            uint32_t i0 = 0, i1 = piece;
            while (sh[i0] == now[i0]) i0++;
            while (sh[i1 - 1] == now[i1 - 1]) i1--;
            uint32_t to = Shadow::Canon(at + i0);
            Append(g_w->pending, kMem, {{&to, 4}, {now + i0, i1 - i0}});
            std::memcpy(sh + i0, now + i0, i1 - i0);
        }
        a += piece;
    }
}

void NoteWrite(uint32_t va, uint32_t n) {
    if (!g_w) return;
    const uint8_t* live = static_cast<const uint8_t*>(kernel::HostPtr(0));
    for (uint64_t a = va, end = uint64_t(va) + n; a < end;) {
        uint32_t piece = uint32_t(std::min<uint64_t>(end - a, kPage - (a & (kPage - 1))));
        std::memcpy(g_w->shadow.At(uint32_t(a)), live + a, piece);
        a += piece;
    }
}

void Put(Kind k, uint32_t va, uint64_t v) {
    if (!g_w) return;
    uint8_t kind = k;
    Append(g_w->pending, kOracle, {{&kind, 1}, {&va, 4}, {&v, 8}});
}

bool Take(Kind k, uint32_t va, uint64_t& v) {
    for (auto it = g_decisions.begin(); it != g_decisions.end(); ++it) {
        if (it->k != k || it->va != va) continue;
        v = it->v;
        g_decisions.erase(it);
        return true;
    }
    return false;
}

void QueueOracle(const uint8_t* body, size_t n) {
    if (n < 13) return;
    Decision d;
    d.k = Kind(body[0]);
    std::memcpy(&d.va, body + 1, 4);
    std::memcpy(&d.v, body + 5, 8);
    g_decisions.push_back(d);
}
void ClearOracles() { g_decisions.clear(); }

void ApplyMem(const uint8_t* body, size_t n) {
    if (n < 4) return;
    uint32_t va;
    std::memcpy(&va, body, 4);
    uint32_t len = uint32_t(n - 4);
    for (uint64_t p = va & ~(kPage - 1); p < uint64_t(va) + len; p += kPage)
        if (!mem::IsCommitted(uint32_t(p))) mem::Commit(uint32_t(p), kPage);
    std::memcpy(kernel::HostPtr(va), body + 4, len);
}

Reader::~Reader() {
    if (f_) fclose(static_cast<FILE*>(f_));
}

bool Reader::Open(const std::filesystem::path& path) {
    f_ = _wfopen(path.c_str(), L"rb");
    if (!f_) return false;
    Rec t;
    std::vector<uint8_t> body;
    if (!Next(t, body) || t != kHeader || body.size() != sizeof(Header)) return false;
    std::memcpy(&h_, body.data(), sizeof(Header));
    return std::memcmp(h_.magic, "XTRC", 4) == 0;
}

bool Reader::Next(Rec& type, std::vector<uint8_t>& body) {
    auto fill = [&](size_t need) {
        if (end_ - pos_ >= need) return true;
        buf_.erase(buf_.begin(), buf_.begin() + ptrdiff_t(pos_));
        end_ -= pos_;
        pos_ = 0;
        buf_.resize(std::max(need, size_t(kChunk)));
        end_ += fread(buf_.data() + end_, 1, buf_.size() - end_, static_cast<FILE*>(f_));
        return end_ - pos_ >= need;
    };
    if (!fill(5)) return false;
    type = Rec(buf_[pos_]);
    uint32_t n;
    std::memcpy(&n, &buf_[pos_ + 1], 4);
    if (!fill(5 + size_t(n))) return false;
    body.assign(buf_.begin() + ptrdiff_t(pos_ + 5), buf_.begin() + ptrdiff_t(pos_ + 5 + n));
    pos_ += 5 + n;
    return true;
}

uint64_t FrameHash(const uint8_t* px, uint32_t w, uint32_t h, uint32_t pitch) {
    uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full;
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = px + size_t(y) * pitch;
        size_t n = size_t(w) * 4, i = 0;
        for (; i + 16 <= n; i += 16) {
            uint64_t x, z;
            std::memcpy(&x, row + i, 8);
            std::memcpy(&z, row + i + 8, 8);
            a = (a ^ x) * 0x100000001B3ull;
            b = (b ^ z) * 0x9FB21C651E98DF25ull;
        }
        for (; i < n; i++) a = (a ^ row[i]) * 0x100000001B3ull;
        a ^= b >> 29;
    }
    return a ^ (b * 0xBF58476D1CE4E5B9ull);
}

}  // namespace gpu::trace
