#include "gpu/trace.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "app/notice.h"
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
    // bytes at va, which may cross pages
    void Write(uint32_t va, const uint8_t* src, size_t n) {
        for (uint64_t a = va, end = uint64_t(va) + n; a < end;) {
            uint32_t piece = uint32_t(std::min<uint64_t>(end - a, kPage - (a & (kPage - 1))));
            std::memcpy(At(uint32_t(a)), src + (a - va), piece);
            a += piece;
        }
    }
};

// records one after another in a buffer, each whole
template <class F>
void EachRecord(const std::vector<uint8_t>& b, F&& f) {
    for (size_t at = 0; at + 5 <= b.size();) {
        uint32_t n;
        std::memcpy(&n, &b[at + 1], 4);
        if (at + 5 + n > b.size()) return;
        f(Rec(b[at]), &b[at + 5], size_t(n), &b[at]);
        at += 5 + n;
    }
}

bool Zero(const uint8_t* p, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        acc |= v;
    }
    return acc == 0;
}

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

struct Writer {
    enum Kind : uint8_t { kData, kSegEnd, kSave };
    struct Item {
        std::vector<uint8_t> b;
        Kind kind = kData;
        uint64_t ns = 0;
        std::filesystem::path path;
    };

    FILE* f = nullptr;
    // the render thread's: records so far; the running command's reads and decisions, and its writes; the writes of
    // the command before, which go out once playback has run it
    std::vector<uint8_t> out, pending, writes, post;
    std::mutex m;
    std::condition_variable cv, room;
    std::deque<Item> queue;
    size_t queued = 0;
    bool stop = false;
    std::thread thread;
    uint64_t written = 0;
    Shadow shadow;
    std::filesystem::path path;

    // the rolling buffer, the writer thread's
    bool ring = false;
    Header header;
    uint64_t keep_ns = 0, keep_bytes = 0;
    struct Segment {
        std::vector<std::vector<uint8_t>> chunks;
        size_t bytes = 0;
        Seg info;
        uint64_t end_ns = 0;
    };
    std::deque<Segment> segs;
    Segment cur;
    size_t held = 0;
    Shadow base;                                         // guest memory as the oldest kept segment starts
    std::map<uint32_t, std::vector<uint8_t>> shaders;   // kVs and kPs records of segments let go, by id

    void Push(bool all, Kind kind = kData, uint64_t ns = 0, const std::filesystem::path& to = {}) {
        if (kind == kData && (out.size() < kChunk && !all)) return;
        if (kind == kData && out.empty()) return;
        std::unique_lock lock(m);
        room.wait(lock, [&] { return queued < kQueueMax; });
        queued += out.size();
        queue.push_back({std::move(out), kind, ns, to});
        out = {};
        out.reserve(kChunk + (1u << 20));
        cv.notify_one();
    }
    void Run() {
        for (;;) {
            Item it;
            {
                std::unique_lock lock(m);
                cv.wait(lock, [&] { return stop || !queue.empty(); });
                if (queue.empty()) return;
                it = std::move(queue.front());
                queue.pop_front();
            }
            size_t n = it.b.size();
            if (ring) Take(std::move(it));
            else fwrite(it.b.data(), 1, it.b.size(), f);
            {
                std::lock_guard lock(m);
                queued -= n;
            }
            room.notify_all();
        }
    }

    void Take(Item&& it) {
        if (!it.b.empty()) {
            cur.bytes += it.b.size();
            cur.chunks.push_back(std::move(it.b));
        }
        if (it.kind == kData) return;
        if (!cur.chunks.empty()) {
            const auto& first = cur.chunks.front();
            if (first.size() >= 5 + sizeof(Seg) && first[0] == kSeg) std::memcpy(&cur.info, &first[5], sizeof(Seg));
            cur.end_ns = it.ns;
            held += cur.bytes;
            segs.push_back(std::move(cur));
            cur = {};
            Evict();
        }
        if (it.kind == kSave) Save(it.path);
    }

    // the oldest segments into the base image while the rest still cover the time kept, or past the bytes kept
    void Evict() {
        while (segs.size() > 1) {
            bool old = segs.back().end_ns >= segs[1].info.ns + keep_ns;
            bool big = held > keep_bytes;
            if (!old && !big) break;
            Fold(segs.front());
            held -= segs.front().bytes;
            segs.pop_front();
        }
        RingStats s;
        s.seconds = segs.empty() ? 0 : double(segs.back().end_ns - segs.front().info.ns) / 1e9;
        s.bytes = held + base.phys.size() + base.pages.size() * kPage;
        Publish(s);
    }

    void Fold(const Segment& s) {
        for (const auto& c : s.chunks)
            EachRecord(c, [&](Rec t, const uint8_t* p, size_t n, const uint8_t* rec) {
                if ((t == kMem || t == kWrote) && n >= 4) {
                    uint32_t va;
                    std::memcpy(&va, p, 4);
                    base.Write(va, p + 4, n - 4);
                } else if ((t == kVs || t == kPs) && n >= 4) {
                    uint32_t id;
                    std::memcpy(&id, p, 4);
                    shaders[id].assign(rec, p + n);
                }
            });
    }

    void Save(const std::filesystem::path& to) {
        if (segs.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(to.parent_path(), ec);
        FILE* o = _wfopen(to.c_str(), L"wb");
        if (!o) {
            LOGE("trace: could not write %s", to.string().c_str());
            app::Notify(app::NoticeKind::Failed, "Rolling buffer NOT saved: could not open %s",
                        to.filename().string().c_str());
            return;
        }
        uint64_t bytes = 0;
        auto put = [&](Rec t, const std::vector<std::pair<const void*, size_t>>& parts) {
            std::vector<uint8_t> b;
            Append(b, t, parts);
            fwrite(b.data(), 1, b.size(), o);
            bytes += b.size();
        };
        const Seg& first = segs.front().info;
        Header h = header;
        h.presents = first.presents;
        h.frame = first.frame;
        h.interp = first.interp;
        h.warm = 1;
        put(kHeader, {{&h, sizeof(h)}});
        for (auto& [id, rec] : shaders) {
            fwrite(rec.data(), 1, rec.size(), o);
            bytes += rec.size();
        }
        for (uint32_t off = 0; off < base.phys.size(); off += kPage) {
            if (Zero(&base.phys[off], kPage)) continue;
            uint32_t va = mem::kContiguousBase + off;
            put(kMem, {{&va, 4}, {&base.phys[off], kPage}});
        }
        for (auto& [va, page] : base.pages) {
            if (Zero(page.get(), kPage)) continue;
            put(kMem, {{&va, 4}, {page.get(), kPage}});
        }
        std::vector<double> marks;
        for (const auto& s : segs)
            for (const auto& c : s.chunks) {
                fwrite(c.data(), 1, c.size(), o);
                bytes += c.size();
                EachRecord(c, [&](Rec t, const uint8_t* p, size_t n, const uint8_t*) {
                    if (t != kMark || n < sizeof(Bookmark)) return;
                    Bookmark mk;
                    std::memcpy(&mk, p, sizeof(mk));
                    marks.push_back(double(int64_t(mk.ns - first.ns)) / 1e9);
                });
            }
        // a full disk: fwrite fails quietly, so ask before calling it saved
        bool failed = ferror(o) != 0;
        failed |= fclose(o) != 0;
        if (failed) {
            LOGE("trace: %s not written whole (disk full?)", to.string().c_str());
            app::Notify(app::NoticeKind::Failed, "Rolling buffer NOT saved: %s not written whole (disk full?)",
                        to.filename().string().c_str());
            return;
        }
        double seconds = double(segs.back().end_ns - first.ns) / 1e9;
        app::Notify(app::NoticeKind::Done, "Saved %s (%.1f s, %.0f MB)", to.filename().string().c_str(), seconds,
                    double(bytes) / 1048576.0);
        std::string at;
        for (size_t i = 0; i < marks.size() && i < 12; i++) {
            char b[24];
            snprintf(b, sizeof(b), "%s%.1f s", i ? ", " : "", marks[i]);
            at += b;
        }
        if (marks.size() > 12) at += ", ...";
        LOGR("trace: rolling buffer saved to %s, %.1f s, %.1f MB; %zu marks%s%s", to.string().c_str(), seconds,
             double(bytes) / 1048576.0, marks.size(),
             marks.empty() ? "" : " at ", at.c_str());
    }

    static void Publish(const RingStats& s);
};
Writer* g_w = nullptr;

std::mutex g_stats_lock;
RingStats g_stats;
void Writer::Publish(const RingStats& s) {
    std::lock_guard lock(g_stats_lock);
    g_stats = s;
}

// playback's cache decisions for the command running
struct Decision {
    Kind k;
    uint32_t va;
    uint64_t v;
};
std::deque<Decision> g_decisions;

bool Open(const Header& h) {
    if (g_w) return false;
    g_w = new Writer;
    g_w->shadow.phys.assign(mem::kPhysicalSize, 0);
    g_w->out.reserve(kChunk + (1u << 20));
    g_w->header = h;
    return true;
}

void Begin() {
    g_w->thread = std::thread([] { g_w->Run(); });
    if (!g_w->ring) Emit(kHeader, &g_w->header, sizeof(Header));  // a saved rolling buffer gets its own
    t_record = true;
}

}  // namespace

bool Start(const std::filesystem::path& path, const Header& h) {
    if (g_w) return false;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) {
        LOGE("trace: could not write %s", path.string().c_str());
        app::Notify(app::NoticeKind::Failed, "GPU trace NOT started: could not open %s",
                    path.filename().string().c_str());
        return false;
    }
    Open(h);
    g_w->f = f;
    g_w->path = path;
    Begin();
    LOGR("trace: recording to %s", path.string().c_str());
    app::Notify(app::NoticeKind::Info, "Recording a GPU trace (F4 stops it)");
    return true;
}

bool StartRing(const Header& h, uint32_t seconds, uint64_t bytes) {
    if (!Open(h)) return false;
    g_w->ring = true;
    g_w->keep_ns = uint64_t(seconds) * 1000000000ull;
    g_w->keep_bytes = bytes;
    g_w->base.phys.assign(mem::kPhysicalSize, 0);
    Writer::Publish({});
    Begin();
    LOGR("trace: rolling buffer on, the last %u s (at most %.0f MB); F5 saves it, Ctrl+F5 turns it off", seconds,
         double(bytes) / 1048576.0);
    app::Notify(app::NoticeKind::Info, "Rolling buffer on: F5 saves the last %u s", seconds);
    return true;
}

void Segment(uint64_t ns) {
    if (!g_w || !g_w->ring) return;
    CostScope cost(g_cost_ns);
    g_w->written += g_w->out.size();
    g_w->Push(true, Writer::kSegEnd, ns);
}

void SaveRing(const std::filesystem::path& path, uint64_t ns) {
    if (!g_w || !g_w->ring) return;
    CostScope cost(g_cost_ns);
    g_w->written += g_w->out.size();
    g_w->Push(true, Writer::kSave, ns, path);
}

void Stop() {
    if (!g_w) return;
    t_record = false;
    Mark(-1);
    g_w->written += g_w->out.size();
    if (!g_w->ring) g_w->Push(true);
    {
        std::lock_guard lock(g_w->m);
        g_w->stop = true;
        if (g_w->ring) g_w->queue.clear();  // unsaved: let go
    }
    g_w->cv.notify_all();
    g_w->room.notify_all();
    g_w->thread.join();
    if (g_w->ring) {
        LOGR("trace: rolling buffer off");
        app::Notify(app::NoticeKind::Info, "Rolling buffer off");
    } else {
        bool failed = ferror(g_w->f) != 0;
        failed |= fclose(g_w->f) != 0;
        std::string name = g_w->path.filename().string();
        double mb = double(g_w->written) / 1048576.0;
        if (failed) {
            LOGE("trace: %s not written whole (disk full?)", g_w->path.string().c_str());
            app::Notify(app::NoticeKind::Failed, "GPU trace NOT saved whole: %s (disk full?)", name.c_str());
        } else {
            LOGR("trace: %s written, %.1f MB", g_w->path.string().c_str(), mb);
            app::Notify(app::NoticeKind::Done, "Saved %s (%.0f MB)", name.c_str(), mb);
        }
    }
    delete g_w;
    g_w = nullptr;
    Writer::Publish({});
}

bool Recording() { return g_w != nullptr; }
bool Ring() { return g_w && g_w->ring; }
uint64_t Written() { return g_w ? g_w->written + g_w->out.size() : 0; }
RingStats RingNow() {
    std::lock_guard lock(g_stats_lock);
    return g_stats;
}

void Emit(Rec type, const std::vector<std::pair<const void*, size_t>>& parts) {
    if (!g_w) return;
    CostScope cost(g_cost_ns);
    Append(g_w->out, type, parts);
    if (g_w->out.size() >= kChunk) {
        g_w->written += g_w->out.size();
        g_w->Push(false);
    }
}
void Emit(Rec type, const void* body, size_t n) { Emit(type, {{body, n}}); }

void Mark(int32_t at) {
    if (!g_w) return;
    Writer& w = *g_w;
    if (w.pending.empty() && w.post.empty() && w.writes.empty()) return;
    CostScope cost(g_cost_ns);
    if (!w.pending.empty() || !w.post.empty()) {
        if (at >= 0) Append(w.out, kAt, {{&at, 4}});
        // playback has run the commands before this one by now: their writes, then this one's reads
        w.out.insert(w.out.end(), w.post.begin(), w.post.end());
        w.post.clear();
        w.out.insert(w.out.end(), w.pending.begin(), w.pending.end());
        w.pending.clear();
    }
    if (at >= 0) {
        std::swap(w.post, w.writes);  // this command's, once it has run
    } else {
        w.out.insert(w.out.end(), w.writes.begin(), w.writes.end());  // outside a command: as they are
        w.writes.clear();
    }
    if (g_w->out.size() >= kChunk) {
        g_w->written += g_w->out.size();
        g_w->Push(false);
    }
}

void NoteRead(uint32_t va, uint32_t n) {
    if (!g_w) return;
    CostScope cost(g_cost_ns);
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

// the bytes go into the trace as well: a saved rolling buffer's base image needs them, and playback writes what the
// live run wrote even where its own read-back differs
void NoteWrite(uint32_t va, uint32_t n) {
    if (!g_w) return;
    CostScope cost(g_cost_ns);
    const uint8_t* live = static_cast<const uint8_t*>(kernel::HostPtr(0));
    for (uint64_t a = va, end = uint64_t(va) + n; a < end;) {
        uint32_t piece = uint32_t(std::min<uint64_t>(end - a, kPage - (a & (kPage - 1))));
        uint8_t* sh = g_w->shadow.At(uint32_t(a));
        if (std::memcmp(sh, live + a, piece)) {
            std::memcpy(sh, live + a, piece);
            uint32_t to = Shadow::Canon(uint32_t(a));
            Append(g_w->writes, kWrote, {{&to, 4}, {live + a, piece}});
        }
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
    if (!Next(t, body) || t != kHeader || body.size() < kHeaderV1) return false;
    std::memcpy(&h_, body.data(), std::min(body.size(), sizeof(Header)));
    if (std::memcmp(h_.magic, "XTRC", 4) != 0) return false;
    if (h_.version == 1) return true;
    if (h_.version == 2) return body.size() >= offsetof(Header, graphics);
    return h_.version == 3 && body.size() >= sizeof(Header) && h_.graphics.renderer <= 2 && h_.graphics.msaa <= 3;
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

bool SaveBmp(const std::filesystem::path& path, const uint8_t* bgra, uint32_t w, uint32_t h) {
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    uint32_t size = w * h * 4;
    uint8_t hd[54] = {'B', 'M'};  // BITMAPFILEHEADER and BITMAPINFOHEADER, top down 32 bit
    auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    put(2, 54 + size);
    put(10, 54);
    put(14, 40);
    put(18, w);
    put(22, uint32_t(-int32_t(h)));
    hd[26] = 1;
    hd[28] = 32;
    put(34, size);
    fwrite(hd, 1, sizeof(hd), f);
    fwrite(bgra, 1, size, f);
    fclose(f);
    return true;
}

}  // namespace gpu::trace
