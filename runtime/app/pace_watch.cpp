#include "app/pace_watch.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#include <pdh.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "gpu/backend.h"

namespace app::pacewatch {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSlowShare = 0.9;   // a second with fewer of the rate's frames is slow
constexpr int kBaselineAfter = 10;   // seconds: one line of how a normal second looks, to compare with
constexpr uint64_t kNsPerS = 1000000000ull;

// one second of title frames, counted by the title thread
struct Window {
    uint32_t rate = 0;
    uint32_t frames = 0;
    uint32_t efficient = 0;           // frames that ended on an efficiency core
    uint64_t work_ns = 0, work_max = 0;  // from leaving Pace to entering it again: the title's own frame
    uint64_t cycles = 0;              // of those, on a CPU (the title thread's cycle count, TSC ticks)
    uint64_t wait_ns = 0;             // of those, waiting on the render thread (the six kinds)
    uint64_t gpu_ns = 0;              // of those, waiting on the GPU to finish the frame before (in the present)
    uint64_t pace_ns = 0;             // in Pace
    uint32_t sleeps = 0;
    uint64_t sleep_ns = 0, sleep_min = ~0ull, sleep_max = 0;  // each Sleep(1)
    uint64_t late_max = 0;            // Pace leaving past its time
};

// Windows by the second a frame started in, so a long frame counts in the second it held up. The watch reports a
// second kReportDelay seconds late, once its frames have ended.
constexpr int64_t kReportDelay = 2;
constexpr size_t kWindows = 8;
std::mutex g_lock;
Window g_win[kWindows];
Clock::time_point g_t0 = Clock::now();
std::once_flag g_started;

int64_t Second(Clock::time_point t) { return std::chrono::duration_cast<std::chrono::seconds>(t - g_t0).count(); }
Window& At(Clock::time_point t) {
    if (t < g_t0) t = Clock::now();  // before the first frame ended
    return g_win[size_t(Second(t)) % kWindows];
}

// the title thread's own
Clock::time_point t_leave{}, t_enter{};
uint64_t t_cycles = 0, t_waits = 0, t_gpu = 0;
bool t_have = false;

// efficiency class by logical processor (group * 64 + number); empty when the CPU is not hybrid
std::vector<uint8_t> g_class;
uint8_t g_lowest = 0;

void MapCores() {
    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    std::vector<uint8_t> buf(len);
    auto* info = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data());
    if (!len || !GetSystemCpuSetInformation(info, len, &len, GetCurrentProcess(), 0)) return;
    uint8_t lo = 255, hi = 0;
    std::vector<uint8_t> cls;
    for (ULONG at = 0; at < len;) {
        auto* e = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
        if (e->Type == CpuSetInformation) {
            size_t i = size_t(e->CpuSet.Group) * 64 + e->CpuSet.LogicalProcessorIndex;
            if (cls.size() <= i) cls.resize(i + 1, 255);
            cls[i] = e->CpuSet.EfficiencyClass;
            lo = std::min(lo, e->CpuSet.EfficiencyClass);
            hi = std::max(hi, e->CpuSet.EfficiencyClass);
        }
        at += e->Size;
    }
    if (lo == hi) return;  // all cores alike
    g_class = std::move(cls);
    g_lowest = lo;
}

bool OnEfficiencyCore() {
    if (g_class.empty()) return false;
    PROCESSOR_NUMBER p;
    GetCurrentProcessorNumberEx(&p);
    size_t i = size_t(p.Group) * 64 + p.Number;
    return i < g_class.size() && g_class[i] == g_lowest;
}

uint64_t Waits() {
    uint64_t n = 0;
    for (auto& w : gpu::g_wait_total_ns) n += w.load(std::memory_order_relaxed);
    return n;
}

uint64_t Cycles() {
    ULONG64 c = 0;
    QueryThreadCycleTime(GetCurrentThread(), &c);
    return c;
}

// The machine, sampled by the watch thread four times a second and kept by the second each sample falls in, so a
// line says how the machine was during the second it reports. Every part is optional: what does not load is left out.
struct Machine {
    int64_t second = -1;
    uint32_t cpu_n = 0;
    double cpu_pct = 0, cpu_ghz = 0;  // a sum of samples, the nominal frequency
    uint32_t gpu_n = 0;
    unsigned clk_lo = ~0u, clk_hi = 0, mem_lo = ~0u, mem_hi = 0, temp_hi = 0;
    int p_lo = 99, p_hi = -1;         // P-states, P0 the fastest
    unsigned long long why = 0;       // every reason the clocks were held, over the second
};

std::string Range(unsigned lo, unsigned hi) {
    return lo == hi ? std::to_string(lo) : std::to_string(lo) + ".." + std::to_string(hi);
}

// CPU speed, as Task Manager shows it: % Processor Performance of the nominal frequency
struct CpuSpeed {
    HMODULE dll = nullptr;
    decltype(&PdhCollectQueryData) collect = nullptr;
    decltype(&PdhGetFormattedCounterValue) value = nullptr;
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER perf = nullptr, nominal = nullptr;

    void Open() {
        dll = LoadLibraryW(L"pdh.dll");
        if (!dll) return;
        auto open = reinterpret_cast<decltype(&PdhOpenQueryW)>(GetProcAddress(dll, "PdhOpenQueryW"));
        auto add = reinterpret_cast<decltype(&PdhAddEnglishCounterW)>(GetProcAddress(dll, "PdhAddEnglishCounterW"));
        collect = reinterpret_cast<decltype(collect)>(GetProcAddress(dll, "PdhCollectQueryData"));
        value = reinterpret_cast<decltype(value)>(GetProcAddress(dll, "PdhGetFormattedCounterValue"));
        if (!open || !add || !collect || !value || open(nullptr, 0, &query) != ERROR_SUCCESS) {
            query = nullptr;
            return;
        }
        add(query, L"\\Processor Information(_Total)\\% Processor Performance", 0, &perf);
        add(query, L"\\Processor Information(_Total)\\Processor Frequency", 0, &nominal);
        collect(query);
    }

    // the speed since the sample before
    void Sample(Machine& m) {
        if (!query || collect(query) != ERROR_SUCCESS) return;
        PDH_FMT_COUNTERVALUE p{}, f{};
        if (!perf || !nominal || value(perf, PDH_FMT_DOUBLE, nullptr, &p) != ERROR_SUCCESS ||
            value(nominal, PDH_FMT_DOUBLE, nullptr, &f) != ERROR_SUCCESS)
            return;
        m.cpu_n++;
        m.cpu_pct += p.doubleValue;
        m.cpu_ghz = f.doubleValue / 1000.0;
    }

    // "CPU at 86% of its 2.30 GHz", empty when unknown
    static std::string Text(const Machine& m) {
        if (!m.cpu_n) return {};
        char b[64];
        snprintf(b, sizeof(b), "CPU at %.0f%% of its %.2f GHz", m.cpu_pct / m.cpu_n, m.cpu_ghz);
        return b;
    }
};

// NVIDIA's management library, as nvidia-smi reads it: graphics and memory clocks, P-state, temperature, why the
// clocks are held down. A hot laptop GPU drops to P5, its memory near a tenth of its speed (2026-12-17).
struct NvGpu {
    using Init = int (*)();
    using Handle = int (*)(unsigned, void**);
    using ClockFn = int (*)(void*, int, unsigned*);
    using Temp = int (*)(void*, int, unsigned*);
    using Reasons = int (*)(void*, unsigned long long*);
    using PState = int (*)(void*, int*);
    static constexpr int kGraphicsClock = 0, kMemoryClock = 2, kGpuTemperature = 0, kPStateUnknown = 32;
    ClockFn clock = nullptr;
    Temp temp = nullptr;
    Reasons reasons = nullptr;
    PState pstate = nullptr;
    void* dev = nullptr;
    unsigned mem_max = 0;

    void Open() {
        HMODULE dll = LoadLibraryW(L"nvml.dll");
        if (!dll) return;
        auto init = reinterpret_cast<Init>(GetProcAddress(dll, "nvmlInit_v2"));
        auto handle = reinterpret_cast<Handle>(GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2"));
        auto max_clock = reinterpret_cast<ClockFn>(GetProcAddress(dll, "nvmlDeviceGetMaxClockInfo"));
        clock = reinterpret_cast<ClockFn>(GetProcAddress(dll, "nvmlDeviceGetClockInfo"));
        temp = reinterpret_cast<Temp>(GetProcAddress(dll, "nvmlDeviceGetTemperature"));
        pstate = reinterpret_cast<PState>(GetProcAddress(dll, "nvmlDeviceGetPerformanceState"));
        reasons = reinterpret_cast<Reasons>(GetProcAddress(dll, "nvmlDeviceGetCurrentClocksEventReasons"));
        if (!reasons) reasons = reinterpret_cast<Reasons>(GetProcAddress(dll, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        if (!init || !handle || !clock || !temp || init() != 0 || handle(0, &dev) != 0) {
            dev = nullptr;
            return;
        }
        if (max_clock && max_clock(dev, kMemoryClock, &mem_max) != 0) mem_max = 0;
    }

    void Sample(Machine& m) {
        if (!dev) return;
        unsigned mhz = 0, mem = 0, c = 0;
        int p = kPStateUnknown;
        unsigned long long why = 0;
        if (clock(dev, kGraphicsClock, &mhz) != 0 || clock(dev, kMemoryClock, &mem) != 0 ||
            temp(dev, kGpuTemperature, &c) != 0)
            return;
        if (pstate && pstate(dev, &p) != 0) p = kPStateUnknown;
        if (reasons) reasons(dev, &why);
        m.gpu_n++;
        m.clk_lo = std::min(m.clk_lo, mhz);
        m.clk_hi = std::max(m.clk_hi, mhz);
        m.mem_lo = std::min(m.mem_lo, mem);
        m.mem_hi = std::max(m.mem_hi, mem);
        m.temp_hi = std::max(m.temp_hi, c);
        if (p >= 0 && p < kPStateUnknown) {
            m.p_lo = std::min(m.p_lo, p);
            m.p_hi = std::max(m.p_hi, p);
        }
        m.why |= why;
    }

    // "GPU 1267 MHz, memory 810..6001 of 7001 MHz, P3..P5, 88 C, held by software thermal slowdown", empty without
    // NVML. Ranges are the lowest and highest of the second's samples, the temperature its highest.
    std::string Text(const Machine& m) const {
        if (!m.gpu_n) return {};
        static const std::pair<unsigned long long, const char*> kWhy[] = {
            {0x4, "power cap"}, {0x8, "hardware slowdown"}, {0x20, "software thermal slowdown"},
            {0x40, "hardware thermal slowdown"}, {0x80, "power brake"}};
        std::string held;
        for (auto& [bit, name] : kWhy)
            if (m.why & bit) held += std::string(held.empty() ? ", held by " : " + ") + name;
        std::string s = "GPU " + Range(m.clk_lo, m.clk_hi) + " MHz, memory " + Range(m.mem_lo, m.mem_hi);
        if (mem_max) s += " of " + std::to_string(mem_max);
        s += " MHz";
        if (m.p_hi >= 0) s += ", P" + std::to_string(m.p_lo) + (m.p_lo == m.p_hi ? "" : "..P" + std::to_string(m.p_hi));
        return s + ", " + std::to_string(m.temp_hi) + " C" + held;
    }
};

// the system timer's resolution now, the finest any process asked for (ms)
double TimerMs() {
    using Query = LONG(NTAPI*)(PULONG, PULONG, PULONG);
    static auto query =
        reinterpret_cast<Query>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryTimerResolution"));
    ULONG lo = 0, hi = 0, now = 0;
    if (!query || query(&lo, &hi, &now) != 0) return 0;
    return now / 10000.0;
}

bool Foreground() {
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    return pid == GetCurrentProcessId();
}

void Report(const char* what, const Window& w, double tsc_ms, const Machine& m, const NvGpu& gpu) {
    uint32_t n = std::max(w.frames, 1u);
    double ms = 1e-6;
    char sleep[96] = "no Sleep(1)";
    if (w.sleeps)
        snprintf(sleep, sizeof(sleep), "Sleep(1) took %.1f..%.1f ms (%u calls)", w.sleep_min * ms, w.sleep_max * ms,
                 w.sleeps);
    char cores[48] = "";
    if (!g_class.empty()) snprintf(cores, sizeof(cores), "; E-cores %u of %u frames", w.efficient, w.frames);
    std::string c = CpuSpeed::Text(m), g = gpu.Text(m);
    LOGR("pacing: %s, %u title frames (%u expected); a frame: own work %.1f ms (at most %.1f; on a CPU about %.1f, "
         "waiting on the render thread %.1f, waiting on the GPU %.1f), pacing %.1f ms, late %.1f ms at most; %s%s; "
         "%s%s%s; timer %.2f ms; the game %s the foreground window",
         what, w.frames, w.rate, w.work_ns * ms / n, w.work_max * ms, tsc_ms > 0 ? w.cycles / tsc_ms / n : 0.0,
         w.wait_ns * ms / n, w.gpu_ns * ms / n, w.pace_ns * ms / n, w.late_max * ms, sleep, cores,
         c.empty() ? "CPU speed unknown" : c.c_str(), g.empty() ? "" : "; ", g.c_str(), TimerMs(),
         Foreground() ? "is" : "is not");
}

void Watch() {
    CpuSpeed cpu;
    cpu.Open();
    NvGpu gpu;
    gpu.Open();
    Machine machine[kWindows];
    constexpr auto kSampleEvery = std::chrono::milliseconds(250);
    // TSC ticks a millisecond, for the cycle count
    uint64_t tsc0 = __rdtsc();
    auto t0 = Clock::now();
    int seconds = 0, slow_run = 0;
    int64_t second = Second(t0);
    for (;;) {
        second++;
        auto due = g_t0 + std::chrono::seconds(second + kReportDelay);
        for (auto now = Clock::now(); now < due; now = Clock::now()) {
            std::this_thread::sleep_until(std::min(due, now + kSampleEvery));
            int64_t s = Second(Clock::now());
            Machine& m = machine[size_t(s) % kWindows];
            if (m.second != s) m = Machine{s};
            cpu.Sample(m);
            gpu.Sample(m);
        }
        Window w;
        {
            std::lock_guard lock(g_lock);
            Window& at = g_win[size_t(second - 1) % kWindows];
            w = at;
            at = Window{};
        }
        const Machine& in = machine[size_t(second - 1) % kWindows];
        const Machine& m = in.second == second - 1 ? in : Machine{};
        double tsc_ms = double(__rdtsc() - tsc0) / std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        seconds++;
        if (!w.rate) continue;  // unpaced: nothing to judge
        bool slow = w.frames < uint32_t(w.rate * kSlowShare);
        if (slow) {
            slow_run++;
            Report("a slow second", w, tsc_ms, m, gpu);
        } else if (slow_run) {
            char what[48];
            snprintf(what, sizeof(what), "back to rate after %d slow s", slow_run);
            Report(what, w, tsc_ms, m, gpu);
            slow_run = 0;
        } else if (seconds == kBaselineAfter) {
            Report("a normal second, to compare", w, tsc_ms, m, gpu);
        }
    }
}

}  // namespace

void Enter(uint32_t rate) {
    std::call_once(g_started, [] {
        MapCores();
        std::thread(Watch).detach();
    });
    auto now = Clock::now();
    uint64_t cycles = Cycles(), waits = Waits(), gpu = gpu::g_gpu_wait_total_ns.load(std::memory_order_relaxed);
    bool efficient = OnEfficiencyCore();
    if (t_have) {
        uint64_t work = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_leave).count());
        std::lock_guard lock(g_lock);
        Window& w = At(t_leave);
        w.rate = rate;
        w.frames++;
        w.efficient += efficient;
        w.work_ns += work;
        w.work_max = std::max(w.work_max, work);
        w.cycles += cycles - t_cycles;
        w.wait_ns += waits - t_waits;
        w.gpu_ns += gpu - t_gpu;
    }
    t_enter = now;
}

void Slept(std::chrono::nanoseconds took) {
    uint64_t ns = uint64_t(took.count());
    std::lock_guard lock(g_lock);
    Window& w = At(t_leave);
    w.sleeps++;
    w.sleep_ns += ns;
    w.sleep_min = std::min(w.sleep_min, ns);
    w.sleep_max = std::max(w.sleep_max, ns);
}

void Leave(std::chrono::nanoseconds late) {
    auto now = Clock::now();
    {
        std::lock_guard lock(g_lock);
        Window& w = At(t_leave);
        w.pace_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_enter).count());
        w.late_max = std::max(w.late_max, uint64_t(std::max<int64_t>(late.count(), 0)));
    }
    t_leave = now;
    t_cycles = Cycles();
    t_waits = Waits();
    t_gpu = gpu::g_gpu_wait_total_ns.load(std::memory_order_relaxed);
    t_have = true;
}

}  // namespace app::pacewatch
