// the host: window, message loop, crash dumps; the game is described by app::kGame
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <timeapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <thread>

#include <imgui.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "app/pace_watch.h"
#include "core/input.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/trace.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "gpu/capture.h"
#include "xdk/sound_capture.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace dispatch {
bool GuestFromHost(const void* host, uint32_t& guest, uint32_t& offset);  // cpu/dispatch.cpp
}

namespace app {

namespace {

HWND g_hwnd = nullptr;
constexpr UINT kApplyDisplay = WM_APP + 1, kOpenWindow = WM_APP + 2, kUpdateCursor = WM_APP + 3;
constexpr UINT_PTR kInputPumpTimer = 100;  // SDL's device state refreshes on this, the window thread
bool g_mode_changed = false;
bool g_cursor_hidden = false;  // our ShowCursor count on this window: true once the cursor is hidden here
void ApplyCursor();  // below, with the window offset from here
std::string g_monitor;  // the monitor setting the window was last placed by
bool g_apply_posted = false;  // a display apply is waiting in the queue or running

// names a crash address: the module it is in, and the guest function when it is recompiled code
void LogHostAddress(const char* label, const void* address) {
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCWSTR>(address), &module))
        return;
    wchar_t file[MAX_PATH]{};
    GetModuleFileNameW(module, file, MAX_PATH);
    const wchar_t* name = wcsrchr(file, L'\\');
    name = name ? name + 1 : file;
    size_t rva = size_t(reinterpret_cast<const uint8_t*>(address) - reinterpret_cast<const uint8_t*>(module));
    uint32_t guest = 0, offset = 0;
    if (dispatch::GuestFromHost(address, guest, offset))
        LOGE("  %s %ls+%zX (guest %08X+%X)", label, name, rva, guest, offset);
    else
        LOGE("  %s %ls+%zX", label, name, rva);
}

// crash dump in CrashDumps beside the exe
LONG WINAPI WriteCrashDump(EXCEPTION_POINTERS* e) {
    // the dump holds no guest memory: the guest registers and return addresses go to the log
    if (kernel::Thread* t = kernel::Current(); e && t && t->ctx) {
        auto* r = e->ExceptionRecord;
        LOGE("exception %08lX at %p on guest thread %X", r->ExceptionCode, r->ExceptionAddress, t->id);
        LogHostAddress("at", r->ExceptionAddress);
        if (void* frames[32]; USHORT n = CaptureStackBackTrace(0, 32, frames, nullptr)) {
            for (USHORT i = 0; i < n; i++) {
                char label[16];
                std::snprintf(label, sizeof(label), "host[%02u]", unsigned(i));
                LogHostAddress(label, frames[i]);
            }
        }
        if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
            uint64_t va = r->ExceptionInformation[1], g = uint64_t(reinterpret_cast<uintptr_t>(kernel::g_base));
            LOGE("  %s %llX, guest %08llX", r->ExceptionInformation[0] ? "write" : "read", (unsigned long long)va,
                 (unsigned long long)(va - g));
        }
        kernel::LogGuestStack(*t->ctx, 256);
    }
    auto dir = ExeDir() / "CrashDumps";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"%ls.%04u.%02u.%02u_%02u.%02u.%02u.dmp", kGame.name, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute,
             t.wSecond);
    HANDLE f = CreateFileW((dir / name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return EXCEPTION_CONTINUE_SEARCH;
    MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), e, FALSE};
    MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                      MINIDUMP_TYPE(MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
                                    MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory),
                      e ? &info : nullptr, nullptr, nullptr);
    CloseHandle(f);
    logx::Flush();
    return EXCEPTION_CONTINUE_SEARCH;
}

void DumpThreads() {
    // still set from the last F3: the title presents nothing, so no frame will take its state
    if (gpu::g_capture.exchange(true)) kernel::WriteState(gpu::CaptureFolder("hang_"));
    for (auto& t : kernel::Threads()) {
        if (!t->ctx) continue;
        LOGR("thread %X", t->id);
        kernel::LogGuestStack(*t->ctx, 32);
    }
}

MONITORINFOEXW WindowMonitorInfo() {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY), &mi);
    return mi;
}

RECT MonitorRect(const std::string& device) {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(static_cast<HMONITOR>(FindMonitor(device)), &mi);
    return mi.rcMonitor;
}

// only when the setting changed, so a window dragged to another monitor stays there
void FollowMonitorSetting() {
    std::string monitor;
    {
        std::lock_guard lock(UiLock());
        monitor = Get().monitor;
    }
    if (monitor == g_monitor) return;
    g_monitor = monitor;
    RECT r = MonitorRect(monitor);
    SetWindowPos(g_hwnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
}

// window thread only
void ApplyNow() {
    const Settings& s = Get();
    if (g_mode_changed) {
        ChangeDisplaySettingsExW(WindowMonitorInfo().szDevice, nullptr, nullptr, 0, nullptr);
        g_mode_changed = false;
    }
    FollowMonitorSetting();
    MONITORINFOEXW mi = WindowMonitorInfo();
    Mode out = Output();
    LONG_PTR visible = IsWindowVisible(g_hwnd) ? WS_VISIBLE : 0;  // a window held back for a splash or handover stays so
    DEVMODEW desktop{};
    desktop.dmSize = sizeof(desktop);
    EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &desktop);
    // the desktop's own size is no mode change: switching to it anyway blanks the screen for nothing
    if (s.display_mode == DisplayMode::Fullscreen && s.width && s.height &&
        (s.width != desktop.dmPelsWidth || s.height != desktop.dmPelsHeight)) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        dm.dmPelsWidth = s.width;
        dm.dmPelsHeight = s.height;
        dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT;
        g_mode_changed = ChangeDisplaySettingsExW(mi.szDevice, &dm, nullptr, CDS_FULLSCREEN, nullptr) == DISP_CHANGE_SUCCESSFUL;
        mi = WindowMonitorInfo();
    }
    if (s.display_mode == DisplayMode::Windowed) {
        RECT r{0, 0, LONG(out.width), LONG(out.height)};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        int w = r.right - r.left, h = r.bottom - r.top;
        const RECT& a = mi.rcWork;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, a.left + (a.right - a.left - w) / 2, a.top + (a.bottom - a.top - h) / 2, w, h,
                     SWP_FRAMECHANGED);
    } else {
        const RECT& m = mi.rcMonitor;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_POPUP | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED);
    }
    ApplyCursor();
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    {
        std::lock_guard lock(UiLock());
        if (ImGui::GetCurrentContext() && ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    }
    if (intptr_t result = 0; kGame.message && kGame.message(hwnd, msg, wp, lp, &result)) return result;
    // a key binding this press takes the key before ImGui sees it
    if ((msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) && !(lp & (1 << 30)) && OverlayOpen() && OverlayKey(uint16_t(wp))) return 0;
    // F10 toggles the settings window; it arrives as a system key, so take both forms
    if ((msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) && wp == VK_F10 && !(lp & (1 << 30))) {
        if (OverlayKey(VK_F10)) return 0;  // a binding takes the press
        ToggleOverlay();
        return 0;
    }
    if (msg == WM_SYSKEYUP && wp == VK_F10) return 0;  // keep Windows' menu handling away from F10
    switch (msg) {
        case WM_TIMER:
            if (wp == kInputPumpTimer) input::Pump();
            break;
        case WM_KEYDOWN:
        if (wp == VK_F3) DumpThreads();
            if (wp == VK_F4 && !(lp & (1 << 30))) gpu::trace::g_toggle = true;  // not on key repeat
            // F5 saves the rolling buffer, Ctrl+F5 turns it on or off
            if (wp == VK_F5 && !(lp & (1 << 30)))
                (GetKeyState(VK_CONTROL) & 0x8000 ? gpu::trace::g_ring_toggle : gpu::trace::g_ring_save) = true;
            if (wp == VK_F6 && !(lp & (1 << 30)) && dsound::g_toggle_capture) {
                dsound::g_toggle_capture();
                if (dsound::g_capture) kernel::WriteState(dsound::g_capture.Folder());
            }
            return 0;
        case WM_ACTIVATE:
            LOGR("window: %s", LOWORD(wp) == WA_INACTIVE ? "inactive" : "active");
            if (LOWORD(wp) == WA_INACTIVE) {
                // a changed display mode steps aside for the desktop, minimized, and comes back on return; not while
                // handing over to the next instance, which runs in the same mode
                if (g_mode_changed && !kernel::g_relaunching) {
                    ChangeDisplaySettingsExW(WindowMonitorInfo().szDevice, nullptr, nullptr, 0, nullptr);
                    g_mode_changed = false;
                    ShowWindow(hwnd, SW_MINIMIZE);
                }
            } else if (Get().display_mode == DisplayMode::Fullscreen && Get().width && Get().height && !g_mode_changed &&
                       IsWindowVisible(hwnd) && !g_apply_posted) {
                // once: restoring the window activates it again from inside the apply, and a second apply switched
                // the mode back and forth, after which presents were not taken for a while (the game stood still
                // until the next alt-tab)
                g_apply_posted = true;
                PostMessageW(hwnd, kApplyDisplay, 0, 0);
            }
            break;
        case kUpdateCursor:
            ApplyCursor();
            break;
        case kApplyDisplay:
            if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
            ApplyNow();
            g_apply_posted = false;
            return 0;
        case kOpenWindow:
            CloseSplash();
            if (wp) ApplyNow();
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            return 0;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            // hand the cursor back whatever we hid, so other windows are not left without one
            if (g_cursor_hidden) {
                while (ShowCursor(TRUE) < 0) {}
                g_cursor_hidden = false;
            }
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

std::filesystem::path ExeDir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    return std::filesystem::path(p).parent_path();
}

int Instance() {
    static const int n = [] {
        const wchar_t* p = std::wcsstr(GetCommandLineW(), L"--instance");
        return p ? std::max(0, std::min(8, _wtoi(p + 10))) : 0;
    }();
    return n;
}

void* Window() { return g_hwnd; }

bool Foreground() {
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    return pid == GetCurrentProcessId();
}

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() { PostMessageW(g_hwnd, kApplyDisplay, 0, 0); }

bool CursorVisible() {
    return OverlayOpen() || Get().display_mode == DisplayMode::Windowed;
}

void UpdateCursor() {
    if (g_hwnd) PostMessageW(g_hwnd, kUpdateCursor, 0, 0);
}

namespace {

// window thread: keep the counter balanced -- hide once, show once, and only ever for this window's own state.
// ImGui's own cursor handling (the arrow in windows, the drawn one with the overlay open) still runs per frame;
// a hidden cursor is one it cannot show either way, and opening the overlay clears the hide first.
void ApplyCursor() {
    bool want_visible = CursorVisible();
    if (want_visible == !g_cursor_hidden) return;
    if (want_visible) {
        while (ShowCursor(TRUE) < 0) {}
        g_cursor_hidden = false;
    } else {
        while (ShowCursor(FALSE) >= 0) {}
        g_cursor_hidden = true;
    }
}

}  // namespace
void OpenGameWindow(bool apply) { SendMessageW(g_hwnd, kOpenWindow, apply, 0); }

namespace {

// the game window's monitor's refresh rate, read again each second (a mode change, a move to another monitor); 0
// when unreadable
uint32_t RefreshRate() {
    static uint32_t rate = 0;
    static ULONGLONG next = 0;
    if (ULONGLONG now = GetTickCount64(); now >= next) {
        next = now + 1000;
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        DEVMODEW mode{};
        mode.dmSize = sizeof(mode);
        rate = GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY), &mi) &&
                       EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &mode) && mode.dmDisplayFrequency > 1
                   ? mode.dmDisplayFrequency
                   : 0;
    }
    return rate;
}

}  // namespace

namespace {
std::atomic<uint32_t> g_console_refresh{60};
std::atomic<uint32_t> g_monitor_refresh{0};
}  // namespace

uint32_t ConsoleRefresh() { return g_console_refresh.load(std::memory_order_relaxed); }
uint32_t MonitorRefresh() { return g_monitor_refresh.load(std::memory_order_relaxed); }
void SetConsoleRefresh(uint32_t hz) { g_console_refresh.store(hz, std::memory_order_relaxed); }

void Pace() {
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    g_monitor_refresh.store(RefreshRate(), std::memory_order_relaxed);
    // interpolated, the title keeps the console's rate and interp_fps_cap paces the frames drawn between
    uint32_t cap = Get().frame_interpolation ? kFpsCapConsole : Get().fps_cap;
    if (cap == kFpsCapRefresh) cap = RefreshRate();
    if (cap == kFpsCapConsole) cap = ConsoleRefresh();
    pacewatch::Enter(cap);
    auto now = clock::now();
    if (!cap) {
        next = now;
        pacewatch::Leave({});
        return;
    }
    auto period = std::chrono::nanoseconds(1000000000ull / cap);
    next += period;
    if (next < now - period) next = now;
    while (clock::now() + std::chrono::milliseconds(2) < next) {
        auto asleep = clock::now();
        Sleep(1);
        pacewatch::Slept(clock::now() - asleep);
    }
    while (clock::now() < next) std::this_thread::yield();
    pacewatch::Leave(clock::now() - next);
}

// XBE_TRACE_PLAY: a GPU trace played back without the game, in a window of the recording's size
int PlayTrace(HINSTANCE inst, const wchar_t* path) {
    gpu::trace::Reader probe;
    if (!probe.Open(path)) {
        LOGE("trace: could not read %ls", path);
        return 1;
    }
    const gpu::trace::Header h = probe.header();
    Settings& s = Get();  // as recorded, and not saved
    s.width = h.output_w;
    s.height = h.output_h;
    s.render_percent = h.render_percent;
    s.aniso = h.aniso;
    s.vsync = false;
    s.custom_textures = false;
    s.dump_textures = false;
    s.frame_interpolation = h.interp != 0;
    SetConsoleRefresh(h.console_hz);
    if (!mem::Init()) return 1;
    kernel::g_base = mem::Base();
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = inst;
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = kGame.name;
    RegisterClassExW(&wc);
    g_hwnd = CreateWindowExW(0, wc.lpszClassName, L"GPU trace", WS_POPUP | WS_VISIBLE, 0, 0, int(h.window_w),
                             int(h.window_h), nullptr, nullptr, inst, nullptr);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui_ImplWin32_Init(g_hwnd);
    // XBE_TRACE_RENDERER=d3d11|vulkan: played through that renderer; Direct3D 12 otherwise, as traces are recorded
    std::unique_ptr<gpu::Backend> backend;
    char name[16] = {};
    GetEnvironmentVariableA("XBE_TRACE_RENDERER", name, sizeof(name));
    if (!strcmp(name, "d3d11")) backend = gpu::CreateD3D11Backend();
    else if (!strcmp(name, "vulkan")) backend = gpu::CreateVulkanBackend();
    else backend = gpu::CreateBackend();
    if (!backend->Init(h.guest_w, h.guest_h)) return 1;
    int code = gpu::PlayTrace(std::move(backend), path);
    logx::Flush();
    return code;
}

}  // namespace app

namespace {

// on the setting's monitor; relaunched, where the previous instance's window was (kernel::Relaunch)
RECT StartRect() {
    RECT r = app::MonitorRect(app::Get().monitor);
    RECT from{};
    const wchar_t* p = std::wcsstr(GetCommandLineW(), L" --window ");
    if (p && swscanf(p + 10, L"%ld,%ld,%ld,%ld", &from.left, &from.top, &from.right, &from.bottom) == 4) r = from;
    return r;
}

// a sound capture dropped on the executable, empty for a normal start
std::filesystem::path DroppedCapture() {
    std::filesystem::path file;
    if (__argc == 2) file = __wargv[1];
    return file.extension() == dsound::kCaptureExtension ? file : std::filesystem::path();
}

int MixDropped(const std::filesystem::path& capture, const app::GameFiles& game) {
    std::filesystem::path mix;
    if (dsound::g_remix) mix = dsound::g_remix(capture, game.xbe);
    std::wstring text = L"The sound capture could not be mixed.";
    if (!mix.empty()) text = L"Saved " + mix.wstring();
    MessageBoxW(nullptr, text.c_str(), app::kGame.short_title, MB_OK);
    return mix.empty();
}

}  // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    SetUnhandledExceptionFilter(app::WriteCrashDump);
    std::signal(SIGABRT, [](int) { app::WriteCrashDump(nullptr); });
    timeBeginPeriod(1);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    // one log a session: a relaunch into another image carries on its predecessor's
    bool relaunched = std::wcsstr(GetCommandLineW(), L"--relaunched") != nullptr;
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    std::filesystem::path capture = DroppedCapture();
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched || !capture.empty());
    app::Load();
    if (app::kGame.init) app::kGame.init();
    if (const wchar_t* trace = _wgetenv(L"XBE_TRACE_PLAY"); trace && *trace) {
        int code = app::PlayTrace(inst, trace);
        TerminateProcess(GetCurrentProcess(), UINT(code));  // nothing of the game's to shut down
    }
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XBE);
    else if (capture.empty()) app::LogSystem();

    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    if (!capture.empty()) return MixDropped(capture, game);
    if (!app::PrepareGameCode(game)) return 1;

    bool splash = app::OpenSplash(), handover = app::StartHandover();

    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = app::WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = app::kGame.name;
    RegisterClassExW(&wc);
    app::g_monitor = app::Get().monitor;
    RECT start = StartRect();
    app::g_hwnd = CreateWindowExW(0, wc.lpszClassName, app::kGame.title, WS_POPUP, start.left, start.top,
                                  start.right - start.left, start.bottom - start.top, nullptr, nullptr, inst, nullptr);
    // behind a splash the window stays hidden until the game's first frame; handed over, it is set up hidden
    if (handover) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        ShowWindow(app::g_hwnd, SW_SHOW);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    ImGui_ImplWin32_Init(app::g_hwnd);

    input::Init();
    if (app::kGame.window) app::kGame.window(app::g_hwnd);
    std::wstring hdd = app::kGame.hdd ? app::kGame.hdd : L"hdd";
    if (app::Instance() > 1) hdd += std::to_wstring(app::Instance());
    if (app::Instance())
        SetWindowTextW(app::g_hwnd, (std::wstring(app::kGame.title) + L" [" + std::to_wstring(app::Instance()) + L"]").c_str());
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (app::ExeDir() / hdd).string())) {
        MessageBoxW(app::g_hwnd, L"The game failed to start, see the log in the logs folder.", app::kGame.short_title,
                    MB_ICONERROR);
        return 1;
    }
    // SDL's device state only moves on the window thread, so a timer drives it while the guest polls
    SetTimer(app::g_hwnd, app::kInputPumpTimer, 8, nullptr);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (dsound::g_capture) dsound::g_toggle_capture();
    if (app::g_mode_changed) ChangeDisplaySettingsW(nullptr, 0);
    logx::Flush();
    kernel::Shutdown(0);
}
