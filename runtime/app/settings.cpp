// the settings file beside the exe
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/audio.h"
#include "core/log.h"
#include "gpu/backend.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
const char* kMsaa[] = {"off", "msaa2", "msaa4", "msaa8"};
constexpr uint32_t kMsaaCount = 4;
const char* kAspects[] = {"auto", "4:3", "16:9"};
// by Renderer
const char* kRenderers[] = {"d3d11", "d3d12", "vulkan"};

// settings files before the renderer key had direct3d = 11 or 12
Renderer ParseRenderer(const toml::table& t, Renderer fallback) {
    std::string name = t["renderer"].value_or(std::string());
    for (uint32_t i = 0; i < std::size(kRenderers); i++) {
        if (name == kRenderers[i]) return Renderer(i);
    }
    if (auto old = t["direct3d"].value<int64_t>()) return *old == 11 ? Renderer::D3D11 : Renderer::D3D12;
    return fallback;
}

std::filesystem::path File() { return ExeDir() / kGame.settings; }

}  // namespace

// Wine and Proton run Vulkan natively and Direct3D through a translation layer
Renderer DefaultRenderer() {
    if (GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version")) return Renderer::Vulkan;
    return gpu::D3D12Supported() ? Renderer::D3D12 : Renderer::D3D11;
}

Settings& Get() {
    static Settings s;
    return s;
}

void Load() {
    Settings& s = Get();
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
    for (uint32_t i = 0; i < 3; i++)
        if (mode == kModes[i]) s.display_mode = DisplayMode(i);
    s.width = t["width"].value_or(s.width);
    s.height = t["height"].value_or(s.height);
    s.render_percent = t["render_percent"].value_or(s.render_percent);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.vsync = t["vsync"].value_or(s.vsync);
    s.frame_interpolation = t["frame_interpolation"].value_or(s.frame_interpolation);
    s.interp_fps_cap = t["interp_fps_cap"].value_or(s.interp_fps_cap);
    s.steady_interpolation = t["steady_interpolation"].value_or(s.steady_interpolation);
    if (const char* v = std::getenv("XBE_INTERP_CLOCK")) s.steady_interpolation = std::string(v) == "steady";
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    std::string msaa = t["msaa"].value_or(std::string(kMsaa[std::min(s.msaa, 3u)]));
    for (uint32_t i = 0; i < kMsaaCount; i++)
        if (msaa == kMsaa[i]) s.msaa = i;
    s.smaa = t["smaa"].value_or(s.smaa);
    s.fsr = t["fsr"].value_or(s.fsr);
    s.taa = t["taa"].value_or(s.taa);
    s.renderer = ParseRenderer(t, s.renderer);
    s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
    s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
    s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
    s.join_ip = t["join_ip"].value_or(s.join_ip);
    s.trace_ring = t["trace_ring"].value_or(s.trace_ring);
    s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
    s.mute_in_background = t["mute_in_background"].value_or(s.mute_in_background);
    s.monitor = t["monitor"].value_or(s.monitor);
    std::string aspect = t["aspect_ratio"].value_or(std::string(kAspects[std::min(s.aspect, 2u)]));
    for (uint32_t i = 0; i < 3; i++)
        if (aspect == kAspects[i]) s.aspect = i;
    s.show_fps = t["show_fps"].value_or(s.show_fps);
    s.keyboard = t["keyboard"].value_or(s.keyboard);
    s.background_input = t["background_input"].value_or(s.background_input);
    s.language = t["language"].value_or(s.language);
    for (uint32_t i = 0; i < 2; i++) {
        std::string side = i ? "right_stick_" : "left_stick_";
        s.stick_deadzone[i] = std::min<uint32_t>(t[side + "deadzone"].value_or(s.stick_deadzone[i]), 50);
        s.stick_sensitivity[i] = std::clamp<uint32_t>(t[side + "sensitivity"].value_or(s.stick_sensitivity[i]), 25, 300);
    }
    if (const toml::table* keys = t["keys"].as_table())
        for (auto&& [id, value] : *keys) {
            int control = -1;
            for (int i = 0; i < kControls; i++)
                if (id.str() == kControlNames[i]) control = i;
            const toml::array* a = value.as_array();
            if (control >= 0 && a)
                for (size_t i = 0; i < 2 && i < a->size(); i++) {
                    uint16_t vk = KeyFromName((*a)[i].value_or(std::string()));
                    s.keys[control][i] = vk < 256 ? vk : 0;  // an unrecognised name binds nothing, never a stray code
                }
        }
    if (const toml::table* pad = t["gamepad"].as_table())
        for (auto&& [id, value] : *pad) {
            int control = -1, from = -1;
            for (int i = 0; i < 16; i++) {
                if (id.str() == kControlNames[i]) control = i;
                if (value.value_or(std::string()) == kControlNames[i]) from = i;
            }
            if (control >= 0 && from >= 0) s.pad_map[control] = uint32_t(from);
        }
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
    audio::SetOutputMode(s.audio_output);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    toml::table t{{"display_mode", kModes[uint32_t(s.display_mode)]},
                  {"width", int64_t(s.width)},
                  {"height", int64_t(s.height)},
                  {"render_percent", int64_t(s.render_percent)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"vsync", s.vsync},
                  {"frame_interpolation", s.frame_interpolation},
                  {"interp_fps_cap", int64_t(s.interp_fps_cap)},
                  {"steady_interpolation", s.steady_interpolation},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"msaa", kMsaa[std::min(s.msaa, 3u)]},
                  {"smaa", s.smaa},
                  {"fsr", s.fsr},
                  {"taa", s.taa},
                  {"renderer", kRenderers[uint32_t(s.renderer)]},
                  {"custom_textures", s.custom_textures},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"join_ip", s.join_ip},
                  {"audio_output", int64_t(s.audio_output)},
                  {"mute_in_background", s.mute_in_background},
                  {"monitor", int64_t(s.monitor)},
                  {"aspect_ratio", kAspects[std::min(s.aspect, 2u)]},
                  {"show_fps", s.show_fps},
                  {"language", int64_t(s.language)},
                  {"keyboard", s.keyboard},
                  {"background_input", s.background_input},
                  {"left_stick_deadzone", int64_t(s.stick_deadzone[0])},
                  {"right_stick_deadzone", int64_t(s.stick_deadzone[1])},
                  {"left_stick_sensitivity", int64_t(s.stick_sensitivity[0])},
                  {"right_stick_sensitivity", int64_t(s.stick_sensitivity[1])},
                  {"trace_ring", s.trace_ring}};
    toml::table keys;
    for (int i = 0; i < kControls; i++)
        keys.insert(kControlNames[i], toml::array{std::string(KeyName(s.keys[i][0])), std::string(KeyName(s.keys[i][1]))});
    t.insert("keys", keys);
    toml::table pad;
    for (int i = 0; i < 16; i++)
        if (s.pad_map[i] != uint32_t(i) && s.pad_map[i] < 16) pad.insert(kControlNames[i], kControlNames[s.pad_map[i]]);
    if (!pad.empty()) t.insert("gamepad", pad);
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

// written beside the real file and renamed over it, so a crash mid save keeps the old settings
void Save() {
    std::filesystem::path tmp = File();
    tmp += ".tmp";
    std::ofstream f(tmp);
    f << Table() << "\n";
    f.close();
    if (f) MoveFileExW(tmp.c_str(), File().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

Mode Desktop() {
    HMONITOR mon = static_cast<HMONITOR>(Monitor());
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
}

Mode Output() {
    const Settings& s = Get();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

// Output for every frame: the desktop mode lookup reads the registry, so it runs again only when the resolution
// setting or the window's monitor changes
Mode CachedOutput() {
    struct Key {
        uint32_t width;
        uint32_t height;
        HMONITOR monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.width, s.height, MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY)};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

// asked per frame and per HUD quad: CachedOutput costs a monitor lookup, the registry only on a change
bool Widescreen() {
    // the aspect choice the title booted with: it reads its TV setting once, so a change in play applies at the next
    // start (the screen's own shape, in auto, stays live as the resolution does)
    static const uint32_t choice = std::min(Get().aspect, 2u);
    if (choice == 1) return false;
    if (choice == 2) return true;
    Mode m = CachedOutput();
    return m.width * 2 >= m.height * 3;  // 3:2 or wider
}


namespace {

std::vector<HMONITOR> MonitorList() {
    std::vector<HMONITOR> list;
    EnumDisplayMonitors(nullptr, nullptr, [](HMONITOR mon, HDC, RECT*, LPARAM lp) {
        static_cast<std::vector<HMONITOR>*>(reinterpret_cast<void*>(lp))->push_back(mon);
        return TRUE;
    }, reinterpret_cast<LPARAM>(&list));
    return list;
}

}  // namespace

void* Monitor() {
    uint32_t n = Get().monitor;
    if (n) {
        std::vector<HMONITOR> list = MonitorList();
        if (n <= list.size()) return list[n - 1];
    }
    return MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
}

std::vector<std::string> Monitors() {
    std::vector<std::string> names;
    for (HMONITOR mon : MonitorList()) {
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        GetMonitorInfoW(mon, &mi);
        DISPLAY_DEVICEW dd{};
        dd.cb = sizeof(dd);
        std::wstring name = EnumDisplayDevicesW(mi.szDevice, 0, &dd, 0) ? dd.DeviceString : mi.szDevice;
        int w = mi.rcMonitor.right - mi.rcMonitor.left, h = mi.rcMonitor.bottom - mi.rcMonitor.top;
        std::string text(name.begin(), name.end());  // device names are ASCII
        names.push_back(std::to_string(names.size() + 1) + ": " + text + " (" + std::to_string(w) + " x " +
                        std::to_string(h) + (mi.dwFlags & MONITORINFOF_PRIMARY ? ", primary)" : ")"));
    }
    return names;
}

// a key's name in the settings file (and the window): a letter or digit is itself, the rest are named
const char* KeyName(uint16_t vk) {
    struct Named {
        uint16_t vk;
        const char* name;
    };
    static constexpr Named kNamed[] = {{0x08, "Back"}, {0x09, "Tab"}, {0x0D, "Return"}, {0x1B, "Escape"},
                                       {0x20, "Space"}, {0x25, "Left"}, {0x26, "Up"}, {0x27, "Right"}, {0x28, "Down"},
                                       {0x2C, "Print"}, {0x2D, "Insert"}, {0x2E, "Delete"}, {0x24, "Home"}, {0x23, "End"},
                                       {0x21, "PageUp"}, {0x22, "PageDown"}, {0x10, "Shift"}, {0xA0, "LShift"}, {0xA1, "RShift"},
                                       {0x11, "Ctrl"}, {0xA2, "LCtrl"}, {0xA3, "RCtrl"}, {0x12, "Alt"}, {0xA4, "LAlt"}, {0xA5, "RAlt"}};
    for (const Named& n : kNamed)
        if (n.vk == vk) return n.name;
    if (vk >= 0x70 && vk <= 0x7B) {  // F1..F12
        static const char* kF[] = {"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"};
        return kF[vk - 0x70];
    }
    if (vk >= 256) return "";  // a hand-edited file's stray value must never index past the tables
    if (vk > 32 && vk < 127) {
        static const std::array<std::string, 128> kChars = [] {
            std::array<std::string, 128> a;
            for (int i = 33; i < 127; i++) a[i] = std::string(1, char(i));
            return a;
        }();
        return kChars[vk].c_str();
    }
    return "";
}

uint16_t KeyFromName(const std::string& name) {
    if (name.size() == 1) return uint16_t(uint8_t(name[0]));
    for (uint16_t vk = 1; vk < 256; vk++)
        if (std::string(KeyName(vk)) == name) return vk;
    return 0;
    Mode m = CachedOutput();
    return m.width * 2 >= m.height * 3;  // 3:2 or wider
}

float RenderScale(uint32_t guest_height) {
    float h = CachedOutput().height * (Get().render_percent / 100.0f);
    return guest_height ? std::max(h / guest_height, 0.1f) : 1.0f;
}

}  // namespace app
