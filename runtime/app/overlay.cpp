// the in-game settings window, F1: display, graphics, the game's own options and controls. Changes are saved to the
// settings file at once; display mode, resolution and render scale apply at once, aspect at the next start.
// A section list on the left and one full-width row per setting, in classic Steam's dark olive. Made for a controller:
// LB/RB change section, up/down rows, left/right change a row's value, A presses, Y clears a binding, B or Start closes.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#define IMGUI_DEFINE_MATH_OPERATORS
#include <imgui.h>
#include <imgui_internal.h>

#include "app/app.h"
#include "app/classic_theme.h"
#include "core/input.h"
#include "core/log.h"

namespace app {

namespace {


std::atomic<bool> g_open{false};
// a key binding waiting for its key: the input and the slot, -1 none
std::atomic<int> g_bind_control{-1}, g_bind_slot{0};

// the frame counter shares the style
using namespace classic;
constexpr ImGuiKey kClearKey = ImGuiKey_GamepadBack;  // a controller's Y, see FeedPad
constexpr float kBaseFont = 15;  // pixels at 720 lines; the window scales with the screen

ImFont* g_bold = nullptr;
ImGuiStyle g_style;
float g_scale = 0;
const char* g_help = nullptr;   // the selected row's line for the footer
bool g_focus_first = false;     // select the page's first row
bool g_prompt_clear = false;    // the selected row is a binding: the footer offers Y
bool g_prompt_change = false;   // the selected row changes with left and right

void Theme() {
    ImGuiStyle s;
    s.WindowPadding = ImVec2(0, 0);
    s.FramePadding = ImVec2(8, 4);
    s.ItemSpacing = ImVec2(6, 2);
    s.ItemInnerSpacing = ImVec2(6, 4);
    s.CellPadding = ImVec2(4, 1);
    s.ScrollbarSize = 14;
    s.GrabMinSize = 12;
    s.DisplaySafeAreaPadding = ImVec2(0, 0);
    Apply(s);
    g_style = s;
}

// the type and the spacing follow the screen; the first frame sets the style up
void Scale() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float k = std::max(1.0f, vp->WorkSize.y / 720.0f);
    ImGuiIO& io = ImGui::GetIO();
    io.FontGlobalScale = kBaseFont * k / io.Fonts->Fonts[0]->FontSize;
    if (k == g_scale) return;
    if (!g_scale) Theme();
    g_scale = k;
    ImGuiStyle s = g_style;
    s.ScaleAllSizes(k);
    ImGui::GetStyle() = s;
}

void SetHelp(const char* help) { g_help = help; }

// the arrows on any of a controller or the keyboard, repeating while held; held a second a press counts for `fast`
int LeftRight(bool repeat, int fast = 1) {
    int dir = 0;
    float held = 0;
    auto press = [&](ImGuiKey key, int d) {
        if (ImGui::IsKeyPressed(key, repeat)) dir = d;
        if (ImGui::IsKeyDown(key)) held = std::max(held, ImGui::GetKeyData(key)->DownDuration);
    };
    press(ImGuiKey_LeftArrow, -1), press(ImGuiKey_GamepadDpadLeft, -1);
    press(ImGuiKey_RightArrow, 1), press(ImGuiKey_GamepadDpadRight, 1);
    return held > 1 ? dir * fast : dir;
}

// one setting's row: the label on the left, the value's area on the right half; selected, it takes the accent
struct Row {
    ImRect rect, value;
    bool pressed, hovered, selected;
    ImU32 text;
};

Row RowBegin(const char* label, const char* help) {
    float w = ImGui::GetContentRegionAvail().x;
    float h = ImGui::GetFrameHeight() + ImGui::GetFontSize() * 0.3f;
    ImVec2 pos = ImGui::GetCursorScreenPos();
    Row r;
    r.pressed = ImGui::InvisibleButton(label, ImVec2(w, h));
    r.hovered = ImGui::IsItemHovered();
    r.selected = ImGui::IsItemFocused();
    if (g_focus_first) {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
        g.NavDisableHighlight = false;
        g_focus_first = false;
        r.selected = true;
    }
    r.rect = ImRect(pos, ImVec2(pos.x + w, pos.y + h));
    float pad = ImGui::GetStyle().FramePadding.x;
    r.value = ImRect(ImVec2(pos.x + w * 0.5f, pos.y + 2), ImVec2(pos.x + w - pad, pos.y + h - 2));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (r.selected) dl->AddRectFilled(r.rect.Min, r.rect.Max, kSelect);
    else if (r.hovered) dl->AddRectFilled(r.rect.Min, r.rect.Max, kHover);
    r.text = r.selected ? kWhite : kText;
    const char* end = ImGui::FindRenderedTextEnd(label);
    dl->AddText(ImVec2(pos.x + pad, pos.y + (h - ImGui::GetFontSize()) * 0.5f), r.text, label, end);
    if (r.selected || r.hovered) SetHelp(help);
    return r;
}

// a sunken field, as the value of a row
void Field(const ImRect& r) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(r.Min, r.Max, kField);
    dl->AddLine(r.Min, ImVec2(r.Max.x, r.Min.y), kDark);
    dl->AddLine(r.Min, ImVec2(r.Min.x, r.Max.y), kDark);
    dl->AddLine(ImVec2(r.Min.x, r.Max.y - 1), ImVec2(r.Max.x, r.Max.y - 1), kLight);
    dl->AddLine(ImVec2(r.Max.x - 1, r.Min.y), ImVec2(r.Max.x - 1, r.Max.y), kLight);
}

void ValueText(const Row& r, const char* text, float align = 0.5f) {
    ImVec2 size = ImGui::CalcTextSize(text);
    ImVec2 pos(r.value.Min.x + (r.value.GetWidth() - size.x) * align, r.value.Min.y + (r.value.GetHeight() - size.y) * 0.5f);
    ImGui::GetWindowDrawList()->AddText(ImVec2(std::max(pos.x, r.value.Min.x), pos.y), kText, text);
}

bool RowCheck(const char* label, bool* v, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    bool changed = r.pressed;
    if (r.selected) g_prompt_change = true;
    if (r.selected && LeftRight(false)) changed = true;
    if (changed) *v = !*v;
    Field(r.value);
    ValueText(r, *v ? "On" : "Off");
    return changed;
}

// short lists only: each step applies at once, and a held arrow does not repeat
bool RowChoice(const char* label, int* v, const char* const* names, int n, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    int step = 0;
    if (r.pressed) step = ImGui::GetIO().MousePos.x < r.value.GetCenter().x && ImGui::GetIO().MousePos.x >= r.value.Min.x ? -1 : 1;
    if (r.selected) {
        g_prompt_change = true;
        if (int d = LeftRight(false)) step = d;
    }
    if (step) *v = (*v + step + n) % n;
    Field(r.value);
    ValueText(r, names[std::clamp(*v, 0, n - 1)]);
    float pad = ImGui::GetStyle().FramePadding.x;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float y = r.value.Min.y + (r.value.GetHeight() - ImGui::GetFontSize()) * 0.5f;
    dl->AddText(ImVec2(r.value.Min.x + pad, y), kAccent, "<");
    dl->AddText(ImVec2(r.value.Max.x - pad - ImGui::CalcTextSize(">").x, y), kAccent, ">");
    return step != 0;
}

bool RowSlider(const char* label, int* v, int lo, int hi, int step, const char* suffix = "", const char* help = nullptr) {
    Row r = RowBegin(label, help);
    bool active = ImGui::IsItemActive();
    int was = *v;
    ImGuiIO& io = ImGui::GetIO();
    if (active && ImGui::GetCurrentContext()->ActiveIdSource == ImGuiInputSource_Mouse && io.MouseClickedPos[0].x >= r.value.Min.x) {
        float t = std::clamp((io.MousePos.x - r.value.Min.x) / r.value.GetWidth(), 0.0f, 1.0f);
        *v = std::clamp(lo + int(std::lround(t * (hi - lo) / step)) * step, lo, hi);
    }
    if (r.selected) {
        g_prompt_change = true;
        if (int d = LeftRight(true, 5)) *v = std::clamp(*v + d * step, lo, hi);
    }
    Field(r.value);
    float t = hi > lo ? std::clamp(float(*v - lo) / float(hi - lo), 0.0f, 1.0f) : 0;
    ImRect bar(r.value.Min + ImVec2(1, 1), r.value.Max - ImVec2(1, 1));
    ImGui::GetWindowDrawList()->AddRectFilled(bar.Min, ImVec2(bar.Min.x + bar.GetWidth() * t, bar.Max.y), r.selected ? kSelect : kHead);
    ValueText(r, (std::to_string(*v) + suffix).c_str());
    return *v != was;
}

// a value with no set range: left and right step it, pressing the row types it
bool RowNumber(const char* label, uint32_t* v, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    if (r.pressed) ImGui::OpenPopup(label);
    bool changed = false;
    if (r.selected) {
        g_prompt_change = true;
        if (int d = LeftRight(true, 10)) {
            *v = uint32_t(std::max(int64_t(*v) + d, int64_t(0)));
            changed = true;
        }
    }
    Field(r.value);
    ValueText(r, std::to_string(*v).c_str());
    ImGui::SetNextWindowPos(ImVec2(r.value.Min.x, r.value.Max.y));
    ImGui::SetNextWindowSize(ImVec2(r.value.GetWidth(), 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6, 6));
    if (ImGui::BeginPopup(label)) {
        int n = int(*v);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(-1);
        if (ImGui::InputInt("##number", &n)) {
            *v = uint32_t(std::max(n, 0));
            changed = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
    return changed;
}

// a long list, or one a step at a time would be costly (a monitor, a resolution): pressing the row opens it. Between
// RowListBegin returning true and ImGui::EndPopup, one ListItem per entry
bool RowListBegin(const char* label, const char* current, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    if (r.pressed) ImGui::OpenPopup(label);
    Field(r.value);
    ValueText(r, current);
    ImGui::GetWindowDrawList()->AddText(ImVec2(r.value.Max.x - ImGui::GetStyle().FramePadding.x - ImGui::CalcTextSize("v").x,
                                               r.value.Min.y + (r.value.GetHeight() - ImGui::GetFontSize()) * 0.5f),
                                        kAccent, "v");
    ImGui::SetNextWindowPos(ImVec2(r.value.Min.x, r.value.Max.y));
    ImGui::SetNextWindowSizeConstraints(ImVec2(r.value.GetWidth(), 0), ImVec2(r.value.GetWidth(), ImGui::GetFontSize() * 18));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImGui::GetStyle().FramePadding);
    bool open = ImGui::BeginPopup(label);
    ImGui::PopStyleVar();
    return open;
}

bool ListItem(const char* name, bool chosen) {
    bool picked = ImGui::Selectable(name, chosen);
    if (chosen) ImGui::SetItemDefaultFocus();
    return picked;
}

enum class Bind { None, Press, Clear };

// a binding's row: press it to bind; Y, Delete, a right click or the x at its end clears it
Bind RowBind(const char* label, const std::string& value, bool waiting, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    Bind out = Bind::None;
    float x = ImGui::CalcTextSize("x").x + ImGui::GetStyle().FramePadding.x * 2;
    if (r.pressed) out = ImGui::GetIO().MousePos.x >= r.value.Max.x - x && ImGui::GetIO().MouseReleased[0] ? Bind::Clear : Bind::Press;
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) out = Bind::Clear;
    if (r.selected) {
        g_prompt_clear = true;
        if (ImGui::IsKeyPressed(kClearKey, false) || ImGui::IsKeyPressed(ImGuiKey_Delete, false)) out = Bind::Clear;
    }
    Field(r.value);
    ValueText(r, value.c_str());
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (waiting) dl->AddRect(r.value.Min, r.value.Max, kAccent);
    dl->AddText(ImVec2(r.value.Max.x - x + ImGui::GetStyle().FramePadding.x, r.value.Min.y + (r.value.GetHeight() - ImGui::GetFontSize()) * 0.5f), kDim, "x");
    return out;
}

// a value other settings decide for now: shown dimmed, its help saying why, and not changed here
void RowFixed(const char* label, const char* value, const char* help) {
    Row r = RowBegin(label, help);
    Field(r.value);
    ImVec2 size = ImGui::CalcTextSize(value);
    ImGui::GetWindowDrawList()->AddText(r.value.GetCenter() - size * 0.5f, kDim, value);
}

bool RowButton(const char* label, const char* value = nullptr, const char* help = nullptr) {
    Row r = RowBegin(label, help);
    if (value) ValueText(r, value, 1.0f);
    return r.pressed;
}

// a live reading, not selectable: the label and a bar
void RowMeter(const char* label, float fraction, const char* text) {
    float h = ImGui::GetFrameHeight();
    float w = ImGui::GetContentRegionAvail().x;
    ImVec2 pos = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(w, h));
    float pad = ImGui::GetStyle().FramePadding.x;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddText(ImVec2(pos.x + pad, pos.y + (h - ImGui::GetFontSize()) * 0.5f), kDim, label);
    ImRect bar(ImVec2(pos.x + w * 0.5f, pos.y + 2), ImVec2(pos.x + w - pad, pos.y + h - 2));
    Field(bar);
    dl->AddRectFilled(bar.Min + ImVec2(1, 1), ImVec2(bar.Min.x + 1 + (bar.GetWidth() - 2) * std::clamp(fraction, 0.0f, 1.0f), bar.Max.y - 1), kHead);
    ImVec2 size = ImGui::CalcTextSize(text);
    dl->AddText(ImVec2(bar.GetCenter().x - size.x * 0.5f, bar.GetCenter().y - size.y * 0.5f), kText, text);
}

void Section(const char* title) {
    ImGui::Dummy(ImVec2(0, ImGui::GetFontSize() * 0.4f));
    float pad = ImGui::GetStyle().FramePadding.x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    if (g_bold) ImGui::PushFont(g_bold);
    ImGui::TextColored(Col(kAccent), "%s", title);
    if (g_bold) ImGui::PopFont();
    ImVec2 pos = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddLine(pos, ImVec2(pos.x + w, pos.y), kDark);
    dl->AddLine(ImVec2(pos.x, pos.y + 1), ImVec2(pos.x + w, pos.y + 1), kLight & 0x60ffffff);
    ImGui::Dummy(ImVec2(0, 3));
}

void Note(const char* text) {
    float pad = ImGui::GetStyle().FramePadding.x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    ImGui::PushStyleColor(ImGuiCol_Text, kDim);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - pad);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
}


// the monitor's modes, widest first, each size once
std::vector<Mode> Modes() {
    std::vector<Mode> modes;
    HMONITOR mon = static_cast<HMONITOR>(Monitor());
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) return modes;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    for (DWORD i = 0; EnumDisplaySettingsW(mi.szDevice, i, &dm); i++) {
        if (dm.dmBitsPerPel < 32 || dm.dmPelsHeight < 480) continue;
        Mode m{dm.dmPelsWidth, dm.dmPelsHeight};
        if (std::none_of(modes.begin(), modes.end(), [&](const Mode& o) { return o.width == m.width && o.height == m.height; }))
            modes.push_back(m);
    }
    std::sort(modes.begin(), modes.end(), [](const Mode& a, const Mode& b) {
        return a.width != b.width ? a.width > b.width : a.height > b.height;
    });
    return modes;
}

void Display(Settings& s) {
    bool changed = false;
    static std::vector<std::string> monitors = Monitors();
    if (monitors.size() > 1) {
        std::string current = s.monitor && s.monitor <= monitors.size() ? monitors[s.monitor - 1] : "Primary display";
        if (RowListBegin("Monitor", current.c_str())) {
            if (ListItem("Primary display", s.monitor == 0)) {
                s.monitor = 0;
                changed = true;
            }
            for (uint32_t i = 0; i < monitors.size(); i++)
                if (ListItem(monitors[i].c_str(), s.monitor == i + 1)) {
                    s.monitor = i + 1;
                    changed = true;
                }
            ImGui::EndPopup();
        }
    }
    const char* modes[] = {"Fullscreen", "Borderless window", "Window"};
    int mode = int(s.display_mode);
    if (RowChoice("Display mode", &mode, modes, 3)) {
        s.display_mode = DisplayMode(mode);
        changed = true;
    }
    static uint32_t list_monitor = ~0u;
    static std::vector<Mode> list;
    if (list_monitor != s.monitor) list = Modes(), list_monitor = s.monitor;
    // a window may be any size: common 16:10 and 16:9 ones that fit the monitor join its own modes (a 16:10 window on a
    // 16:9 or ultrawide monitor, to try a Steam Deck's shape)
    std::vector<Mode> shown = list;
    if (s.display_mode == DisplayMode::Windowed && !list.empty()) {
        uint32_t most_w = 0, most_h = 0;
        for (const Mode& m : list) most_w = std::max(most_w, m.width), most_h = std::max(most_h, m.height);
        static const Mode kWindowSizes[] = {{2560, 1600}, {2560, 1440}, {1920, 1200}, {1920, 1080}, {1680, 1050},
                                            {1600, 900},  {1440, 900},  {1280, 800},  {1280, 720}};
        for (const Mode& m : kWindowSizes)
            if (m.width <= most_w && m.height <= most_h &&
                std::none_of(shown.begin(), shown.end(), [&](const Mode& o) { return o.width == m.width && o.height == m.height; }))
                shown.push_back(m);
        std::sort(shown.begin(), shown.end(), [](const Mode& a, const Mode& b) {
            return a.width != b.width ? a.width > b.width : a.height > b.height;
        });
    }
    std::string current = s.width && s.height ? std::to_string(s.width) + " x " + std::to_string(s.height) : "Desktop";
    if (RowListBegin("Resolution", current.c_str())) {
        if (ListItem("Desktop", !s.width)) {
            s.width = s.height = 0;
            changed = true;
        }
        for (const Mode& m : shown) {
            std::string name = std::to_string(m.width) + " x " + std::to_string(m.height);
            if (ListItem(name.c_str(), s.width == m.width && s.height == m.height)) {
                s.width = m.width;
                s.height = m.height;
                changed = true;
            }
        }
        ImGui::EndPopup();
    }
    if (changed) {
        Save();
        ApplyDisplay();
    }
    int aspect = int(s.aspect % 3);
    const char* aspects[] = {"From the screen's shape", "4:3", "16:9 (widescreen)"};
    const char* aspect_help = "Applies at the next start (the game reads its TV setting when it boots).";
    if (RowChoice("Aspect ratio", &aspect, aspects, 3, aspect_help)) {
        s.aspect = uint32_t(aspect);
        Save();
    }
    int rend = int(s.renderer);
    const char* renders[] = {"Direct3D 11", "Direct3D 12", "Vulkan"};
    if (RowChoice("Renderer", &rend, renders, 3,
                  "The graphics renderer; applies at the next start. One that fails to start gives way to the others.")) {
        s.renderer = Renderer(rend);
        Save();
    }
}

void Graphics(Settings& s) {
    const int percents[] = {50, 75, 100, 125, 150, 175, 200};
    const char* percent_names[] = {"50%", "75%", "100%", "125%", "150%", "175%", "200%"};
    int p = 2;
    for (int i = 0; i < 7; i++)
        if (int(s.render_percent) == percents[i]) p = i;
    if (RowChoice("Render resolution", &p, percent_names, 7, "Percent of the output height; applies at once.")) {
        s.render_percent = uint32_t(percents[p]);
        Save();
    }
    if (s.renderer != Renderer::D3D12) {
        RowFixed("Frame interpolation", "Off", "Direct3D 12 only: the other renderers present the game's frames as they are.");
    } else if (RowCheck("Frame interpolation", &s.frame_interpolation,
                        "Frames drawn between the title's at the monitor's refresh; applies at once.")) {
        Save();
    }
    {
        std::vector<uint32_t> icaps = {kFpsCapRefresh, 60, 120, 144, 240, 0};
        std::vector<std::string> inames = {"Refresh rate", "60", "120", "144", "240", "Unlimited"};
        // a value from settings.toml the list lacks: shown as itself until another is picked
        if (std::find(icaps.begin(), icaps.end(), s.interp_fps_cap) == icaps.end()) {
            icaps.push_back(s.interp_fps_cap);
            inames.push_back(std::to_string(s.interp_fps_cap));
        }
        std::vector<const char*> icnames;
        for (const auto& n : inames) icnames.push_back(n.c_str());
        int ic = int(std::find(icaps.begin(), icaps.end(), s.interp_fps_cap) - icaps.begin());
        if (!s.frame_interpolation || s.renderer != Renderer::D3D12)
            RowFixed("Interpolated FPS limit", icnames[ic], "Applies only with frame interpolation on, on Direct3D 12.");
        else if (RowChoice("Interpolated FPS limit", &ic, icnames.data(), int(icnames.size()),
                           "Paces the frames drawn between the game's; Refresh rate is the usual choice.")) {
            s.interp_fps_cap = icaps[ic];
            Save();
        }
    }
    if (!s.frame_interpolation || s.renderer != Renderer::D3D12) {
        RowFixed("Steady interpolation", s.steady_interpolation ? "On" : "Off",
                 "Applies only with frame interpolation on, on Direct3D 12.");
    } else if (RowCheck("Steady interpolation", &s.steady_interpolation,
                        "Times the frames drawn between on a steady clock rather than each game frame's arrival, so "
                        "motion steps evenly; applies at once.")) {
        Save();
    }
    if (RowCheck("Vertical sync", &s.vsync)) Save();
    // fps_cap paces the title itself, and only without interpolation: a title that counts time in frames runs
    // faster at anything but the console's rate
    {
        std::string console = "Console (" + std::to_string(ConsoleRefresh()) + ")";
        if (s.frame_interpolation) {
            RowFixed("Max frame rate", console.c_str(), "Frame interpolation keeps the game at Console; this applies with it off.");
        } else {
            std::vector<uint32_t> caps = {kFpsCapConsole, 60, 144, 0};
            std::vector<std::string> names = {console, "60", "144", "Unlimited"};
            // a value from settings.toml the list lacks: shown as itself until another is picked
            if (std::find(caps.begin(), caps.end(), s.fps_cap) == caps.end()) {
                caps.push_back(s.fps_cap);
                names.push_back(s.fps_cap == kFpsCapRefresh ? "Refresh rate" : std::to_string(s.fps_cap));
            }
            std::vector<const char*> cnames;
            for (const auto& n : names) cnames.push_back(n.c_str());
            int c = int(std::find(caps.begin(), caps.end(), s.fps_cap) - caps.begin());
            if (RowChoice("Max frame rate", &c, cnames.data(), int(cnames.size()),
                          "The game's speed: it counts time in frames, so only Console plays at the real pace.")) {
                s.fps_cap = caps[c];
                Save();
            }
        }
    }
    const int anisos[] = {0, 2, 4, 8, 16};
    const char* aniso_names[] = {"As the game asks", "2x", "4x", "8x", "16x"};
    int a = 0;
    for (int i = 0; i < 5; i++)
        if (int(s.aniso) == anisos[i]) a = i;
    if (RowChoice("Anisotropic filtering", &a, aniso_names, 5)) {
        s.aniso = uint32_t(anisos[a]);
        Save();
    }
    int ms = int(s.msaa % 4);
    const char* ms_names[] = {"Off", "2x", "4x", "8x"};
    if (RowChoice("MSAA", &ms, ms_names, 4, "Smooths the edges of the 3D scene; applies at once.")) {
        s.msaa = uint32_t(ms);
        Save();
    }
    if (RowCheck("SMAA", &s.smaa, "Smooths the finished frame, HUD included; applies at once.")) Save();
    if (RowCheck("FSR upscaling", &s.fsr,
                 "AMD FSR 1 edge-adaptive upscaling of the rendered frame to the display; applies at once. "
                 "Replaces SMAA while on.")) Save();
    if (RowCheck("TAA", &s.taa,
                 "Temporal anti-aliasing: draws jitter by a subpixel and the frame resolves against the last one; "
                 "applies at once.")) Save();
    if (RowCheck("Show frames per second", &s.show_fps)) Save();
    if (RowCheck("Custom textures", &s.custom_textures, "Apply replacement textures from textures/replacement folder next to executable.")) Save();
    if (RowCheck("Dump textures", &s.dump_textures, "Dump all rendered textures once into textures/dumps folder next to executable.")) Save();
}

void Audio(Settings& s) {
    if (RowCheck("Mute in the background", &s.mute_in_background,
                 "The sound fades out while another window is in front, and back in on return. The game keeps "
                 "running either way."))
        Save();
}

void Language(Settings& s) {
    if (kGame.languages.empty()) return;
    static const char* kNames[] = {"", "English", "Japanese", "Deutsch", "Francais", "Espanol", "Italiano", "Korean", "Chinese", "Portugues"};
    auto name = [](uint32_t l) { return l < std::size(kNames) ? kNames[l] : "?"; };
    if (RowListBegin("Language", name(s.language), "Applies at the next start.")) {
        for (uint32_t l : kGame.languages)
            if (ListItem(name(l), l == s.language)) {
                s.language = l;
                Save();
            }
        ImGui::EndPopup();
    }
}

void GameOptions() {
    Language(Get());
    if (kGame.options.empty()) {
        Note("No options for this game.");
        return;
    }
    for (const Option& o : kGame.options) {
        const char* name = o.label ? o.label : o.key;
        if (o.flag) {
            if (RowCheck(name, o.flag, o.help)) Save();
        } else {
            if (RowNumber(name, o.value, o.help)) Save();
        }
    }
}
void Controls(Settings& s) {
    if (RowCheck("Keyboard plays as controller 1", &s.keyboard)) Save();
    if (RowCheck("Controllers work in the background", &s.background_input,
                 "Off: while another window is in front, the game sees its controllers let go and their rumble "
                 "stops. The keyboard only ever reaches the game while its window is in front."))
        Save();
    if (RowButton("Default keys")) {
        s.keys = DefaultKeys();
        Save();
    }
    if (RowButton("Default controller")) {
        s.pad_map = DefaultPadMap();
        Save();
    }
    Section("Controller sticks");
    for (int i = 0; i < 2; i++) {
        int dz = int(s.stick_deadzone[i]), sens = int(s.stick_sensitivity[i]);
        if (RowSlider(i ? "Right stick dead zone" : "Left stick dead zone", &dz, 0, 50, 1, "%",
                      "How far the stick moves before it counts, on top of the game's own dead zone. Raise it if a "
                      "worn stick drifts when let go."))
            s.stick_deadzone[i] = uint32_t(dz), Save();
        if (RowSlider(i ? "Right stick sensitivity" : "Left stick sensitivity", &sens, 25, 300, 5, "%",
                      "Below 100% the stick turns or moves slower at full throw; above, it reaches full speed sooner."))
            s.stick_sensitivity[i] = uint32_t(sens), Save();
    }
    Section("Inputs");
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ImGui::GetStyle().FramePadding.x, ImGui::GetStyle().CellPadding.y));
    bool table = ImGui::BeginTable("controls", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_PadOuterX);
    ImGui::PopStyleVar();
    if (!table) return;
    // the names and keys at their full width, the controller input takes what is left
    float pad = ImGui::GetStyle().FramePadding.x * 2 + ImGui::GetStyle().CellPadding.x * 2;
    ImGui::TableSetupColumn("Console input", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Right stick right").x + pad);
    ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("press a key...").x + pad);
    ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("press a key...").x + pad);
    ImGui::TableSetupColumn("Controller input", ImGuiTableColumnFlags_WidthStretch);
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    ImGui::TableHeadersRow();
    ImGui::PopItemFlag();
    const char* key_help = "Press, then press the key or mouse button (Escape clears it); Y clears it too. Each input takes up to two keys.";
    for (int c = 0; c < kControls; c++) {
        ImGui::PushID(c);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(kControlLabels[c]);
        for (int slot = 0; slot < 2; slot++) {
            ImGui::TableNextColumn();
            ImGui::PushID(slot);
            bool waiting = g_bind_control.load() == c && g_bind_slot.load() == slot;
            std::string name = waiting ? "press a key..." : KeyName(s.keys[c][slot]);
            if (name.empty()) name = "-";
            if (ImGui::Button((name + "###key").c_str(), ImVec2(-1, 0))) {  // the id stays as the key changes, and the selection with it
                g_bind_slot = slot;
                g_bind_control = c;
            }
            if (ImGui::IsItemFocused()) {
                g_prompt_clear = true;
                SetHelp(key_help);
                if (!waiting && (ImGui::IsKeyPressed(kClearKey, false) || ImGui::IsKeyPressed(ImGuiKey_Delete, false))) {
                    s.keys[c][slot] = 0;
                    Save();
                }
            }
            ImGui::PopID();
        }
        ImGui::TableNextColumn();
        // the pad map covers the sixteen button controls only: the stick directions have no pad input to remap
        // onto, and their rows read as the stick itself. (Indexing past pad_map here read into trace_ring and
        // beyond -- the Controls tab crash.)
        if (c >= 16) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(kControlLabels[c]);
            ImGui::PopID();
            continue;
        }
        int from = std::clamp<int>(int(s.pad_map[c]), 0, 15);
        if (ImGui::Button((std::string(kControlLabels[from]) + "###input").c_str(), ImVec2(-1, 0))) ImGui::OpenPopup("##pad");
        if (ImGui::IsItemFocused()) SetHelp("The button on your controller that presses this console input.");
        ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(FLT_MAX, ImGui::GetFontSize() * 18));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImGui::GetStyle().FramePadding);
        bool list = ImGui::BeginPopup("##pad");
        ImGui::PopStyleVar();
        if (list) {
            for (int p = 0; p < 16; p++)
                if (ListItem(kControlLabels[p], p == from)) {
                    s.pad_map[c] = uint32_t(p);
                    Save();
                }
            ImGui::EndPopup();
        }
        ImGui::PopID();
    }
    ImGui::EndTable();
}

}  // namespace

bool OverlayOpen() { return g_open.load(); }

void ToggleOverlay() {
    g_open = !g_open.load();
    g_bind_control = -1;
    g_focus_first = g_open.load();
    if (ImGui::GetCurrentContext()) ImGui::GetIO().MouseDrawCursor = g_open.load();
    UpdateCursor();  // opening the settings window shows the cursor even in fullscreen/borderless; closing hides it again there
    LOGR("settings window %s", g_open.load() ? "opened" : "closed");
}

void OverlayInit() {
    ImGuiIO& io = ImGui::GetIO();
    // Tahoma at the size the desktop's height wants; the default font on a machine without it
    wchar_t dir[MAX_PATH];
    UINT len = GetWindowsDirectoryW(dir, MAX_PATH);
    std::filesystem::path fonts = std::filesystem::path(std::wstring(dir, len)) / L"Fonts";
    float px = std::round(kBaseFont * std::max(1.0f, float(Desktop().height) / 720.0f));
    std::error_code ec;
    if (std::filesystem::exists(fonts / L"tahoma.ttf", ec)) io.Fonts->AddFontFromFileTTF((fonts / L"tahoma.ttf").string().c_str(), px);
    if (io.Fonts->Fonts.empty()) io.Fonts->AddFontDefault();
    if (std::filesystem::exists(fonts / L"tahomabd.ttf", ec)) g_bold = io.Fonts->AddFontFromFileTTF((fonts / L"tahomabd.ttf").string().c_str(), px);
}

void FeedPad() {
    struct Map {
        uint32_t controls;
        ImGuiKey key;
    };
    constexpr auto bit = [](Control c) { return 1u << c; };
    // the left stick moves as the d-pad does. X stays out (ImGui's window switcher), and Y comes as a key ImGui gives
    // no meaning to (its own Y presses the selected item, and here Y clears a binding)
    static const Map kMap[] = {
        {bit(kCtrlDpadUp) | bit(kCtrlLeftStickUp), ImGuiKey_GamepadDpadUp},
        {bit(kCtrlDpadDown) | bit(kCtrlLeftStickDown), ImGuiKey_GamepadDpadDown},
        {bit(kCtrlDpadLeft) | bit(kCtrlLeftStickLeft), ImGuiKey_GamepadDpadLeft},
        {bit(kCtrlDpadRight) | bit(kCtrlLeftStickRight), ImGuiKey_GamepadDpadRight},
        {bit(kCtrlA), ImGuiKey_GamepadFaceDown},
        {bit(kCtrlB), ImGuiKey_GamepadFaceRight},
        {bit(kCtrlY), kClearKey},
        {bit(kCtrlWhite), ImGuiKey_GamepadL1},
        {bit(kCtrlBlack), ImGuiKey_GamepadR1},
    };
    static uint32_t last = 0;
    ImGuiIO& io = ImGui::GetIO();
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    uint32_t held = g_open.load() ? input::HeldControls() : 0;
    for (const Map& m : kMap)
        if (bool(held & m.controls) != bool(last & m.controls)) io.AddKeyEvent(m.key, held & m.controls);
    last = held;
}


void DrawHud(double fps) {
    Scale();
    if (!Get().show_fps) return;
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + 8, vp->WorkPos.y + 8));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGuiWindowFlags f = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoInputs |
                         ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImGui::GetStyle().FramePadding);
    if (ImGui::Begin("##fps", nullptr, f)) ImGui::Text("%.0f fps", fps);
    ImGui::End();
    ImGui::PopStyleVar();
}

bool OverlayKey(uint16_t vk) {
    int c = g_bind_control.load();
    if (!g_open.load() || c < 0) return false;
    Settings& s = Get();
    s.keys[c][g_bind_slot.load()] = vk == VK_ESCAPE ? 0 : vk;
    Save();
    g_bind_control = -1;
    return true;
}

namespace {

// Quit asks first: the window closes as with its own close button (Alt+F4 does the same)
void QuitPage() {
    if (RowButton("Quit game", nullptr, "Progress since the game last saved is lost.")) ImGui::OpenPopup("Quit?");
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImGui::GetStyle().FramePadding * 2);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImGui::GetStyle().FramePadding);
    if (ImGui::BeginPopupModal("Quit?", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextUnformatted("Quit the game? Progress since the game last saved is lost.");
        float w = ImGui::GetFontSize() * 7;
        if (ImGui::Button("Quit", ImVec2(w, 0))) {
            LOGR("quit from the settings window");
            PostMessageW(static_cast<HWND>(Window()), WM_CLOSE, 0, 0);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(w, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::SetItemDefaultFocus();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2);
}

}  // namespace

namespace {

struct Page {
    const char* name;
    void (*draw)(Settings&);
};
const std::vector<Page>& Pages() {
    static const std::vector<Page> pages = [] {
        std::vector<Page> p = {{"Display", Display}, {"Graphics", Graphics}, {"Audio", Audio}, {"Game", [](Settings&) { GameOptions(); }}};
        p.push_back({"Controls", Controls});
        p.push_back({"Quit", [](Settings&) { QuitPage(); }});
        return p;
    }();
    return pages;
}
std::string TitleText() {
    std::string out;
    for (const wchar_t* t = kGame.title; t && *t; t++) out += *t < 128 ? char(*t) : '?';
    return out;
}

void Prompts(float right, float y) {
    std::string text;
    if (g_prompt_change) text += "[<>] Change    ";
    if (g_prompt_clear) text += "[Y] Clear    ";
    text += "[A] Select    [LB/RB] Section    [B] Close";
    ImGui::GetWindowDrawList()->AddText(ImVec2(right - ImGui::CalcTextSize(text.c_str()).x, y), kDim, text.c_str());
}

}  // namespace

void DrawOverlay(double fps) {
    FeedPad();
    DrawHud(fps);
    const bool open_now = g_open.load();
    static bool busy = false;  // last frame a list was open or a binding waited: its B or Escape was for that
    if (!open_now) {
        busy = false;
        return;
    }
    Settings& s = Get();
    Scale();
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGuiContext& g = *ImGui::GetCurrentContext();
    const std::vector<Page>& pages = Pages();
    static int page = 0;

    bool waiting = g_bind_control.load() >= 0;
    bool popup = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
    bool back = ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) || ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    if (back && waiting) g_bind_control = -1;
    bool close = back && !waiting && !popup && !busy;
    busy = waiting || popup;
    if (!popup && !waiting) {
        int d = (ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_PageDown, false) ? 1 : 0) -
                (ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_PageUp, false) ? 1 : 0);
        if (d) {
            page = (page + d + int(pages.size())) % int(pages.size());
            g_focus_first = true;
        }
    }

    // on a very wide screen the window keeps a readable shape; placed again when the screen's size changes while it is
    // open (a new resolution from the Display page left it partly off the screen)
    static ImVec2 placed_for{0, 0};
    const bool resized = vp->WorkSize.x != placed_for.x || vp->WorkSize.y != placed_for.y;
    placed_for = vp->WorkSize;
    const ImGuiCond place = resized ? ImGuiCond_Always : ImGuiCond_Appearing;
    float height = vp->WorkSize.y * 0.8f, width = std::min(vp->WorkSize.x * 0.6f, height * 1.5f);
    ImGui::SetNextWindowPos(vp->GetCenter(), place, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(width, height), place);
    ImGui::SetNextWindowBgAlpha(1);
    bool open = !close;
    const float em = ImGui::GetFontSize();
    if (ImGui::Begin("##settings", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoScrollbar |
                                                ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoSavedSettings)) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        ImVec2 origin = ImGui::GetWindowPos(), size = ImGui::GetWindowSize();
        const float pad = em * 0.6f, head_h = em * 2.1f, foot_h = em * 3.4f, side_w = em * 9.5f;

        // the header: the game's name and the close button
        dl->AddRectFilled(origin, origin + ImVec2(size.x, head_h), kHead);
        dl->AddLine(origin + ImVec2(0, head_h), origin + ImVec2(size.x, head_h), kDark);
        if (g_bold) ImGui::PushFont(g_bold);
        dl->AddText(origin + ImVec2(pad, (head_h - em) * 0.5f), kWhite, (TitleText() + " - Settings").c_str());
        if (g_bold) ImGui::PopFont();
        ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
        ImGui::SetCursorScreenPos(origin + ImVec2(size.x - head_h, 0));
        if (ImGui::InvisibleButton("##close", ImVec2(head_h, head_h))) open = false;
        ImU32 close_col = ImGui::IsItemHovered() ? kWhite : kText;
        ImVec2 c = origin + ImVec2(size.x - head_h * 0.5f, head_h * 0.5f);
        float x = em * 0.3f;
        dl->AddLine(c - ImVec2(x, x), c + ImVec2(x, x), close_col, 1.5f);
        dl->AddLine(c + ImVec2(-x, x), c + ImVec2(x, -x), close_col, 1.5f);
        ImGui::PopItemFlag();

        // the sections
        ImGui::SetCursorScreenPos(origin + ImVec2(0, head_h + 1));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kSide);
        ImGui::BeginChild("##sections", ImVec2(side_w, size.y - head_h - 1), 0, ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoScrollbar);
        ImGui::Dummy(ImVec2(0, em * 0.3f));
        for (int i = 0; i < int(pages.size()); i++) {
            ImGui::PushID(i);
            ImVec2 pos = ImGui::GetCursorScreenPos();
            ImVec2 row(side_w, em * 1.9f);
            if (ImGui::InvisibleButton("##section", row) && page != i) {
                page = i;
                g_focus_first = true;
            }
            ImDrawList* side = ImGui::GetWindowDrawList();
            if (page == i) side->AddRectFilled(pos, pos + row, kSelect);
            else if (ImGui::IsItemHovered()) side->AddRectFilled(pos, pos + row, kHover);
            side->AddText(pos + ImVec2(pad, (row.y - em) * 0.5f), page == i ? kWhite : kText, pages[i].name);
            ImGui::PopID();
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();

        // the page; a controller's selection always stays in it
        g_help = nullptr;
        g_prompt_change = g_prompt_clear = false;
        ImGui::SetCursorScreenPos(origin + ImVec2(side_w, head_h + 1));
        ImVec2 page_size(size.x - side_w, size.y - head_h - 1 - foot_h);
        ImGui::PushID(page);  // each page's own scroll and selection
        ImGui::BeginChild("##page", page_size);
        ImGuiWindow* page_window = ImGui::GetCurrentWindow();
        if (!ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) && g.NavWindow != page_window) {
            ImGui::SetNavWindow(page_window);
            if (!page_window->NavLastIds[0]) g_focus_first = true;
            else g.NavId = page_window->NavLastIds[0];
        }
        ImGui::Dummy(ImVec2(0, em * 0.2f));
        pages[page].draw(s);
        ImGui::Dummy(ImVec2(0, em * 0.5f));
        ImGui::EndChild();
        ImGui::PopID();
        g_focus_first = false;  // a page with no rows

        // the footer: the selected row's help and the controller's buttons
        ImVec2 foot = origin + ImVec2(side_w, size.y - foot_h);
        dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(foot, origin + size, kHead);
        dl->AddLine(foot, foot + ImVec2(size.x - side_w, 0), kDark);
        if (g_help) {
            ImGui::PushFont(nullptr);
            dl->AddText(nullptr, 0, foot + ImVec2(pad, em * 0.35f), kText, g_help, nullptr, size.x - side_w - pad * 2);
            ImGui::PopFont();
        }
        Prompts(origin.x + size.x - pad, origin.y + size.y - em * 1.45f);
    }
    ImGui::End();
    if (!open) ToggleOverlay();
}
}  // namespace app