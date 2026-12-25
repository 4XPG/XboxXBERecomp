// controllers through SDL: Xbox, PlayStation and Switch pads read into the console controller's report
#include "core/input.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <mutex>
#include <utility>

#include <SDL3/SDL.h>

#include "app/app.h"
#include "core/log.h"

namespace input {

namespace {

// a controller takes the lowest free port when it is plugged in and keeps it until it is unplugged
std::mutex g_lock;
bool g_sdl = false;
SDL_Gamepad* g_pads[4] = {};
// L3 + R3 held on a port: next to opening the settings window, the press stays from the game until let go
uint32_t g_swallow[4] = {};
uint32_t g_held_controls[4] = {};  // what each port is holding now (HeldControls reads the union)
// the game asks for rumble by port; in the background the motors stop, and the last asked for starts again on return
std::pair<uint16_t, uint16_t> g_rumble[4] = {};
bool g_background = false;

void AddPad(SDL_JoystickID id) {
    for (SDL_Gamepad* pad : g_pads)
        if (pad && SDL_GetGamepadID(pad) == id) return;
    SDL_Gamepad** slot = std::find(std::begin(g_pads), std::end(g_pads), nullptr);
    if (slot == std::end(g_pads)) return;
    *slot = SDL_OpenGamepad(id);
    const char* name = *slot ? SDL_GetGamepadName(*slot) : SDL_GetError();
    LOGI("input: controller %d %s: %s", int(slot - g_pads) + 1, *slot ? "plugged in" : "failed to open", name ? name : "");
}

void RemovePad(SDL_JoystickID id) {
    for (int i = 0; i < 4; i++) {
        if (!g_pads[i] || SDL_GetGamepadID(g_pads[i]) != id) continue;
        SDL_CloseGamepad(g_pads[i]);
        g_pads[i] = nullptr;
        LOGI("input: controller %d unplugged", i + 1);
    }
}

// another program's window is in front and the controllers are not to play there (Settings::background_input)
bool InBackground() { return !app::Get().background_input && !app::Foreground(); }

// under g_lock: the motors stop going into the background and take up the game's last request coming back
void SetBackground(bool background) {
    if (background == g_background) return;
    g_background = background;
    LOGR("input: %s", background ? "in the background, controllers read as let go" : "in front, controllers play");
    for (int i = 0; i < 4; i++)
        if (g_pads[i])
            SDL_RumbleGamepad(g_pads[i], background ? 0 : g_rumble[i].first, background ? 0 : g_rumble[i].second, 0);
}

// guest threads only read gamepad state; SDL_PumpEvents must stay on the main thread (called in Init)
void UpdatePads() {
    SDL_Event e;
    while (SDL_PeepEvents(&e, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1) {
        if (e.type == SDL_EVENT_GAMEPAD_ADDED) AddPad(e.gdevice.which);
        else if (e.type == SDL_EVENT_GAMEPAD_REMOVED) RemovePad(e.gdevice.which);
    }
}

}  // namespace

// main thread only: SDL updates its device state here, Poll on a guest thread reads the result
void Pump() {
    if (g_sdl) SDL_PumpEvents();
}

void Init() {
    if (g_sdl) return;  // started already for the game code window
    // WGI reads the triggers apart and HIDAPI takes PlayStation and Switch pads. Reads come from the guest's threads,
    // so SDL's own thread takes the device notices.
    SDL_SetHint(SDL_HINT_JOYSTICK_THREAD, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_WGI, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
    SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "0");
    SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "0");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL failed to start, no controllers: %s", SDL_GetError());
        return;
    }
    int v = SDL_GetVersion();
    LOGI("input: SDL %d.%d.%d", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v));
    SDL_PumpEvents();  // main thread only; SDL requires it here
    std::lock_guard lock(g_lock);
    g_sdl = true;
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; i++) AddPad(ids[i]);
        SDL_free(ids);
    }
}

namespace {

// a stick by the settings: a round dead zone (percent of the throw that reads as centred, the rest stretched to the
// full range), then the sensitivity (percent: 50 gives half the deflection, so half the turning speed at full throw)
void TuneStick(float& x, float& y, uint32_t deadzone, uint32_t sensitivity) {
    float m = std::hypot(x, y), dz = deadzone / 100.0f;
    if (m <= dz) {
        x = y = 0;
        return;
    }
    float r = std::min(m, 1.0f);  // a square gate's corners read past 1 and keep their full throw
    float k = (r - dz) / (1 - dz) / r, sens = sensitivity / 100.0f;
    x = std::clamp(x * k * sens, -1.0f, 1.0f);
    y = std::clamp(y * k * sens, -1.0f, 1.0f);
}

int16_t AsStick(float v) {
    // the throw is asymmetric at the extremes; lround of the full range lands within a step of either
    return int16_t(std::clamp(std::lround(v * 32767.0f), long(-32768), long(32767)));
}

}  // namespace

Pad Poll(int port) {
    Pad p;
    float out[24] = {};  // one level per control (app::Control), from the pad, remapped below
    const app::Settings& s = app::Get();
    bool background = InBackground();
    {
        std::lock_guard lock(g_lock);
        UpdatePads();
        SetBackground(background);
        // in the background a controller stays plugged in (the game would stop for a missing one), all let go
        SDL_Gamepad* pad = port >= 0 && port < 4 ? g_pads[port] : nullptr;
        p.connected = pad != nullptr;
        if (pad && !background) {
            constexpr SDL_GamepadButton kButtons[] = {
                SDL_GAMEPAD_BUTTON_DPAD_UP,   SDL_GAMEPAD_BUTTON_DPAD_DOWN,  SDL_GAMEPAD_BUTTON_DPAD_LEFT,
                SDL_GAMEPAD_BUTTON_DPAD_RIGHT, SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,
                SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK};
            for (int i = 0; i < 8; i++) out[i] = SDL_GetGamepadButton(pad, kButtons[i]) ? 1.0f : 0.0f;
            // A B X Y black white
            constexpr SDL_GamepadButton kAnalog[] = {SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST,
                                                     SDL_GAMEPAD_BUTTON_WEST,  SDL_GAMEPAD_BUTTON_NORTH,
                                                     SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER};
            for (int i = 0; i < 6; i++) out[8 + i] = SDL_GetGamepadButton(pad, kAnalog[i]) ? 1.0f : 0.0f;
            auto axis = [&](SDL_GamepadAxis a) { return SDL_GetGamepadAxis(pad, a) / 32768.0f; };
            // SDL's sticks have y down
            float lx = axis(SDL_GAMEPAD_AXIS_LEFTX), ly = -axis(SDL_GAMEPAD_AXIS_LEFTY);
            float rx = axis(SDL_GAMEPAD_AXIS_RIGHTX), ry = -axis(SDL_GAMEPAD_AXIS_RIGHTY);
            TuneStick(lx, ly, s.stick_deadzone[0], s.stick_sensitivity[0]);
            TuneStick(rx, ry, s.stick_deadzone[1], s.stick_sensitivity[1]);
            out[app::kCtrlLeftStickRight] = std::max(lx, 0.0f);
            out[app::kCtrlLeftStickLeft] = std::max(-lx, 0.0f);
            out[app::kCtrlLeftStickUp] = std::max(ly, 0.0f);
            out[app::kCtrlLeftStickDown] = std::max(-ly, 0.0f);
            out[app::kCtrlRightStickRight] = std::max(rx, 0.0f);
            out[app::kCtrlRightStickLeft] = std::max(-rx, 0.0f);
            out[app::kCtrlRightStickUp] = std::max(ry, 0.0f);
            out[app::kCtrlRightStickDown] = std::max(-ry, 0.0f);
            // triggers: axes too, 0 to 1
            out[14] = std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0.0f);
            out[15] = std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0.0f);
            p.lx = AsStick(lx);
            p.ly = AsStick(ly);
            p.rx = AsStick(rx);
            p.ry = AsStick(ry);
        }
    }
    // the pad map: each button control takes its bound physical button's level (stick levels stay the stick's)
    float mapped[24];
    for (int i = 0; i < 24; i++) mapped[i] = out[i];
    for (int c = 0; c < 16; c++) {
        uint32_t from = s.pad_map[c];
        if (from < 16) mapped[c] = out[from];
    }
    // L3 + R3 on a controller opens or closes the settings window, either thumb alone closes it; what was held then
    // stays from the game until let go
    uint32_t held = 0;
    for (int c = 0; c < 24; c++) held |= uint32_t(out[c] >= 0.5f) << c;
    if (port >= 0 && port < 4) {
        static std::atomic<uint32_t> last[4];
        g_held_controls[port] = held;
        uint32_t pressed = held & ~last[port].exchange(held);
        constexpr uint32_t kThumbBits = (1u << app::kCtrlLeftThumb) | (1u << app::kCtrlRightThumb);
        if ((pressed & kThumbBits) && ((held & kThumbBits) == kThumbBits || app::OverlayOpen())) {
            std::lock_guard lock(app::UiLock());
            app::ToggleOverlay();
            SwallowHeld();
        }
        g_swallow[port] &= held;
        for (int c = 0; c < 24; c++)
            if (g_swallow[port] & (1u << c)) mapped[c] = 0.0f;
    }
    // the settings window takes the input while it is open
    if (app::OverlayOpen()) std::fill(std::begin(mapped), std::end(mapped), 0.0f);
    for (int i = 0; i < 8; i++) p.buttons |= uint16_t(mapped[i] >= 0.5f) << i;
    for (int i = 0; i < 8; i++) p.analog[i] = uint8_t(std::lround(std::clamp(mapped[8 + i], 0.0f, 1.0f) * 255.0f));
    // a button mapped onto a stick direction moves that axis fully; the tuned axes otherwise stand
    float lx = p.lx / 32768.0f, ly = p.ly / 32768.0f, rx = p.rx / 32768.0f, ry = p.ry / 32768.0f;
    auto lift = [](float axis_value, float right_level, float left_level) {
        if (right_level > std::max(axis_value, 0.0f)) axis_value = right_level;
        if (left_level > std::max(-axis_value, 0.0f)) axis_value = -left_level;
        return axis_value;
    };
    if (!app::OverlayOpen()) {
        lx = lift(lx, mapped[app::kCtrlLeftStickRight], mapped[app::kCtrlLeftStickLeft]);
        ly = lift(ly, mapped[app::kCtrlLeftStickUp], mapped[app::kCtrlLeftStickDown]);
        rx = lift(rx, mapped[app::kCtrlRightStickRight], mapped[app::kCtrlRightStickLeft]);
        ry = lift(ry, mapped[app::kCtrlRightStickUp], mapped[app::kCtrlRightStickDown]);
        p.lx = AsStick(lx);
        p.ly = AsStick(ly);
        p.rx = AsStick(rx);
        p.ry = AsStick(ry);
    } else {
        p.lx = p.ly = p.rx = p.ry = 0;
    }
    if (app::kGame.pad) app::kGame.pad(port, p);
    return p;
}

uint32_t HeldControls() {
    std::lock_guard lock(g_lock);
    uint32_t held = 0;
    for (uint32_t h : g_held_controls) held |= h;
    return held;
}

void SwallowHeld() {
    for (auto& w : g_swallow) w = (1u << app::kCtrlLeftThumb) | (1u << app::kCtrlRightThumb);
}
bool AnyController() { return SDL_HasGamepad(); }

uint16_t HeldOnAnyController() {
    constexpr std::pair<SDL_GamepadButton, uint16_t> kFaceButtons[] = {
        {SDL_GAMEPAD_BUTTON_SOUTH, 0x1000}, {SDL_GAMEPAD_BUTTON_EAST, 0x2000},
        {SDL_GAMEPAD_BUTTON_WEST, 0x4000},  {SDL_GAMEPAD_BUTTON_NORTH, 0x8000}};
    std::lock_guard lock(g_lock);
    UpdatePads();
    uint16_t held = 0;
    for (SDL_Gamepad* pad : g_pads)
        for (auto [button, mask] : kFaceButtons)
            if (pad && SDL_GetGamepadButton(pad, button)) held |= mask;
    return held;
}

// the motors run until set again
void Rumble(int port, uint16_t left, uint16_t right) {
    if (app::kGame.rumble) app::kGame.rumble(port, left, right);
    bool background = InBackground();
    std::lock_guard lock(g_lock);
    if (port < 0 || port >= 4) return;
    g_rumble[port] = {left, right};
    SetBackground(background);
    if (g_pads[port] && !background) SDL_RumbleGamepad(g_pads[port], left, right, 0);
}

}  // namespace input
