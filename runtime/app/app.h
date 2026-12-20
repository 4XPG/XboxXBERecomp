#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

// the host side: window, settings
namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };
inline constexpr uint32_t kFpsCapRefresh = 1;  // fps_cap: the monitor's refresh rate
inline constexpr uint32_t kFpsCapConsole = 2;  // fps_cap: the console's, which a title presenting on the blank keeps to

// one console input: the first sixteen are the pad report's buttons and analogs, then the stick directions the
// keyboard's WASD/IJKL and a controller's sticks press
enum Control : int {
    kCtrlDpadUp, kCtrlDpadDown, kCtrlDpadLeft, kCtrlDpadRight, kCtrlStart, kCtrlBack, kCtrlLeftThumb, kCtrlRightThumb,
    kCtrlA, kCtrlB, kCtrlX, kCtrlY, kCtrlBlack, kCtrlWhite, kCtrlLeftTrigger, kCtrlRightTrigger,
    kCtrlLeftStickLeft, kCtrlLeftStickRight, kCtrlLeftStickUp, kCtrlLeftStickDown,
    kCtrlRightStickLeft, kCtrlRightStickRight, kCtrlRightStickUp, kCtrlRightStickDown, kControls
};
inline constexpr const char* kControlNames[kControls] = {
    "dpad_up", "dpad_down", "dpad_left", "dpad_right", "start", "back", "left_thumb", "right_thumb",
    "a", "b", "x", "y", "black", "white", "left_trigger", "right_trigger",
    "left_stick_left", "left_stick_right", "left_stick_up", "left_stick_down",
    "right_stick_left", "right_stick_right", "right_stick_up", "right_stick_down"};
inline constexpr const char* kControlLabels[kControls] = {
    "D-pad up", "D-pad down", "D-pad left", "D-pad right", "Start", "Back", "Left stick click", "Right stick click",
    "A", "B", "X", "Y", "Black (RB)", "White (LB)", "Left trigger", "Right trigger",
    "Left stick left", "Left stick right", "Left stick up", "Left stick down",
    "Right stick left", "Right stick right", "Right stick up", "Right stick down"};
// the default keys (virtual key codes): arrows, Return/Backspace, the shifts, Z X C V E Q, 1 2, WASD and IJKL
inline constexpr std::array<std::array<uint16_t, 2>, kControls> DefaultKeys() {
    return {{{0x26, 0}, {0x28, 0}, {0x25, 0}, {0x27, 0}, {0x0D, 0}, {0x08, 0}, {0xA0, 0}, {0xA1, 0},
             {'Z', 0x20}, {'X', 0}, {'C', 0}, {'V', 0}, {'E', 0}, {'Q', 0}, {'1', 0}, {'2', 0},
             {'A', 0}, {'D', 0}, {'W', 0}, {'S', 0}, {'J', 0}, {'L', 0}, {'I', 0}, {'K', 0}}};
}
inline constexpr std::array<uint32_t, 16> DefaultPadMap() {
    std::array<uint32_t, 16> m{};
    for (uint32_t i = 0; i < 16; i++) m[i] = i;
    return m;
}

// what draws the frame
enum class Renderer : uint32_t { D3D11, D3D12, Vulkan };
inline const char* RendererName(Renderer r) {
    if (r == Renderer::D3D11) return "Direct3D 11";
    return r == Renderer::Vulkan ? "Vulkan" : "Direct3D 12";
}
Renderer DefaultRenderer();  // Vulkan on Wine and Proton, Direct3D 12 where it runs, else Direct3D 11

struct Settings {
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // of the output height
    uint32_t fps_cap = kFpsCapConsole;  // 0 unlimited, kFpsCapRefresh the monitor's refresh rate, else frames a second
    bool vsync = true;
    // frames drawn between the title's at the monitor's refresh, its draws' transforms moved part way from the last
    // frame's: smooth motion above the console's rate, one title frame behind. The title itself then keeps the
    // console's rate whatever fps_cap says: a title that counts time in frames would run fast, and its frames ahead
    // of the GPU read visibility tests that are not done yet.
    bool frame_interpolation = false;
    // the frames drawn between: 0 unlimited (above the refresh only without vsync), kFpsCapRefresh the monitor's
    // refresh rate, else frames a second
    uint32_t interp_fps_cap = kFpsCapRefresh;
    // where the in-between frames' t comes from: false, the newest title frame's arrival and the moment each is drawn;
    // true, a steady clock - a title frame every console period, eased toward the arrivals, sampled at each show's
    // scheduled time - so each show moves the picture by the same amount (XBE_INTERP_CLOCK=steady|arrival overrides)
    bool steady_interpolation = false;
    uint32_t aniso = 0;              // 0 as the game asks
    uint32_t msaa = 0;               // 0 none, 1 2 3 MSAA 2x 4x 8x on the scene
    bool smaa = false;               // SMAA 1x on the finished frame
    bool fsr = false;                // FSR 1 EASU upscaling in the final blit, in place of the plain stretch
    bool taa = false;                // temporal resolve in the final blit: jittered draws, history clamped to this frame
    Renderer renderer = DefaultRenderer();  // read at boot; one that fails to start, or loses the GPU, gives way to the others
    bool custom_textures = true;     // images in textures\replacement\ beside the exe replace the game's
    bool dump_textures = false;      // each texture once into textures\dumps\ beside the exe
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    uint32_t audio_output = 0;         // audio::kOutputAuto, Stereo, Surround or Mono
    bool mute_in_background = false;   // the sound fades out while another program's window is in front
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
    uint32_t monitor = 0;            // 0 the primary display, n the nth display Windows lists
    uint32_t aspect = 0;             // 0 from the screen's shape, 1 4:3, 2 16:9 (held from the boot, as the title reads it then)
    bool show_fps = false;           // frames a second in a corner
    uint32_t language = 1;           // the console's language (XC_LANGUAGE, GameInfo::languages), at the next start
    bool keyboard = true;            // the keyboard drives controller 1 (the game's pad hook reads the keys below)
    // controllers keep playing while another program's window is in front; off, they read as let go and stop rumbling
    // until the game is in front again (the keyboard only ever reaches the window in front)
    bool background_input = false;
    // a controller's sticks, left [0] and right [1], before the game reads them: a round dead zone (percent of the throw
    // from the centre that reads as centred, the rest stretched to the full throw; the game's own dead zone still
    // follows) and a sensitivity (percent: 50 gives half the deflection, so half the turning speed at full throw)
    uint32_t stick_deadzone[2] = {0, 0};
    uint32_t stick_sensitivity[2] = {100, 100};
    // controls, by Control below: up to two keys (Windows virtual key codes, 0 none) that press each on controller 1
    std::array<std::array<uint16_t, 2>, kControls> keys = DefaultKeys();
    // and the physical pad input that drives each button control on a controller (identity unless bound otherwise)
    std::array<uint32_t, 16> pad_map = DefaultPadMap();
    bool trace_ring = false;  // GPU traces: the last 30 s kept in memory from the start, F5 saves them
};

Settings& Get();
void Load();
void Save();
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
void ApplyDisplay();  // any thread
// the Windows cursor on the game window: hidden in fullscreen and borderless play, shown in a window and while the
// settings window is open (UpdateCursor re-decides it; any thread, it only posts to the window thread)
bool CursorVisible();
void UpdateCursor();
void* Monitor();      // the chosen monitor (Settings::monitor), or the primary
std::vector<std::string> Monitors();  // one name per display, in the order Settings::monitor lists them
// a window of this process is in front (the game window, or a message box over it); any thread
bool Foreground();
bool OverlayOpen();
void ToggleOverlay();        // the settings window (F1, or Back + Start on a pad)
void DrawOverlay(double fps);  // the fps counter and the settings window, inside the ImGui frame
bool OverlayKey(uint16_t vk);  // a key binding this press: true when it took it (window thread)
const char* KeyName(uint16_t vk);              // the settings file's name for a key, "" for none
uint16_t KeyFromName(const std::string& name);  // and back
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
Mode Output();
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV
bool Widescreen();

std::filesystem::path ExeDir();
// the game in assets (game_files.cpp): its folder and this executable's xbe, from the extracted files or a disc
// image (.iso), which it mounts as D:; false after telling the player what is missing
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xbe;
};
bool FindGame(GameFiles& game);
std::string Sha1(const std::vector<uint8_t>& data);  // lower case hex
// the recompiled code, <exe>.dll, built from the game in assets when missing or out of date (game_code.cpp) and
// loaded; false after telling the player why the game cannot start, or when they chose not to start it yet
bool PrepareGameCode(const GameFiles& game);
int Instance();  // --instance N on the command line, 0 without: a second copy on this PC for system link tests
void* Window();  // HWND
// boot splash: GameInfo::splash .bmp or .png beside the exe, up before the game window
bool OpenSplash();        // window thread, at launch; false without one, and the game window opens at once
void SplashFirstFrame();  // the game's first Swap: waits out the splash's minimum, then opens the game window
void CloseSplash();       // window thread
void OpenGameWindow(bool apply = true);  // any thread but the window thread's; returns once the window is up
// relaunched: the previous instance keeps its window up until this one has shown its first frames (handover.cpp)
bool StartHandover();   // window thread, at launch; true: the game window starts hidden
bool HandingOver();
void FinishHandover();  // any thread but the window thread's: opens the game window, lets the old instance go

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// what the game repo defines once
struct Option {  // a setting in the settings file, flag or value
    const char* key;
    bool* flag;
    uint32_t* value;
    const char* label = nullptr;  // the overlay's name for it, the key itself when null
    const char* help = nullptr;   // the overlay footer's line for it
};
struct GameInfo {
    const wchar_t* title;        // window and splash
    const wchar_t* short_title;  // message boxes
    const wchar_t* name;         // window classes, crash dumps, handover event
    const char* log;             // log prefix
    const char* settings;        // settings file beside the exe
    const wchar_t* splash;       // .bmp or .png beside the exe
    const wchar_t* missing;      // message when neither the game files nor a disc image are found
    std::vector<std::pair<const char*, const char*>> images;  // xbe file name, executable name
    std::vector<Option> options;
    // the settings file's toml::table, for what options cannot hold
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();                // after the settings load, before the window and boot
    void (*loaded)();              // image in memory, before its entry runs
    void (*window)(void* hwnd);    // the game window is up, before boot
    // window thread, each message after ImGui's; true returns result instead of the host's handling
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);        // each frame inside the ImGui frame, UiLock held
    void (*pad)(int port, input::Pad& pad);  // a polled pad before the game gets it
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    // xbe file name, SHA-1: other releases the executable runs, each from its own [xbe] named config
    std::vector<std::pair<const char*, const char*>> releases;
    // the languages a title has on its disc, as the console's setting numbers them (1 English, 2 Japanese, 3 German,
    // 4 French...), for Settings::language; empty: the title has one
    std::vector<uint32_t> languages;
};
extern const GameInfo kGame;

// sleeps out the rest of the frame for the fps cap
void Pace();
// The console's vertical blank rate, which titles count their time in: 60 Hz, or 50 Hz for a release made for PAL
// consoles alone, whose default display mode is 50 Hz. A title can ask for another in its present parameters.
uint32_t ConsoleRefresh();
void SetConsoleRefresh(uint32_t hz);
// the game window's monitor's refresh rate as Pace last read it, any thread; 0 when unknown
uint32_t MonitorRefresh();

}  // namespace app
