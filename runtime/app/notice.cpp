#include "app/notice.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>

#include <imgui.h>

namespace app {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kMaxNotices = 4;        // the oldest goes when a fifth comes
constexpr float kShowSeconds = 6.0f;     // Info and Done
constexpr float kFailedSeconds = 10.0f;  // Failed, which wants reading
constexpr float kFadeSeconds = 0.5f;     // at the end
constexpr float kTextPerHeight = 1.0f / 40.0f;  // the text's size against the screen's height
constexpr float kMinText = 16.0f;
constexpr float kMargin = 1.0f;          // in text heights, from the screen's edge
constexpr float kPad = 0.4f;             // in text heights, around the text
constexpr float kGap = 0.3f;             // in text heights, between notices

struct Notice {
    NoticeKind kind;
    std::string text;
    Clock::time_point at;
};

std::mutex g_lock;
std::deque<Notice> g_notices;

ImU32 Colour(NoticeKind k, float alpha) {
    int a = int(alpha * 255.0f);
    switch (k) {
        case NoticeKind::Done: return IM_COL32(120, 230, 140, a);
        case NoticeKind::Failed: return IM_COL32(255, 110, 100, a);
        default: return IM_COL32(235, 235, 235, a);
    }
}

}  // namespace

void Notify(NoticeKind kind, const char* fmt, ...) {
    char text[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof(text), fmt, args);
    va_end(args);
    std::lock_guard lock(g_lock);
    if (g_notices.size() >= kMaxNotices) g_notices.pop_front();
    g_notices.push_back({kind, text, Clock::now()});
}

void DrawNotices() {
    std::lock_guard lock(g_lock);
    auto now = Clock::now();
    std::erase_if(g_notices, [&](const Notice& n) {
        float life = n.kind == NoticeKind::Failed ? kFailedSeconds : kShowSeconds;
        return std::chrono::duration<float>(now - n.at).count() >= life;
    });
    if (g_notices.empty()) return;
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    ImFont* font = ImGui::GetFont();
    ImVec2 screen = ImGui::GetIO().DisplaySize;
    float size = std::max(kMinText, screen.y * kTextPerHeight);
    float y = size * kMargin;
    for (const Notice& n : g_notices) {
        float life = n.kind == NoticeKind::Failed ? kFailedSeconds : kShowSeconds;
        float left = life - std::chrono::duration<float>(now - n.at).count();
        float alpha = std::clamp(left / kFadeSeconds, 0.0f, 1.0f);
        ImVec2 extent = font->CalcTextSizeA(size, screen.x * 0.6f, screen.x * 0.6f, n.text.c_str());
        float pad = size * kPad;
        float x = screen.x - size * kMargin - extent.x - 2 * pad;
        dl->AddRectFilled({x, y}, {x + extent.x + 2 * pad, y + extent.y + 2 * pad}, IM_COL32(0, 0, 0, int(alpha * 170)),
                          pad);
        dl->AddText(font, size, {x + pad, y + pad}, Colour(n.kind, alpha), n.text.c_str(), nullptr, screen.x * 0.6f);
        y += extent.y + 2 * pad + size * kGap;
    }
}

}  // namespace app
