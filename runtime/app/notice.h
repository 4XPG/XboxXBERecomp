#pragma once

// Short messages on screen for a few seconds, top right, over the game and any window: a recording saved, or not.
// They are drawn into the shown frame, so a desktop capture has them and a GPU trace does not.
namespace app {

enum class NoticeKind { Info, Done, Failed };

// any thread; printf-style
void Notify(NoticeKind kind, const char* fmt, ...);
// inside the ImGui frame (the render thread's)
void DrawNotices();

}  // namespace app
