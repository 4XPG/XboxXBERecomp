// Frame interpolation's part in a backend. The render thread draws a title frame again between two of them, its
// draws moved (render_thread.cpp); to a backend that is one more frame of ordinary State/Draw/Clear/Copy calls, between
// SetReplay(true) and ShowReplay. What a backend must keep for it is the same in each, and is all here:
//  - a replay draws to targets of its own (kReplayKey in the target map's key): the title's stay as the title left them
//  - inputs: the pictures the title's frame read from targets it had not drawn yet. Its replays read the same
//    pictures, not what the title has drawn there since
//  - kept: the geometry the title's frame uploaded, by draw. A replay moves a draw through its constants, so its
//    vertices are the same bytes and need no second upload
//  - held: the title's frame as it ended, shown when a replay could not stand for the whole frame
// A backend supplies the two things that are its own: how a target is copied (Sampled's snapshot) and what a draw's
// uploaded geometry is (Geometry, with its own test that the upload is still there).
#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/backend_common.h"

namespace gpu {

// a replay's target in the target map: TargetMapKey leaves this bit free below kKeyWidthShift
constexpr uint64_t kReplayKey = 1ull << 33;

// Target: the backend's, a TargetBase. Geometry: a draw's uploaded buffers, default constructed where the title's
// frame drew nothing
template <class Target, class Geometry>
struct Replay {
    bool interp = false;   // the render thread interpolates: title frames keep what their replays need
    bool on = false;       // a replay is being drawn
    bool extra = false;    // its draws now are ones the title's frame did not have: no kept geometry, not counted
    bool partial = false;  // the replay left out a copy the CPU made: its front buffer is not the whole frame
    uint64_t pass = 0;     // replays begun
    uint64_t frame = 0;    // title frames ended
    std::unordered_map<uint64_t, Target> inputs, inputs_next;  // the replayed frame's, the frame the title is drawing
    std::vector<Geometry> kept, kept_next;
    Target held;
    uint32_t live_draws = 0, replay_draws = 0, draw_at = 0;
    CaptureLog cap;  // the title frame's capture, set aside: a replay is not part of it
    // replays shown, their draws, and the draws that took kept geometry: this window and the one before it. The
    // owner turns the windows (Log with no reason), so a logged line covers a span it knows
    struct Counts {
        uint64_t shows = 0, draws = 0, reused = 0;
    } count, count_before;

    // SizedTargetKey's bit
    uint64_t Key() const { return on ? kReplayKey : 0; }

    // A replay runs between the title's batches, so it can begin while a title frame is part drawn. What that frame
    // has counted toward its HUD boundary, where SMAA and TAA resolve the scene before the HUD is drawn (scene: it
    // drew 3D geometry, done: resolved already, bb: back buffer draws since the scene), is set aside here for the
    // replay, which finds a boundary of its own, and put back after. Left shared, the replay took the title
    // frame's count as its own, and the title frame found the replay's on its return.
    struct Boundary {
        bool scene = false, done = false;
        uint32_t bb = 0;
    } live;

    // SetReplay's. capture: the renderer's capture set; scene, done, bb: its HUD boundary counts
    void Begin(CaptureLog& capture, bool& scene, bool& done, uint32_t& bb) {
        on = true;
        pass++;
        replay_draws = 0;
        partial = false;
        cap = capture;
        capture = CaptureLog{};
        live = {scene, done, bb};
        scene = done = false;
        bb = 0;
    }
    void End(CaptureLog& capture, bool& scene, bool& done, uint32_t& bb) {
        on = false;
        capture = cap;
        cap = CaptureLog{};
        scene = live.scene;
        done = live.done;
        bb = live.bb;
    }

    // a target bound or made
    void Bound(Target& t) const {
        if (on) t.replay_pass = pass;
    }
    // a target drawn, cleared or copied to
    void Drew(Target& t) const { t.frame_drawn = frame; }

    // the target a draw samples. key: SizedTargetKey's, hit: what targets holds there, as_target: sampled as a target
    // and not as the guest texture laid on its memory. snapshot(to, from) makes to a copy of from as it is now.
    template <class Map, class Snapshot>
    Target* Sampled(Map& targets, uint64_t key, Target* hit, bool as_target, Snapshot&& snapshot) {
        if (on && !(hit && hit->replay_pass == pass)) {
            // a replay samples what it drew, else what its title frame read there, else what the title's frame left
            uint64_t live = key & ~kReplayKey;
            auto in = inputs.find(live);
            if (in != inputs.end() && in->second.frame_drawn + 1 == frame) return &in->second;
            if (!hit) {
                auto lt = targets.find(live);
                if (lt != targets.end()) return &lt->second;
            }
        } else if (!on && interp && hit && as_target && !hit->depth && hit->frame_drawn != frame) {
            // the title's frame reads a target it has not drawn yet: an earlier frame's picture, kept for its replays
            Target& in = inputs_next[key];
            if (in.frame_drawn != frame) {
                snapshot(in, *hit);
                in.frame_drawn = frame;
            }
        }
        return hit;
    }

    // a draw begins: its place in its frame
    void NextDraw() { draw_at = on ? (extra ? ~0u : replay_draws++) : live_draws++; }
    // the geometry the title's frame uploaded for the draw a replay is drawing, null when it had no such draw
    const Geometry* Kept() const { return on && draw_at < kept.size() ? &kept[draw_at] : nullptr; }
    // where the title frame's draw leaves its geometry, null when nothing will replay it
    Geometry* Keep() {
        if (on || !interp) return nullptr;
        if (kept_next.size() <= draw_at) kept_next.resize(draw_at + 1);
        return &kept_next[draw_at];
    }
    // a replay's draw: reused says its geometry was the kept one
    void Count(bool kept_geometry) {
        if (!on) return;
        count.draws++;
        count.reused += kept_geometry;
    }

    // a copy from pixels the CPU made: the title's frame did it in memory, once; a replay leaves it out
    bool SkipsCopy(bool cpu_made) {
        if (!on || !cpu_made) return false;
        partial = true;
        return true;
    }
    // the replay's front buffer stands for the frame: it drew to it and left nothing out
    bool Whole(const Target* front) const { return on && !partial && front && front->replay_pass == pass; }

    // the title's frame ended. shown: it went to the window itself and nothing replays it
    void FrameEnd(bool shown) {
        if (!shown) {
            std::swap(inputs, inputs_next);
            std::swap(kept, kept_next);
        }
        kept_next.clear();
        live_draws = 0;
        frame++;
    }

    // nothing kept (a recording's start, targets made again): the owner has let go of what the targets held
    void Reset() {
        inputs.clear();
        inputs_next.clear();
        kept.clear();
        kept_next.clear();
        held = Target{};
        count = count_before = {};
    }

    // a backend's LogInterpStats. why: what the line begins with; null turns the windows and logs nothing
    void Log(const char* who, const char* why) {
        if (!why) {
            count_before = count;
            count = {};
            return;
        }
        LOGR("%s: %s in-between frames %llu, draws %llu: kept geometry %llu", why, who,
             (unsigned long long)(count_before.shows + count.shows), (unsigned long long)(count_before.draws + count.draws),
             (unsigned long long)(count_before.reused + count.reused));
    }
};

}  // namespace gpu
