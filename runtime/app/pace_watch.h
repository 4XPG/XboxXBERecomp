#pragma once
#include <chrono>

// Why the title falls below its rate, for the lag spikes seen in play (2026-12-16): while it runs slow, a log line a
// second splits its frame into its own work (on a CPU, waiting on the render thread, or neither: not running), pacing's
// sleep and how long a Sleep(1) took (the timer resolution Windows gives it), the cores it ran on, and the machine's
// state (CPU speed, GPU clock, temperature and throttle reasons, the foreground window). The title thread only counts;
// a thread of its own samples and writes, once a second.
namespace app::pacewatch {

// app::Pace() entered: the title's frame just ended. rate: the frames a second it paces to, 0 unpaced (not judged)
void Enter(uint32_t rate);
// one Sleep(1) in Pace, as long as it took
void Slept(std::chrono::nanoseconds took);
// Pace() leaving, late past its time (0 or more)
void Leave(std::chrono::nanoseconds late);

}  // namespace app::pacewatch
