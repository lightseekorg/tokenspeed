// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sched.h>

#include <iosfwd>
#include <optional>

namespace futuretensor {

std::optional<cpu_set_t> ParseCpuList(std::istream& cpu_list);
std::optional<cpu_set_t> NarrowAffinity(const cpu_set_t& local, const cpu_set_t& allowed);

// Workers inherit affinity and allocate on first touch. Restore the caller's affinity after startup.
class ScopedDeviceAffinity {
 public:
  explicit ScopedDeviceAffinity(int device);
  ScopedDeviceAffinity(const ScopedDeviceAffinity&) = delete;
  ScopedDeviceAffinity& operator=(const ScopedDeviceAffinity&) = delete;
  ~ScopedDeviceAffinity();

 private:
  cpu_set_t previous_affinity_;
  bool narrowed_{false};
};

}  // namespace futuretensor
