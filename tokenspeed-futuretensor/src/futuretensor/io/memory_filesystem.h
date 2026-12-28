// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <linux/magic.h>
#include <sys/statfs.h>

namespace futuretensor {

inline bool IsMemoryFilesystem(const struct statfs& filesystem) {
  return filesystem.f_type == TMPFS_MAGIC || filesystem.f_type == RAMFS_MAGIC;
}

}  // namespace futuretensor
