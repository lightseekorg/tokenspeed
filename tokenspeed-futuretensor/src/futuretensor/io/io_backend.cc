// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/io_backend.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <cerrno>
#include <memory>
#include <utility>

namespace futuretensor {

Result<> OpenFilesWithFlags(IoContext& context, int flags) {
  for (SourceFile& file : context.files) {
    file.fd = UniqueFd{::open(file.filename.c_str(), flags | O_CLOEXEC)};
    if (!file.fd) {
      return ErrnoStatus(fmt::format("Fail to open '{}'", file.filename), errno);
    }
    struct stat status {};
    if (::fstat(file.fd.Get(), &status) < 0) {
      return ErrnoStatus(fmt::format("Fail to fstat '{}'", file.filename), errno);
    }
    file.size = static_cast<std::size_t>(status.st_size);
  }
  return OkStatus();
}

std::unique_ptr<IoBackend> MakeIoBackend(Backend backend, IoContext& context) {
  if (backend == Backend::kUring) {
    return std::make_unique<IoBackend>(std::in_place_type<UringBackend>, context);
  }
  if (backend == Backend::kMooncake) {
    return std::make_unique<IoBackend>(std::in_place_type<MooncakeBackend>, context);
  }
  return std::make_unique<IoBackend>(std::in_place_type<MmapBackend>, context);
}

}  // namespace futuretensor
