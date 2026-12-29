// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/socket.h>

#include <string>
#include <utility>

#include "futuretensor/base/status.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

using TcpEndpoint = std::pair<std::string, int>;

struct TcpSocketAddress {
  sockaddr_storage storage{};
  socklen_t length{0};
};

Result<TcpSocketAddress> ParseTcpEndpoint(const TcpEndpoint& endpoint);
Status PrepareTcpSocket(const UniqueFd& socket);

}  // namespace futuretensor
