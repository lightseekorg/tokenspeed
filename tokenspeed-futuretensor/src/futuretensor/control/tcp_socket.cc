// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/tcp_socket.h"

#include <arpa/inet.h>
#include <fmt/format.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <tuple>

#include "futuretensor/base/status.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

Result<TcpSocketAddress> ParseTcpEndpoint(const TcpEndpoint& endpoint) {
  const auto& [ip, port] = endpoint;
  TcpSocketAddress address;
  if (!ip.contains(':')) {
    auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address.storage);
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
    if (::inet_pton(AF_INET, ip.c_str(), &ipv4->sin_addr) != 1) {
      return InvalidArgument("Invalid IPv4 address='{}'", ip);
    }
    address.length = sizeof(sockaddr_in);
  } else {
    auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address.storage);
    ipv6->sin6_family = AF_INET6;
    ipv6->sin6_port = htons(static_cast<std::uint16_t>(port));
    if (::inet_pton(AF_INET6, ip.c_str(), &ipv6->sin6_addr) != 1) {
      return InvalidArgument("Invalid IPv6 address='{}'", ip);
    }
    address.length = sizeof(sockaddr_in6);
  }
  return address;
}

// Keepalive and TCP_USER_TIMEOUT give idle sockets and unacknowledged writes the same 30-second budget.
// Keep the probe budget below the silence timeout so TCP_KEEPIDLE stays positive.
Status PrepareTcpSocket(const UniqueFd& socket) {
  constexpr int kPeerSilenceSeconds = 30;
  constexpr int kProbeIntervalSeconds = 5;
  constexpr int kProbeCount = 4;
  const std::array<std::tuple<int, int, int, const char*>, 6> options{{
      {IPPROTO_TCP, TCP_NODELAY, 1, "TCP_NODELAY"},
      {SOL_SOCKET, SO_KEEPALIVE, 1, "SO_KEEPALIVE"},
      {IPPROTO_TCP, TCP_KEEPIDLE, kPeerSilenceSeconds - kProbeCount * kProbeIntervalSeconds, "TCP_KEEPIDLE"},
      {IPPROTO_TCP, TCP_KEEPINTVL, kProbeIntervalSeconds, "TCP_KEEPINTVL"},
      {IPPROTO_TCP, TCP_KEEPCNT, kProbeCount, "TCP_KEEPCNT"},
      {IPPROTO_TCP, TCP_USER_TIMEOUT, kPeerSilenceSeconds * 1000, "TCP_USER_TIMEOUT"},
  }};
  for (const auto& [level, option, value, name] : options) {
    if (::setsockopt(socket.Get(), level, option, &value, sizeof(value)) != 0) {
      const int error = errno;
      return ErrnoStatus(fmt::format("Fail to set socket option={}", name), error);
    }
  }
  return OkStatus();
}

}  // namespace futuretensor
