// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include "base/test_macros.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor::test {

class LoopbackListener {
 public:
  LoopbackListener() {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CATCH_REQUIRE(::bind(Fd(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
    CATCH_REQUIRE(::listen(Fd(), SOMAXCONN) == 0);
    socklen_t length = sizeof(address);
    CATCH_REQUIRE(::getsockname(Fd(), reinterpret_cast<sockaddr*>(&address), &length) == 0);
    port_ = ntohs(address.sin_port);
  }

  int Fd() const { return socket_.Get(); }
  TcpEndpoint Endpoint() const { return {"127.0.0.1", port_}; }

 private:
  UniqueFd socket_{::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)};
  int port_{0};
};

}  // namespace futuretensor::test
