// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <regex>
#include <string>

#include <catch2/catch_test_macros.hpp>

namespace scheduler_test {

// Isolate fatal checks from Catch2's signal handlers, and drain stderr before
// waiting so that a full pipe cannot block the child.
template <class Action>
void CheckDeath(Action action, const std::string& pattern) {
    int channel[2];
    REQUIRE(pipe(channel) == 0);
    const auto pid = fork();
    if (pid == 0) {
        close(channel[0]);
        if (dup2(channel[1], STDERR_FILENO) == -1) _exit(0);
        close(channel[1]);
        std::signal(SIGABRT, SIG_DFL);
        try {
            action();
        } catch (...) {
            _exit(0);
        }
        _exit(0);
    }
    close(channel[1]);
    REQUIRE(pid > 0);
    std::string output;
    char buffer[4096];
    ssize_t count;
    do {
        count = read(channel[0], buffer, sizeof(buffer));
        if (count > 0) output.append(buffer, count);
    } while (count > 0 || (count < 0 && errno == EINTR));
    close(channel[0]);
    int status;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited == -1 && errno == EINTR);
    REQUIRE(waited == pid);
    REQUIRE(count == 0);
    INFO(output);
    CHECK((WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0)));
    CHECK(std::regex_search(output, std::regex(pattern)));
}

}  // namespace scheduler_test
