// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/host_staging_buffer.h"

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <set>
#include <source_location>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor {

namespace {

// A failed call returns this plus its position among the calls of its kind, counted from one.
constexpr cuda::Error kInjectedError = 700;
constexpr cuda::Error kAlreadyPinned = 1;
constexpr cuda::Error kNotPinned = 2;

struct Registration {
  void* pointer;
  std::size_t size;
  unsigned flags;

  friend bool operator==(const Registration&, const Registration&) = default;
};

// Calls in the order the runtime received them, failed ones included.
struct FakeCalls {
  std::vector<int> devices{};
  std::vector<Registration> registered{};
  std::vector<void*> unregistered{};
  std::set<void*> pinned{};
};

// Positions, counted from one, of the calls to fail.
struct FakeFailures {
  std::set<std::size_t> set_device{};
  std::set<std::size_t> host_register{};
  std::set<std::size_t> host_unregister{};
};

// Stands in for the CUDA runtime. Background release threads call it while a test reads it.
class FakeRuntime {
 public:
  void Restart(FakeFailures failures) {
    std::lock_guard lock{mutex_};
    calls_ = FakeCalls{};
    failures_ = std::move(failures);
  }

  FakeCalls Calls() {
    std::lock_guard lock{mutex_};
    return calls_;
  }

  cuda::Error SetDevice(int device) {
    std::lock_guard lock{mutex_};
    calls_.devices.push_back(device);
    return Injected(failures_.set_device, calls_.devices.size());
  }

  cuda::Error Register(void* pointer, std::size_t size, unsigned flags) {
    std::lock_guard lock{mutex_};
    calls_.registered.push_back(Registration{pointer, size, flags});
    if (const cuda::Error error = Injected(failures_.host_register, calls_.registered.size());
        error != cuda::kSuccess) {
      return error;
    }
    return calls_.pinned.insert(pointer).second ? cuda::kSuccess : kAlreadyPinned;
  }

  cuda::Error Unregister(void* pointer) {
    std::lock_guard lock{mutex_};
    calls_.unregistered.push_back(pointer);
    if (const cuda::Error error = Injected(failures_.host_unregister, calls_.unregistered.size());
        error != cuda::kSuccess) {
      return error;
    }
    return calls_.pinned.erase(pointer) == 1 ? cuda::kSuccess : kNotPinned;
  }

 private:
  static cuda::Error Injected(const std::set<std::size_t>& failing_calls, std::size_t call) {
    return failing_calls.contains(call) ? kInjectedError + static_cast<cuda::Error>(call) : cuda::kSuccess;
  }

  std::mutex mutex_;
  FakeCalls calls_;
  FakeFailures failures_;
};

FakeRuntime& Runtime() {
  static FakeRuntime runtime;
  return runtime;
}

}  // namespace

// The linker takes these definitions instead of gpu/cuda.cc for the whole test binary, which has no CUDA or HIP
// runtime to bind, as loader/fake_gpu.cc does for the loader simulation. Every function of cuda.cc is defined here:
// one left out would pull in the library's copy, whose symbols clash with these. Device selection and host
// registration reach the fake runtime. Streams and events stay unavailable.
namespace cuda {

Result<> Init() { return Unavailable("CUDA or HIP runtime is not loaded"); }

const Api& GetApi() {
  static const Api api{
      .set_device = [](int device) { return Runtime().SetDevice(device); },
      .host_register = [](void* pointer, std::size_t size,
                          unsigned flags) { return Runtime().Register(pointer, size, flags); },
      .host_unregister = [](void* pointer) { return Runtime().Unregister(pointer); },
  };
  return api;
}

bool IsHip() { return false; }

Result<> Check(Error error, const char* call, std::source_location) {
  return error == kSuccess ? OkStatus() : Unavailable("Fail to call {} (error={})", call, error);
}

Result<Stream> Stream::Create() { return Unavailable("CUDA or HIP runtime is not loaded"); }
void Stream::Destroy::operator()(StreamHandle) const {}

Result<Event> Event::Create(unsigned) { return Unavailable("CUDA or HIP runtime is not loaded"); }
void Event::Destroy::operator()(EventHandle) const {}
Result<> Event::Record(StreamHandle) { return Unavailable("CUDA or HIP runtime is not loaded"); }
Result<bool> Event::IsComplete() const { return Unavailable("CUDA or HIP runtime is not loaded"); }
Result<> Event::Synchronize() { return Unavailable("CUDA or HIP runtime is not loaded"); }

}  // namespace cuda

namespace test {

namespace {

constexpr std::size_t kSegment = HostStagingBuffer::kRegistrationSegmentSize;

// The memory is never touched, so even buffers of several segments cost no pages.
HostStagingBuffer AllocateBuffer(std::size_t size) {
  Result<HostStagingBuffer> buffer = HostStagingBuffer::Allocate(size);
  CATCH_REQUIRE(buffer.ok());
  return *std::move(buffer);
}

// Two whole segments and one of a single page.
HostStagingBuffer AllocateThreeSegments() { return AllocateBuffer(2 * kSegment + PageSize()); }

Status InjectedFailure(const char* call, std::size_t position) {
  return Unavailable("Fail to call {} (error={})", call, kInjectedError + static_cast<cuda::Error>(position));
}

}  // namespace

CATCH_TEST_CASE("HostStagingBufferTest.PinsOneSegmentPerCallAndUnpinsThemLastFirst") {
  Runtime().Restart(FakeFailures{});
  HostStagingBuffer buffer = AllocateThreeSegments();
  char* const data = buffer.Data();
  CATCH_CHECK(buffer.RegisteredBytes() == 0U);
  for (const std::size_t registered_bytes : {kSegment, 2 * kSegment, 2 * kSegment + PageSize()}) {
    CATCH_REQUIRE(buffer.RegisterNextSegment().ok());
    CATCH_CHECK(buffer.RegisteredBytes() == registered_bytes);
  }
  CATCH_CHECK(Runtime().Calls().registered ==
              (std::vector<Registration>{{data, kSegment, cuda::kHostRegisterDefault},
                                         {data + kSegment, kSegment, cuda::kHostRegisterDefault},
                                         {data + 2 * kSegment, PageSize(), cuda::kHostRegisterDefault}}));

  CATCH_REQUIRE(buffer.Release().ok());
  CATCH_CHECK_FALSE(buffer);
  CATCH_CHECK(buffer.RegisteredBytes() == 0U);
  const FakeCalls calls = Runtime().Calls();
  CATCH_CHECK(calls.unregistered == (std::vector<void*>{data + 2 * kSegment, data + kSegment, data}));
  CATCH_CHECK(calls.pinned.empty());
  CATCH_CHECK(calls.devices.empty());
}

CATCH_TEST_CASE("HostStagingBufferTest.AFailedRegistrationKeepsEarlierSegmentsAndCanBeRetried") {
  const std::size_t failing_call = GENERATE(1U, 2U, 3U);
  CATCH_CAPTURE(failing_call);
  Runtime().Restart(FakeFailures{.host_register = {failing_call}});
  HostStagingBuffer buffer = AllocateThreeSegments();
  char* const data = buffer.Data();
  for (std::size_t call = 1; call < failing_call; ++call) {
    CATCH_REQUIRE(buffer.RegisterNextSegment().ok());
  }
  const Status failure = buffer.RegisterNextSegment();
  CATCH_CHECK(failure == InjectedFailure("cudaHostRegister", failing_call));
  CATCH_CHECK(buffer.RegisteredBytes() == (failing_call - 1) * kSegment);

  for (std::size_t call = failing_call; call <= 3; ++call) {
    CATCH_REQUIRE(buffer.RegisterNextSegment().ok());
  }
  CATCH_CHECK(buffer.RegisteredBytes() == 2 * kSegment + PageSize());
  const FakeCalls calls = Runtime().Calls();
  CATCH_REQUIRE(calls.registered.size() == 4U);
  // The retry asks for the segment that failed.
  CATCH_CHECK(calls.registered[failing_call] == calls.registered[failing_call - 1]);
  CATCH_CHECK(calls.pinned == (std::set<void*>{data, data + kSegment, data + 2 * kSegment}));
  CATCH_REQUIRE(buffer.Release().ok());
  CATCH_CHECK(Runtime().Calls().pinned.empty());
}

CATCH_TEST_CASE("HostStagingBufferTest.AFailedUnpinStopsTheReleaseUntilItIsRetried") {
  const std::size_t failing_call = GENERATE(1U, 2U, 3U);
  CATCH_CAPTURE(failing_call);
  Runtime().Restart(FakeFailures{.host_unregister = {failing_call}});
  HostStagingBuffer buffer = AllocateThreeSegments();
  char* const data = buffer.Data();
  for (int segment = 0; segment < 3; ++segment) {
    CATCH_REQUIRE(buffer.RegisterNextSegment().ok());
  }

  const Status failure = buffer.Release();
  CATCH_CHECK(failure == InjectedFailure("cudaHostUnregister", failing_call));
  // The failed segment and those below it stay pinned, and the memory stays allocated.
  const std::size_t pinned_segments = 4 - failing_call;
  CATCH_CHECK(buffer);
  CATCH_CHECK(buffer.RegisteredBytes() == std::min(pinned_segments * kSegment, 2 * kSegment + PageSize()));
  CATCH_CHECK(Runtime().Calls().pinned.size() == pinned_segments);

  CATCH_REQUIRE(buffer.Release().ok());
  CATCH_CHECK_FALSE(buffer);
  CATCH_CHECK(buffer.RegisteredBytes() == 0U);
  std::vector<void*> unregistered{data + 2 * kSegment, data + kSegment, data};
  void* const retried = unregistered[failing_call - 1];
  unregistered.insert(unregistered.begin() + static_cast<std::ptrdiff_t>(failing_call), retried);
  const FakeCalls calls = Runtime().Calls();
  CATCH_CHECK(calls.unregistered == unregistered);
  CATCH_CHECK(calls.pinned.empty());
}

CATCH_TEST_CASE("HostStagingBufferTest.ReleaseInBackgroundUnpinsOnTheGivenDeviceBeforeTheNextRelease") {
  Runtime().Restart(FakeFailures{});
  HostStagingBuffer first = AllocateBuffer(kSegment + PageSize());
  CATCH_REQUIRE(first.RegisterNextSegment().ok());
  CATCH_REQUIRE(first.RegisterNextSegment().ok());
  HostStagingBuffer second = AllocateBuffer(PageSize());
  CATCH_REQUIRE(second.RegisterNextSegment().ok());
  char* const first_data = first.Data();
  void* const second_data = second.Data();

  HostStagingBuffer::ReleaseInBackground(std::move(first), 3);
  // Back-to-back closes hold one buffer at a time: the second release waits for the first.
  HostStagingBuffer::ReleaseInBackground(std::move(second), 5);
  FakeCalls calls = Runtime().Calls();
  CATCH_REQUIRE_FALSE(calls.devices.empty());
  CATCH_CHECK(calls.devices.front() == 3);
  CATCH_REQUIRE(calls.unregistered.size() >= 2U);
  CATCH_CHECK(calls.unregistered[0] == first_data + kSegment);
  CATCH_CHECK(calls.unregistered[1] == first_data);

  CATCH_REQUIRE(HostStagingBuffer::JoinBackgroundReleases().ok());
  calls = Runtime().Calls();
  CATCH_CHECK(calls.devices == (std::vector<int>{3, 5}));
  CATCH_CHECK(calls.unregistered == (std::vector<void*>{first_data + kSegment, first_data, second_data}));
  CATCH_CHECK(calls.pinned.empty());
}

CATCH_TEST_CASE("HostStagingBufferTest.JoinReportsAFailedBackgroundReleaseOnce") {
  const bool fail_set_device = GENERATE(true, false);
  CATCH_CAPTURE(fail_set_device);
  Runtime().Restart(fail_set_device ? FakeFailures{.set_device = {1}} : FakeFailures{.host_unregister = {1}});
  HostStagingBuffer buffer = AllocateBuffer(PageSize());
  CATCH_REQUIRE(buffer.RegisterNextSegment().ok());

  HostStagingBuffer::ReleaseInBackground(std::move(buffer), 1);
  const Status failure = HostStagingBuffer::JoinBackgroundReleases();
  CATCH_CHECK(failure == InjectedFailure(fail_set_device ? "cudaSetDevice" : "cudaHostUnregister", 1));
  CATCH_CHECK(HostStagingBuffer::JoinBackgroundReleases().ok());
}

CATCH_TEST_CASE("HostStagingBufferTest.UnpinMappingsInBackgroundUnpinsEverySegmentOnTheGivenDevice") {
  Runtime().Restart(FakeFailures{});
  // Nothing to unpin starts no thread.
  UnpinMappingsInBackground({}, 7);
  CATCH_REQUIRE(HostStagingBuffer::JoinBackgroundReleases().ok());
  CATCH_CHECK(Runtime().Calls().devices.empty());

  char mapping[3]{};
  const std::vector<char*> segments{mapping, mapping + 1, mapping + 2};
  for (char* segment : segments) {
    CATCH_REQUIRE(Runtime().Register(segment, 1, cuda::kHostRegisterReadOnly) == cuda::kSuccess);
  }
  UnpinMappingsInBackground(segments, 2);
  CATCH_REQUIRE(HostStagingBuffer::JoinBackgroundReleases().ok());
  const FakeCalls calls = Runtime().Calls();
  CATCH_CHECK(calls.devices == (std::vector<int>{2}));
  CATCH_CHECK(calls.unregistered == (std::vector<void*>{mapping, mapping + 1, mapping + 2}));
  CATCH_CHECK(calls.pinned.empty());
}

CATCH_TEST_CASE("HostStagingBufferTest.UnpinMappingsInBackgroundTriesEverySegmentAndJoinReportsTheFirstFailure") {
  Runtime().Restart(FakeFailures{.set_device = {1}, .host_unregister = {2}});
  char mapping[3]{};
  const std::vector<char*> segments{mapping, mapping + 1, mapping + 2};
  for (char* segment : segments) {
    CATCH_REQUIRE(Runtime().Register(segment, 1, cuda::kHostRegisterReadOnly) == cuda::kSuccess);
  }
  UnpinMappingsInBackground(segments, 2);
  const Status failure = HostStagingBuffer::JoinBackgroundReleases();
  CATCH_CHECK(failure == InjectedFailure("cudaSetDevice", 1));
  CATCH_CHECK(HostStagingBuffer::JoinBackgroundReleases().ok());
  const FakeCalls calls = Runtime().Calls();
  CATCH_CHECK(calls.unregistered == (std::vector<void*>{mapping, mapping + 1, mapping + 2}));
  CATCH_CHECK(calls.pinned == (std::set<void*>{mapping + 1}));
}

}  // namespace test

}  // namespace futuretensor
