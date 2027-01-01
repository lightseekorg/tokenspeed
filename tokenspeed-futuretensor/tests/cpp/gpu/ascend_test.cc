// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/ascend.h"

#include <string>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor::test {

// The ACL kinds a loaded libascendcl.so expects, from aclrtMemcpyKind.
constexpr int kAclMemcpyHostToHost = 0;
constexpr int kAclMemcpyHostToDevice = 1;
constexpr int kAclMemcpyDeviceToHost = 2;
constexpr int kAclMemcpyDeviceToDevice = 3;
constexpr int kAclMemcpyDefault = 4;

constexpr int kCudaMemcpyHostToHost = 0;
constexpr int kCudaMemcpyDeviceToHost = 2;
constexpr int kCudaMemcpyDeviceToDevice = 3;
constexpr int kCudaMemcpyDefault = 4;

CATCH_TEST_CASE("AscendTest.TranslatesTheCudaMemcpyKindsTheLoaderUses") {
  CATCH_CHECK(ascend::MemcpyKind(kCudaMemcpyHostToHost) == kAclMemcpyHostToHost);
  CATCH_CHECK(ascend::MemcpyKind(cuda::kMemcpyHostToDevice) == kAclMemcpyHostToDevice);
  CATCH_CHECK(ascend::MemcpyKind(kCudaMemcpyDeviceToHost) == kAclMemcpyDeviceToHost);
  CATCH_CHECK(ascend::MemcpyKind(kCudaMemcpyDeviceToDevice) == kAclMemcpyDeviceToDevice);
  CATCH_CHECK(ascend::MemcpyKind(kCudaMemcpyDefault) == kAclMemcpyDefault);
}

CATCH_TEST_CASE("AscendTest.RegistersHostMemoryReadOnlyOnlyWhenAsked") {
  CATCH_CHECK(ascend::HostRegisterFlag(cuda::kHostRegisterDefault) == 0x02);
  CATCH_CHECK(ascend::HostRegisterFlag(cuda::kHostRegisterReadOnly) == 0x0a);
}

CATCH_TEST_CASE("AscendTest.ReportsAnEventAsNotReadyUntilItIsRecordedComplete") {
  constexpr int kAclEventRecordedNotReady = 0;
  constexpr int kAclEventRecordedComplete = 1;
  CATCH_CHECK(ascend::EventQueryError(kAclEventRecordedNotReady) == cuda::kErrorNotReady);
  CATCH_CHECK(ascend::EventQueryError(kAclEventRecordedComplete) == cuda::kSuccess);
}

// Nothing links or loads a device runtime into this test binary, so the binding finds none of the three.
CATCH_TEST_CASE("AscendTest.NamesEveryRuntimeItLooksForWhenNoneIsLoaded") {
  const Result<> initialized = cuda::Init();
  CATCH_REQUIRE_FALSE(initialized.ok());
  CATCH_CHECK(initialized.status().code() == StatusCode::kUnavailable);
  const std::string message{initialized.status().message()};
  CATCH_CHECK(message.contains("AscendCL"));
  CATCH_CHECK(message.contains("CUDA"));
  CATCH_CHECK(message.contains("HIP"));
}

}  // namespace futuretensor::test
