// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/dynamic_library.h"

// AscendCL behind the cuda::Api table: the same loader path drives an NPU, with the ACL ABI declared in the
// adapter instead of included from CANN headers, as gpu/cuda.cc does for CUDA and HIP.
namespace futuretensor::ascend {

// Bind the AscendCL entry points of an already-loaded libascendcl.so and return the table of wrappers that
// call them. One process binds once: the wrappers share the bound runtime.
Result<cuda::Api> Bind(const dl::DynamicLibrary& library);

// The ACL memcpy kind for a CUDA one, such as cuda::kMemcpyHostToDevice. Host to device, device to host and
// device to device carry over; a kind ACL does not have, such as cudaMemcpyDefault, becomes host to host.
int MemcpyKind(int cuda_memcpy_kind);

// The ACL host registration type for CUDA host registration flags: a read-only mapping keeps that attribute,
// and every other mapping is registered mapped.
unsigned HostRegisterFlag(unsigned cuda_host_register_flags);

// The cuda::Error reporting an ACL recorded event status: kErrorNotReady until the recorded work completes.
cuda::Error EventQueryError(int recorded_status);

}  // namespace futuretensor::ascend
