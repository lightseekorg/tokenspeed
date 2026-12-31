cmake_minimum_required(VERSION 3.28)

project(futuretensor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++ modules: skip the per-file scan for them, which with clang also needs clang-scan-deps.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(FUTURETENSOR_BUILD_PYTHON "Build Python bindings" OFF)
option(FUTURETENSOR_BUILD_TESTS "Build tests" OFF)
option(FUTURETENSOR_BUILD_BENCHMARKS "Build CPU benchmarks" OFF)

find_package(Threads REQUIRED)

# Dependencies are archives checked by hash, so there is no git history to clone. EXCLUDE_FROM_ALL builds only
# the targets that are used. Abseil is built from source, static and with hidden visibility, so the copy in the
# Python extension cannot meet another Abseil loaded into the same process.
include(FetchContent)
set(ABSL_PROPAGATE_CXX_STD ON)
FetchContent_Declare(
    absl
    # LTS 20260526.0
    URL      https://github.com/abseil/abseil-cpp/archive/5650e9cf76d3be4318d5fa3af38ee483ddfd5e4a.tar.gz
    URL_HASH SHA256=bac569e31429f85d7bdd9f90e4767442faf9c8fa1def08a66a7d5d78e0fba204
    EXCLUDE_FROM_ALL
)
FetchContent_Declare(
    fmt
    # 12.2.1
    URL      https://github.com/fmtlib/fmt/archive/208219daff58f2a7438f6931cc2ddc358acf33ef.tar.gz
    URL_HASH SHA256=c1106d5352f722a9ed1a822ec64d8ac6513db865bd218cb5e89a6a560c35a3b6
    EXCLUDE_FROM_ALL
)
# Babylon and simdjson are only unpacked, and the files used are compiled below: a SOURCE_SUBDIR without a
# CMakeLists.txt keeps their own builds out.
FetchContent_Declare(
    babylon
    # v1.4.4
    URL      https://github.com/baidu/babylon/archive/628270a6e6da4efce3cb034dc55cac802e5c691a.tar.gz
    URL_HASH SHA256=f6e52e6415faa749ba885eeff4a458a7344792c7104c90f7535319cdf18d9c6f
    SOURCE_SUBDIR none
)
FetchContent_Declare(
    simdjson
    URL      https://github.com/simdjson/simdjson/archive/refs/tags/v5.6.0.tar.gz
    URL_HASH SHA256=c06a2f5a9d06affb1e6025203eb0b3fd7312ff7d69ab0cbd784cf1630a7b5c95
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(absl fmt babylon simdjson)

# fmt's code is inline and one copy serves the whole extension, so the binding, built with
# exceptions, must agree with the core that a formatting error aborts.
target_compile_definitions(fmt-header-only INTERFACE FMT_USE_EXCEPTIONS=0)

# Only Babylon's executor is compiled: the full library also wants protobuf and Boost. Its headers include fmt.
add_library(futuretensor_babylon STATIC
    ${babylon_SOURCE_DIR}/src/babylon/basic_executor.cpp
    ${babylon_SOURCE_DIR}/src/babylon/concurrent/counter.cpp
    ${babylon_SOURCE_DIR}/src/babylon/executor.cpp
    ${babylon_SOURCE_DIR}/src/babylon/new.cpp
)
target_include_directories(futuretensor_babylon SYSTEM PUBLIC ${babylon_SOURCE_DIR}/src)
target_link_libraries(futuretensor_babylon PUBLIC absl::base absl::time fmt::fmt-header-only Threads::Threads)
target_compile_options(futuretensor_babylon PRIVATE -w -fno-exceptions)

# The JSON of safetensors headers. One file is the whole library; without exceptions an error is a code.
add_library(futuretensor_simdjson STATIC ${simdjson_SOURCE_DIR}/singleheader/simdjson.cpp)
target_include_directories(futuretensor_simdjson SYSTEM PUBLIC ${simdjson_SOURCE_DIR}/singleheader)
target_compile_definitions(futuretensor_simdjson PUBLIC SIMDJSON_EXCEPTIONS=0)
target_compile_options(futuretensor_simdjson PRIVATE -w -fno-exceptions)

add_library(futuretensor_core STATIC
    src/futuretensor/base/assert.cc
    src/futuretensor/base/stats.cc

    src/futuretensor/control/control_protocol.cc
    src/futuretensor/control/tcp_handshake.cc
    src/futuretensor/control/tcp_socket.cc
    src/futuretensor/control/tcp_transport.cc

    src/futuretensor/fiber/epoll.cc
    src/futuretensor/fiber/pollable_fd.cc
    src/futuretensor/fiber/reactor.cc

    src/futuretensor/gpu/cuda.cc
    src/futuretensor/gpu/dynamic_library.cc
    src/futuretensor/gpu/nccl.cc

    src/futuretensor/io/host_staging_buffer.cc
    src/futuretensor/io/io_backend.cc
    src/futuretensor/io/mmap_backend.cc
    src/futuretensor/io/mooncake_backend.cc
    src/futuretensor/io/uring_backend.cc
    src/futuretensor/io/uring_ring.cc

    src/futuretensor/loader/buffer_allocator.cc
    src/futuretensor/loader/coordinator.cc
    src/futuretensor/loader/data_type.cc
    src/futuretensor/loader/device_affinity.cc
    src/futuretensor/loader/device_manager.cc
    src/futuretensor/loader/device_tensors.cc
    src/futuretensor/loader/load_outcome.cc
    src/futuretensor/loader/load_plan.cc
    src/futuretensor/loader/load_stats.cc
    src/futuretensor/loader/loader.cc
    src/futuretensor/loader/loader_workers.cc
    src/futuretensor/loader/read_assigner.cc
    src/futuretensor/loader/read_order.cc
    src/futuretensor/loader/read_scheduler.cc
    src/futuretensor/loader/safetensors_header.cc
    src/futuretensor/loader/staging_copy.cc
    src/futuretensor/loader/storage_io.cc
    src/futuretensor/loader/tensor_index.cc
    src/futuretensor/loader/transfer.cc
    src/futuretensor/loader/transfer_window.cc
)

target_include_directories(futuretensor_core
    PUBLIC
        src
)

target_link_libraries(futuretensor_core
    PUBLIC
        absl::flat_hash_map
        absl::status
        absl::statusor
        absl::synchronization
        absl::time
        fmt::fmt-header-only
        futuretensor_babylon
        Threads::Threads
        ${CMAKE_DL_LIBS}
    PRIVATE
        futuretensor_simdjson
)

# No exceptions in the core: a failure is a Status and a broken invariant aborts. The Python binding alone is
# built with them, to raise Python errors.
target_compile_options(futuretensor_core
    PRIVATE
        -Wall -Wextra -Werror -fno-exceptions
        # GCC 13 reports the Status of a ready Future<> that a continuation
        # has just consumed as possibly uninitialized.
        $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>
)

if(FUTURETENSOR_BUILD_PYTHON)
    set(Python_FIND_VIRTUALENV FIRST)
    find_package(Python COMPONENTS Interpreter Development.Module
        OPTIONAL_COMPONENTS Development.SABIModule REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
        COMMAND_ERROR_IS_FATAL ANY
    )
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(futuretensor_python
        STABLE_ABI
        NB_STATIC
        src/futuretensor/io/page_cache.cc
        src/futuretensor/python/dlpack_capsule.cc
        src/futuretensor/python/indexed_load_plan_bindings.cc
        src/futuretensor/python/module.cc
    )
    set_target_properties(futuretensor_python PROPERTIES OUTPUT_NAME _C)

    target_link_libraries(futuretensor_python
        PRIVATE
            futuretensor_core
    )

    target_compile_options(futuretensor_python
        PRIVATE
            -Wall -Wextra -Werror
    )

    install(TARGETS futuretensor_python LIBRARY DESTINATION futuretensor)
endif()

if(FUTURETENSOR_BUILD_TESTS)
    enable_testing()
    # Some tests assert from threads they start.
    set(CATCH_CONFIG_THREAD_SAFE_ASSERTIONS ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        Catch2
        URL      https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
        URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(futuretensor_tests
        tests/cpp/base/result_test.cc
        tests/cpp/base/stats_test.cc

        tests/cpp/control/control_port_test.cc
        tests/cpp/control/control_protocol_test.cc
        tests/cpp/control/control_routing_test.cc
        tests/cpp/control/tcp_transport_test.cc
        tests/cpp/control/timeout_test.cc

        tests/cpp/fiber/channel_test.cc
        tests/cpp/fiber/epoll_test.cc
        tests/cpp/fiber/future_test.cc
        tests/cpp/fiber/pollable_fd_test.cc
        tests/cpp/fiber/reactor_test.cc

        tests/cpp/io/io_backend_test.cc
        tests/cpp/io/page_cache_test.cc
        tests/cpp/io/read_attempt_test.cc
        tests/cpp/io/read_completions_test.cc
        tests/cpp/io/host_staging_buffer_test.cc

        tests/cpp/loader/buffer_allocator_test.cc
        tests/cpp/loader/device_affinity_test.cc
        tests/cpp/loader/device_tensors_test.cc
        tests/cpp/loader/load_outcome_test.cc
        tests/cpp/loader/load_plan_test.cc
        tests/cpp/loader/load_stats_test.cc
        tests/cpp/loader/offer_admissions_test.cc
        tests/cpp/loader/put_sequences_test.cc
        tests/cpp/loader/read_assigner_test.cc
        tests/cpp/loader/read_scheduler_test.cc
        tests/cpp/loader/read_slot_stats_test.cc
        tests/cpp/loader/room_queue_test.cc
        tests/cpp/loader/safetensors_header_test.cc
        tests/cpp/loader/staging_copy_test.cc
        tests/cpp/loader/staging_reservations_test.cc
        tests/cpp/loader/tensor_index_test.cc
        tests/cpp/loader/transfer_ring_test.cc
        tests/cpp/loader/read_scheduler_model_test.cc
        tests/cpp/loader/read_order_test.cc
        tests/cpp/loader/transfer_ring_model_test.cc
    )

    # Keep the test CUDA stream and event definitions out of the other tests.
    add_executable(stream_queue_tests tests/cpp/loader/stream_queue_test.cc)
    add_executable(loader_simulation_tests
        tests/cpp/loader/fake_gpu.cc
        tests/cpp/loader/loader_test.cc
    )
    add_executable(tcp_deadline_tests tests/cpp/control/tcp_deadline_test.cc)
    # tests/cpp/support/fake_clock.h replaces the clock in the targets whose tests include it.
    target_link_options(futuretensor_tests PRIVATE "LINKER:--wrap=clock_gettime")
    target_link_options(tcp_deadline_tests PRIVATE "LINKER:--wrap=clock_gettime")
    add_dependencies(futuretensor_tests stream_queue_tests loader_simulation_tests tcp_deadline_tests)

    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch)
    foreach(target IN ITEMS futuretensor_tests stream_queue_tests loader_simulation_tests tcp_deadline_tests)
        target_include_directories(${target} PRIVATE tests/cpp)
        target_link_libraries(${target} PRIVATE futuretensor_core Catch2::Catch2WithMain)
        # Catch2 ends a test on a failed REQUIRE or a SKIP by throwing, so the tests keep exceptions.
        target_compile_options(${target}
            PRIVATE
                -Wall -Wextra -Werror
                # GCC 13 reports the move of an absl::StatusOr<int> out of a
                # std::optional it has just engaged as possibly uninitialized.
                $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>
        )
        if(target STREQUAL "loader_simulation_tests" OR target STREQUAL "tcp_deadline_tests")
            catch_discover_tests(${target} PROPERTIES TIMEOUT 20)
        else()
            catch_discover_tests(${target})
        endif()
    endforeach()
endif()

if(FUTURETENSOR_BUILD_BENCHMARKS)
    if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(WARNING "Use -DCMAKE_BUILD_TYPE=Release for benchmark comparisons")
    endif()
    set(BENCHMARK_ENABLE_TESTING OFF)
    set(BENCHMARK_ENABLE_INSTALL OFF)
    FetchContent_Declare(
        googlebenchmark
        URL      https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
        URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(futuretensor_benchmarks
        benchmarks/cpp/load_plan_benchmark.cc
        benchmarks/cpp/read_benchmark.cc
        benchmarks/cpp/transfer_benchmark.cc
    )
    target_include_directories(futuretensor_benchmarks PRIVATE tests/cpp)
    target_link_libraries(futuretensor_benchmarks PRIVATE futuretensor_core benchmark::benchmark_main)
    target_compile_options(futuretensor_benchmarks PRIVATE -Wall -Wextra -Werror -fno-exceptions)

    add_executable(futuretensor_read_plan_simulation benchmarks/cpp/read_plan_simulation.cc)
    target_link_libraries(futuretensor_read_plan_simulation PRIVATE futuretensor_core)
    target_compile_options(futuretensor_read_plan_simulation PRIVATE -Wall -Wextra -Werror -fno-exceptions)
endif()
