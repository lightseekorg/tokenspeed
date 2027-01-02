cmake_minimum_required(VERSION 3.22)

project(tokenspeed_scheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(TOKENSPEED_SCHEDULER_BUILD_PYTHON "Build Python bindings" OFF)
option(TOKENSPEED_SCHEDULER_BUILD_TESTS "Build tests" OFF)
set(TOKENSPEED_SCHEDULER_SANITIZE "" CACHE STRING
    "Sanitizers to build the core library and everything linking it with, such as address;undefined (empty: none)")
if(TOKENSPEED_SCHEDULER_SANITIZE MATCHES "^(ON|TRUE|YES|Y|1)$")
    message(FATAL_ERROR "TOKENSPEED_SCHEDULER_SANITIZE lists sanitizers, such as address;undefined")
endif()
option(TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS
    "Fail the build on compiler warnings in the scheduler's own targets (CI turns this on)" OFF)

include(FetchContent)

set(Python_FIND_VIRTUALENV FIRST)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import tokenspeed_spdlog; print(tokenspeed_spdlog.cmake_prefix_path())"
    OUTPUT_VARIABLE tokenspeed_spdlog_ROOT
    ERROR_VARIABLE tokenspeed_spdlog_ERROR
    RESULT_VARIABLE tokenspeed_spdlog_RESULT
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT tokenspeed_spdlog_RESULT EQUAL 0)
    message(FATAL_ERROR "tokenspeed-spdlog is required. Install it with `pip install tokenspeed-spdlog`. ${tokenspeed_spdlog_ERROR}")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${tokenspeed_spdlog_ROOT}")
find_package(spdlog CONFIG REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)

add_library(tokenspeed_scheduler_core STATIC
    csrc/core/token_container.cpp

    csrc/resource/allocator/req_pool_allocator.cpp

    csrc/fsm/forward_events.cpp
    csrc/fsm/pd_events.cpp

    csrc/scheduler/operations/admission.cpp
    csrc/scheduler/operations/forward.cpp
    csrc/scheduler/operations/group_demands.cpp
    csrc/scheduler/operations/prefill_chunk.cpp
    csrc/scheduler/operations/retraction.cpp

    csrc/scheduler/capacity_model.cpp
    csrc/scheduler/held_write_backs.cpp
    csrc/scheduler/kv_cache_events.cpp
    csrc/scheduler/kv_event_reconciler.cpp
    csrc/scheduler/lone_request_recovery.cpp
    csrc/scheduler/request.cpp
    csrc/scheduler/types.cpp
    csrc/scheduler/peer_target_leases.cpp
    csrc/scheduler/prefill_decode_pacer.cpp
    csrc/scheduler/prefill_policy.cpp
    csrc/scheduler/prefill_scheduling.cpp
    csrc/scheduler/outside_event_handler.cpp
    csrc/scheduler/scheduler.cpp

    csrc/cache/core/cache_config.cpp
    csrc/cache/coordinator/cache_admission.cpp
    csrc/cache/coordinator/eviction_watermark.cpp
    csrc/cache/coordinator/session_registry.cpp
    csrc/cache/coordinator/cache_store.cpp
    csrc/cache/coordinator/gds_planner.cpp
    csrc/cache/coordinator/gds_rank_worker.cpp
    csrc/cache/coordinator/publication_preview.cpp
    csrc/cache/coordinator/gds_tiered.cpp
    csrc/cache/coordinator/cache_evictor.cpp
    csrc/cache/coordinator/cleaning_planner.cpp
    csrc/cache/coordinator/admission_history.cpp
    csrc/cache/coordinator/host_cache.cpp
    csrc/cache/coordinator/disk_cache.cpp
    csrc/cache/coordinator/prefix_prober.cpp
    csrc/cache/coordinator/storage_queries.cpp
    csrc/cache/coordinator/lone_request_admission.cpp
    csrc/cache/coordinator/cache_coordinator.cpp
    csrc/cache/coordinator/host_segments.cpp
    csrc/cache/core/cache_block_ref.cpp
    csrc/scheduler/operations/cache.cpp
    csrc/cache/tier/transfer_manager.cpp
    csrc/cache/tier/storage_manager.cpp
    csrc/cache/tier/shared_l2_pool.cpp
    csrc/cache/tier/shared_l2_proxy.cpp
    csrc/cache/tier/cleaning_ticket_builder.cpp
    csrc/cache/tier/disk_manager.cpp
    csrc/cache/tier/peer_exports.cpp
    csrc/cache/tier/peer_host_landings.cpp
    csrc/scheduler/operations/storage.cpp
    csrc/scheduler/operations/shared_l2.cpp
    csrc/scheduler/operations/disk.cpp
    csrc/scheduler/operations/peer.cpp
)

target_include_directories(tokenspeed_scheduler_core
    PUBLIC
        csrc
)

target_link_libraries(tokenspeed_scheduler_core
    PUBLIC
        OpenSSL::Crypto
        spdlog::spdlog
)

# OpenSSL 3.0 deprecates the one-shot SHA256_* API in favor of EVP_*. We keep
# the SHA256_* calls in prefix_hasher.h; suppress the deprecation warnings.
target_compile_definitions(tokenspeed_scheduler_core
    PUBLIC
        OPENSSL_SUPPRESS_DEPRECATED
)

# PUBLIC, so the tests, benchmarks and bindings that link the core are
# instrumented and linked with the sanitizer runtimes as well.
if(TOKENSPEED_SCHEDULER_SANITIZE)
    list(JOIN TOKENSPEED_SCHEDULER_SANITIZE "," tokenspeed_scheduler_sanitizers)
    target_compile_options(tokenspeed_scheduler_core
        PUBLIC
            -fsanitize=${tokenspeed_scheduler_sanitizers}
            -fno-omit-frame-pointer
    )
    target_link_options(tokenspeed_scheduler_core
        PUBLIC
            -fsanitize=${tokenspeed_scheduler_sanitizers}
    )
endif()

if(TOKENSPEED_SCHEDULER_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module
        OPTIONAL_COMPONENTS Development.SABIModule REQUIRED)
    nanobind_add_module(tokenspeed_scheduler_ext
        STABLE_ABI
        NB_SUPPRESS_WARNINGS
        bindings/python_module.cpp
    )

    target_link_libraries(tokenspeed_scheduler_ext
        PRIVATE
            tokenspeed_scheduler_core
    )

    target_include_directories(tokenspeed_scheduler_ext
        PRIVATE
            csrc
    )

    install(TARGETS tokenspeed_scheduler_ext
        LIBRARY DESTINATION tokenspeed_scheduler
    )
endif()

if(TOKENSPEED_SCHEDULER_BUILD_TESTS)
    target_compile_definitions(tokenspeed_scheduler_core PRIVATE TOKENSPEED_SCHEDULER_TESTING)
    enable_testing()
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        2b60af89e23d28eefc081bc930831ee9d45ea58b # v3.8.1
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(tokenspeed_scheduler_tests
        tests/cpp/test_held_write_backs.cpp
        tests/cpp/test_kv_event_prefix_view.cpp
        tests/cpp/test_kv_event_reconciler.cpp
        tests/cpp/test_prefix_hasher.cpp
        tests/cpp/test_profile_span.cpp
        tests/cpp/test_prefix_index.cpp
        tests/cpp/test_tail_table.cpp
        tests/cpp/test_boundary_tree.cpp
        tests/cpp/test_block_pool.cpp
        tests/cpp/test_independent_pool.cpp
        tests/cpp/test_cache_block_ref.cpp
        tests/cpp/test_full_attn_group.cpp
        tests/cpp/test_swa_group.cpp
        tests/cpp/test_swa_sink.cpp
        tests/cpp/test_match_host_pages.cpp
        tests/cpp/test_cache_coordinator.cpp
        tests/cpp/test_cache_coordinator_host_tier.cpp
        tests/cpp/test_cache_coordinator_tails_and_segments.cpp
        tests/cpp/test_cache_coordinator_host_segments.cpp
        tests/cpp/test_cache_coordinator_write_back.cpp
        tests/cpp/test_cache_coordinator_retraction_images.cpp
        tests/cpp/test_checkpoint_retention.cpp
        tests/cpp/test_gds_eviction.cpp
        tests/cpp/test_gds_async_ranker.cpp
        tests/cpp/test_checkpoint_demotion.cpp
        tests/cpp/test_peer_exports.cpp
        tests/cpp/test_peer_scheduler.cpp
        tests/cpp/test_peer_target_leases.cpp
        tests/cpp/test_storage_query.cpp
        tests/cpp/test_cleaning_ticket_builder.cpp
        tests/cpp/test_disk_tier.cpp
        tests/cpp/test_state_checkpoints.cpp
        tests/cpp/test_joint_match_invariants.cpp
        tests/cpp/test_forward_cache_ops.cpp
        tests/cpp/test_prefill_chunk.cpp
        tests/cpp/test_prefill_order.cpp
        tests/cpp/test_prefill_gate.cpp
        tests/cpp/test_group_demands.cpp
        tests/cpp/test_group_geometry.cpp
        tests/cpp/test_token_position_bounds.cpp
        tests/cpp/test_forward_batch.cpp
        tests/cpp/test_full_cache_benchmark.cpp
        tests/cpp/test_parent_fit_eviction.cpp
        tests/cpp/test_kv_cache_lifecycle.cpp
        tests/cpp/test_cache_scenarios.cpp
        tests/cpp/test_cache_scenarios_retraction.cpp
        tests/cpp/test_cache_scenarios_prefix_and_tiers.cpp
        tests/cpp/test_prefill_decode_pacer.cpp
        tests/cpp/test_prefill_policy.cpp
        tests/cpp/test_scheduler_plan.cpp
        tests/cpp/test_delayed_decode_admission.cpp
        tests/cpp/test_token_level_hits.cpp
        tests/cpp/test_outside_event_handler.cpp
        tests/cpp/test_pd_replayable.cpp
        tests/cpp/test_cache_operations.cpp
        tests/cpp/test_pending_prefix_store.cpp
        tests/cpp/test_req_pool_allocator.cpp
        tests/cpp/test_cache_event_ownership.cpp
        tests/cpp/test_forced_retraction_limit.cpp
        tests/cpp/test_capacity_model.cpp
        tests/cpp/test_shared_l2_pool.cpp
        tests/cpp/test_shared_l2_proxy.cpp
        tests/cpp/test_shadow_occupancy.cpp
        tests/cpp/test_cache_data_flow.cpp
        tests/cpp/test_flat_hash_map.cpp
        tests/cpp/test_closed_loop_random.cpp
        tests/cpp/test_peer_closed_loop_random.cpp
        tests/cpp/test_lone_request_compaction.cpp
        tests/cpp/test_utils.cpp
    )

    target_link_libraries(tokenspeed_scheduler_tests
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2WithMain
    )

    target_include_directories(tokenspeed_scheduler_tests
        PRIVATE
            csrc
            tests/cpp
    )

    include("${catch2_SOURCE_DIR}/extras/Catch.cmake")
    # PRE_TEST lists the tests when CTest runs, not at build time, so a build
    # never runs the (possibly sanitized) binary under the build tools.
    catch_discover_tests(tokenspeed_scheduler_tests DISCOVERY_MODE PRE_TEST)

    # Not registered with CTest: it reports timings on stdout rather than
    # asserting, so it is built on demand and read by a human.
    add_executable(tokenspeed_scheduler_gds_benchmark tests/cpp/benchmark_gds_recovery.cpp)
    target_link_libraries(tokenspeed_scheduler_gds_benchmark PRIVATE tokenspeed_scheduler_core)
    target_include_directories(tokenspeed_scheduler_gds_benchmark PRIVATE csrc tests/cpp)

    add_executable(tokenspeed_scheduler_gds_intervals_benchmark tests/cpp/benchmark_gds_intervals.cpp)
    target_link_libraries(tokenspeed_scheduler_gds_intervals_benchmark PRIVATE tokenspeed_scheduler_core)
    target_include_directories(tokenspeed_scheduler_gds_intervals_benchmark PRIVATE csrc tests/cpp)

    add_executable(tokenspeed_scheduler_hybrid_policy_benchmark tests/cpp/benchmark_hybrid_policy.cpp)
    target_link_libraries(tokenspeed_scheduler_hybrid_policy_benchmark PRIVATE tokenspeed_scheduler_core)
    target_include_directories(tokenspeed_scheduler_hybrid_policy_benchmark PRIVATE csrc tests/cpp)

    add_executable(tokenspeed_scheduler_hybrid_chain_eviction_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_hybrid_chain_eviction.cpp
    )
    target_link_libraries(tokenspeed_scheduler_hybrid_chain_eviction_benchmark PRIVATE tokenspeed_scheduler_core)
    target_include_directories(tokenspeed_scheduler_hybrid_chain_eviction_benchmark PRIVATE csrc tests/cpp)

    add_executable(tokenspeed_scheduler_hybrid_host_segments_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_hybrid_host_segments.cpp
    )
    target_link_libraries(tokenspeed_scheduler_hybrid_host_segments_benchmark PRIVATE tokenspeed_scheduler_core)
    target_include_directories(tokenspeed_scheduler_hybrid_host_segments_benchmark PRIVATE csrc tests/cpp)

    add_executable(tokenspeed_scheduler_cache_scan_benchmark
        tests/cpp/benchmark_cache_scans.cpp
    )

    target_link_libraries(tokenspeed_scheduler_cache_scan_benchmark
        PRIVATE
            tokenspeed_scheduler_core
    )

    target_include_directories(tokenspeed_scheduler_cache_scan_benchmark
        PRIVATE
            csrc
            tests/cpp
    )

    add_executable(tokenspeed_scheduler_block_pool_benchmark
        tests/cpp/benchmark_block_pool.cpp
    )

    target_link_libraries(tokenspeed_scheduler_block_pool_benchmark
        PRIVATE
            tokenspeed_scheduler_core
    )

    target_include_directories(tokenspeed_scheduler_block_pool_benchmark
        PRIVATE
            csrc
            tests/cpp
    )

    add_executable(tokenspeed_scheduler_group_allocator_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_group_allocator.cpp
    )

    target_link_libraries(tokenspeed_scheduler_group_allocator_benchmark
        PRIVATE
            tokenspeed_scheduler_core
    )

    target_include_directories(tokenspeed_scheduler_group_allocator_benchmark
        PRIVATE
            csrc
            tests/cpp
    )

    add_executable(tokenspeed_scheduler_forward_batch_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_forward_batch.cpp
    )

    target_link_libraries(tokenspeed_scheduler_forward_batch_benchmark
        PRIVATE
            tokenspeed_scheduler_core
    )

    add_executable(tokenspeed_scheduler_full_cache_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_full_cache.cpp
    )

    target_link_libraries(tokenspeed_scheduler_full_cache_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )

    add_executable(tokenspeed_scheduler_aged_cache_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_aged_cache.cpp
    )

    target_link_libraries(tokenspeed_scheduler_aged_cache_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )

    add_executable(tokenspeed_scheduler_decode_rounds_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_decode_rounds.cpp
    )

    target_link_libraries(tokenspeed_scheduler_decode_rounds_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )

    add_executable(tokenspeed_scheduler_host_stats_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_host_stats.cpp
    )

    target_link_libraries(tokenspeed_scheduler_host_stats_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )

    add_executable(tokenspeed_scheduler_waiting_queue_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_waiting_queue.cpp
    )

    target_link_libraries(tokenspeed_scheduler_waiting_queue_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )

    add_executable(tokenspeed_scheduler_hit_and_pinned_benchmark EXCLUDE_FROM_ALL
        tests/cpp/benchmark_hit_and_pinned.cpp
    )

    target_link_libraries(tokenspeed_scheduler_hit_and_pinned_benchmark
        PRIVATE
            tokenspeed_scheduler_core
            Catch2::Catch2
    )
endif()

# Warnings for the scheduler's own targets only: Catch2 and nanobind build
# in their own targets and keep their own flags. Designated initializers that
# leave members at their defaults are idiomatic here, hence
# -Wno-missing-field-initializers.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(tokenspeed_scheduler_warning_flags
        -Wall
        -Wextra
        -Wno-missing-field-initializers
        -Wnon-virtual-dtor
        -Woverloaded-virtual
        -Wshadow
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Match GCC's -Wshadow coverage (constructor parameters and uncaptured
        # lambda locals) so Clang builds catch the same regressions locally.
        list(APPEND tokenspeed_scheduler_warning_flags -Wshadow-all)
    endif()
    if(TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS)
        list(APPEND tokenspeed_scheduler_warning_flags -Werror)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # GCC's flow-sensitive warnings misfire inside libstdc++'s
            # optional, variant and allocator at -O2; report them, but do not
            # fail the build on them.
            list(APPEND tokenspeed_scheduler_warning_flags
                -Wno-error=maybe-uninitialized
                -Wno-error=free-nonheap-object
                -Wno-error=array-bounds
                -Wno-error=stringop-overflow
            )
            if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
                # GCC 13 flags references returned from functions that take a
                # temporary argument, such as a std::string built from a literal.
                list(APPEND tokenspeed_scheduler_warning_flags -Wno-error=dangling-reference)
            endif()
        endif()
    endif()
    get_directory_property(tokenspeed_scheduler_targets BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS tokenspeed_scheduler_targets)
        get_target_property(target_type ${target} TYPE)
        if(target MATCHES "^tokenspeed_scheduler_" AND NOT target_type STREQUAL "INTERFACE_LIBRARY")
            target_compile_options(${target} PRIVATE ${tokenspeed_scheduler_warning_flags})
        endif()
    endforeach()
endif()
