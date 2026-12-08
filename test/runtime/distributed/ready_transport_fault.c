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

//! One prefill and two decode peers, using the synchronous native CPU
//! transport fixture. The target owns a different slot and different pages.

// Test-only native ABI proxy. Every transfer executes against the real library.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void *real_library;
static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static atomic_int intercepted = 0;

static void initialize(void) {
    const char *path = getenv("TS_READY_REAL_LIBRARY");
    if (!path || path[0] != '/') {
        fprintf(stderr, "fault proxy requires absolute TS_READY_REAL_LIBRARY\n");
        abort();
    }
    real_library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!real_library) {
        fprintf(stderr, "fault proxy dlopen failed: %s\n", dlerror());
        abort();
    }
}

static void *symbol(const char *name) {
    pthread_once(&initialized, initialize);
    void *result = dlsym(real_library, name);
    if (!result) {
        fprintf(stderr, "fault proxy missing %s: %s\n", name, dlerror());
        abort();
    }
    return result;
}

static double monotonic(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

static void event(const char *root, const char *operation, const char *stage,
                  const char *mode, int rc) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/events-%ld.jsonl", root, (long)getpid()) >= (int)sizeof(path))
        abort();
    FILE *out = fopen(path, "a");
    if (!out) abort();
    fprintf(out, "{\"pid\":%ld,\"operation\":\"%s\",\"stage\":\"%s\","
                 "\"mode\":\"%s\",\"real_rc\":%d,\"monotonic\":%.9f}\n",
            (long)getpid(), operation, stage, mode, rc, monotonic());
    if (fflush(out) || fclose(out)) abort();
}

static int after_real_write(const char *operation, int rc) {
    const char *mode = getenv("TS_READY_FAULT_MODE");
    if (!mode || !strcmp(mode, "off")) return rc;
    char name[32] = {0};
    if (pthread_getname_np(pthread_self(), name, sizeof(name)) || strcmp(name, "ts-ready-write"))
        return rc;
    int expected = 0;
    if (!atomic_compare_exchange_strong(&intercepted, &expected, 1)) return rc;
    const char *root = getenv("TS_READY_FAULT_ROOT");
    if (!root || root[0] != '/') abort();
    event(root, operation, "real_write_returned", mode, rc);
    if (rc) return rc; // Preserve genuine native failure; it cannot pass the injected-success precondition.
    if (!strcmp(mode, "error-after-success")) {
        event(root, operation, "injected_error", mode, rc);
        return -EIO;
    }
    if (strcmp(mode, "hold-success")) abort();
    const char *budget = getenv("TS_READY_FAULT_MAX_WAIT_S");
    if (!budget || strtoul(budget, NULL, 10) == 0) abort();
    double end = monotonic() + strtoul(budget, NULL, 10);
    char gate[4096];
    if (snprintf(gate, sizeof(gate), "%s/release", root) >= (int)sizeof(gate)) abort();
    while (access(gate, F_OK)) {
        if (monotonic() >= end) {
            event(root, operation, "gate_timeout", mode, rc);
            return -ETIMEDOUT;
        }
        struct timespec pause = {.tv_sec = 0, .tv_nsec = 20000000};
        nanosleep(&pause, NULL);
    }
    event(root, operation, "released", mode, rc);
    return rc;
}

// Reserve interception before submitting a shortened call. Calls on every
// other thread and every later call keep the original native ABI behavior.
static int take_partial(void) {
    const char *mode = getenv("TS_READY_FAULT_MODE");
    if (!mode || strcmp(mode, "partial-write-error")) return 0;
    char name[32] = {0};
    if (pthread_getname_np(pthread_self(), name, sizeof(name)) || strcmp(name, "ts-ready-write"))
        return 0;
    int expected = 0;
    return atomic_compare_exchange_strong(&intercepted, &expected, 1);
}

static void partial_event(const char *operation, const char *stage, int rc,
                          uint64_t requested, uint64_t submitted) {
    const char *root = getenv("TS_READY_FAULT_ROOT");
    if (!root || root[0] != '/') abort();
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/events-%ld.jsonl", root, (long)getpid()) >= (int)sizeof(path))
        abort();
    FILE *out = fopen(path, "a");
    if (!out) abort();
    fprintf(out, "{\"pid\":%ld,\"operation\":\"%s\",\"stage\":\"%s\","
                 "\"mode\":\"partial-write-error\",\"real_rc\":%d,\"monotonic\":%.9f,"
                 "\"requested_bytes\":%llu,\"submitted_bytes\":%llu,"
                 "\"copied_bytes\":%llu,\"unsubmitted_bytes\":%llu}\n",
            (long)getpid(), operation, stage, rc, monotonic(),
            (unsigned long long)requested, (unsigned long long)submitted,
            (unsigned long long)(rc == 0 ? submitted : 0),
            (unsigned long long)(requested - submitted));
    if (fflush(out) || fclose(out)) abort();
}

static int invalid_partial(const char *operation) {
    partial_event(operation, "partial_invalid", -EINVAL, 0, 0);
    return -EINVAL;
}

static int partial_result(const char *operation, int rc, uint64_t requested, uint64_t submitted) {
    partial_event(operation, "real_partial_write_returned", rc, requested, submitted);
    if (rc) return rc; // A genuine native failure cannot prove a completed subset.
    partial_event(operation, "injected_error", rc, requested, submitted);
    return -EIO;
}

typedef int (*SpanWrite)(void *, const char *, const uint64_t *, const uint64_t *, const uint64_t *, size_t);
typedef int (*PageWrite)(void *, const char *, const int64_t *, const int64_t *, size_t, const int64_t *, size_t, size_t);

static int partial_spans(const char *operation, void *engine, const char *session,
                         const uint64_t *a, const uint64_t *b, const uint64_t *sizes, size_t count) {
    if (!count || !sizes[0]) return invalid_partial(operation);
    uint64_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] > UINT64_MAX - total) return invalid_partial(operation);
        total += sizes[i];
    }
    uint64_t copied = sizes[0] > 1 ? sizes[0] / 2 : 1;
    if (copied >= total) return invalid_partial(operation);
    int rc = ((SpanWrite)symbol(operation))(engine, session, a, b, &copied, 1);
    return partial_result(operation, rc, total, copied);
}

static int partial_pages(const char *operation, void *engine, const char *session,
                         const int64_t *a, const int64_t *b, size_t count,
                         const int64_t *fields, size_t field_count, size_t batch) {
    if (!count || !field_count || field_count > SIZE_MAX / 5 || !batch || fields[4] <= 0)
        return invalid_partial(operation);
    uint64_t per_page = 0;
    for (size_t f = 0; f < field_count; ++f) {
        if (fields[f * 5 + 4] <= 0 || (uint64_t)fields[f * 5 + 4] > UINT64_MAX - per_page)
            return invalid_partial(operation);
        per_page += (uint64_t)fields[f * 5 + 4];
    }
    if (count > UINT64_MAX / per_page) return invalid_partial(operation);
    uint64_t total = per_page * count;
    int64_t first[5];
    memcpy(first, fields, sizeof(first));
    first[4] = first[4] > 1 ? first[4] / 2 : 1;
    if ((uint64_t)first[4] >= total) return invalid_partial(operation);
    // Keep the real page addresses/strides. Submit only the first field of
    // the first page; the real library performs the RDMA, never this proxy.
    int rc = ((PageWrite)symbol(operation))(engine, session, a, b, 1, first, 1, batch);
    return partial_result(operation, rc, total, (uint64_t)first[4]);
}

int ts_mooncake_abi_version(void) {
    return ((int (*)(void))symbol("ts_mooncake_abi_version"))();
}
void *ts_mooncake_create(const char *host, const char *protocol, const char *device, const char *metadata) {
    return ((void *(*)(const char *, const char *, const char *, const char *))symbol("ts_mooncake_create"))(host, protocol, device, metadata);
}
void ts_mooncake_destroy(void *engine) {
    ((void (*)(void *))symbol("ts_mooncake_destroy"))(engine);
}
int ts_mooncake_rpc_port(void *engine) {
    return ((int (*)(void *))symbol("ts_mooncake_rpc_port"))(engine);
}
int ts_mooncake_register(void *engine, void *address, size_t size) {
    return ((int (*)(void *, void *, size_t))symbol("ts_mooncake_register"))(engine, address, size);
}
int ts_mooncake_unregister(void *engine, void *address) {
    return ((int (*)(void *, void *))symbol("ts_mooncake_unregister"))(engine, address);
}
#define SPANS(name, fault) \
int name(void *engine, const char *session, const uint64_t *a, const uint64_t *b, const uint64_t *sizes, size_t count) { \
    if (fault && take_partial()) return partial_spans(#name, engine, session, a, b, sizes, count); \
    int rc = ((SpanWrite)symbol(#name))(engine, session, a, b, sizes, count); \
    return fault ? after_real_write(#name, rc) : rc; \
}
#define PAGES(name, fault) \
int name(void *engine, const char *session, const int64_t *a, const int64_t *b, size_t count, const int64_t *fields, size_t field_count, size_t batch) { \
    if (fault && take_partial()) return partial_pages(#name, engine, session, a, b, count, fields, field_count, batch); \
    int rc = ((PageWrite)symbol(#name))(engine, session, a, b, count, fields, field_count, batch); \
    return fault ? after_real_write(#name, rc) : rc; \
}
SPANS(ts_mooncake_write, 1)
SPANS(ts_mooncake_read, 0)
PAGES(ts_mooncake_write_pages, 1)
PAGES(ts_mooncake_read_pages, 0)
