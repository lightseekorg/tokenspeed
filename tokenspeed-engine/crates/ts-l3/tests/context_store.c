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

// Replaces only the unavailable SDK/network and its thread-local device context.
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pthread_t owner;
    size_t length;
    unsigned char data[512 * 1024];
} Client;
void *mooncake_store_create(void) {
    Client *s = calloc(1, sizeof(Client));
    s->owner = pthread_self();
    return s;
}
void mooncake_store_destroy(void *s) { free(s); }
int mooncake_store_setup(void *s, const char *host, const char *metadata,
    uint64_t segment, uint64_t local, const char *protocol,
    const char *device, const char *master) { return 0; }
int mooncake_store_register_buffer(void *raw, void *buffer, size_t size) {
    Client *s = raw;
    return pthread_equal(s->owner, pthread_self()) &&
        (uintptr_t)buffer % 4096 == 0 && size % 4096 == 0 ? 0 : -600;
}
int mooncake_store_unregister_buffer(void *raw, void *buffer) { return 0; }
int mooncake_store_batch_is_exist(void *raw, const char **keys, size_t n, int *out) {
    Client *s = raw;
    for (size_t i = 0; i < n; ++i) out[i] = s->length != 0;
    return 0;
}
int mooncake_store_batch_get_into(void *raw, const char **keys, void **buffers,
    const size_t *sizes, size_t n, int64_t *out) {
    Client *s = raw;
    for (size_t i = 0; i < n; ++i) {
        if (!s->length || sizes[i] < s->length) { out[i] = -704; continue; }
        memcpy(buffers[i], s->data, s->length);
        out[i] = s->length;
    }
    return 0;
}
int mooncake_store_batch_put_from(void *raw, const char **keys, void **buffers,
    const size_t *sizes, size_t n, const void *config, int *out) {
    Client *s = raw;
    for (size_t i = 0; i < n; ++i) {
        if (sizes[i] > sizeof(s->data)) { out[i] = -600; continue; }
        memcpy(s->data, buffers[i], sizes[i]); s->length = sizes[i]; out[i] = 0;
    }
    return 0;
}
int64_t mooncake_store_remove_by_regex(void *raw, const char *pattern, int force) {
    ((Client *)raw)->length = 0; return 1;
}
