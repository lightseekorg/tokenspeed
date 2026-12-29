# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""In-process CUPTI Activity collector for CUDA Graph & Eager Perfetto timelines.

Captures GPU kernel/memcpy/memset activity records with exact ``graphNodeId``
and ``externalCorrelationId`` directly inside the serving process (without
requiring an external ``nsys`` wrapper), attributes replay GPU intervals back
to Op / Layer / Model scopes, computes MFU / Est.MBU via ``analyze_utilization``,
and exports Perfetto-compatible Chrome trace ``.trace.json.gz`` files.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from tokenspeed_kernel.op_profile import CostRegistry, ProfileSession
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    _torch_trace_args,
    analyze_utilization,
    compute_concurrent_overlap_ns,
    compute_pdl_event_attribution,
    subtract_observer_overhead_ns,
)

logger = logging.getLogger(__name__)

_CPP_SOURCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime_api.h>
#include <cupti.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Dynamically resolved CUPTI / CUDA Runtime entry points so we share the exact
// already-loaded libcupti.so / libcudart.so in the host process.
struct CuptiApi {
    void* cupti_handle = nullptr;
    void* cudart_handle = nullptr;
    std::string cupti_path;
    std::string cudart_path;

    CUptiResult (*subscribe)(CUpti_SubscriberHandle*, CUpti_CallbackFunc, void*) = nullptr;
    CUptiResult (*unsubscribe)(CUpti_SubscriberHandle) = nullptr;
    CUptiResult (*enableCallback)(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId) = nullptr;
    CUptiResult (*getGraphNodeId)(CUgraphNode, uint64_t*) = nullptr;
    CUptiResult (*getGraphId)(CUgraph, uint32_t*) = nullptr;
    CUptiResult (*getTimestamp)(uint64_t*) = nullptr;
    CUptiResult (*actRegisterCallbacks)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc) = nullptr;
    CUptiResult (*actEnable)(CUpti_ActivityKind) = nullptr;
    CUptiResult (*actDisable)(CUpti_ActivityKind) = nullptr;
    CUptiResult (*actFlushAll)(uint32_t) = nullptr;
    CUptiResult (*actGetNextRecord)(uint8_t*, size_t, CUpti_Activity**) = nullptr;
    CUptiResult (*actGetNumDroppedRecords)(CUcontext, uint32_t, size_t*) = nullptr;
    CUptiResult (*actPushExtCorr)(CUpti_ExternalCorrelationKind, uint64_t) = nullptr;
    CUptiResult (*actPopExtCorr)(CUpti_ExternalCorrelationKind, uint64_t*) = nullptr;
    CUptiResult (*getResultString)(CUptiResult, const char**) = nullptr;

    cudaError_t (*streamGetCaptureInfo_v2)(
        cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*,
        cudaGraph_t*, const cudaGraphNode_t**, size_t*) = nullptr;
    cudaError_t (*streamGetCaptureInfo_v3)(
        cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*,
        cudaGraph_t*, const cudaGraphNode_t**, const void**, size_t*) = nullptr;
    cudaError_t (*graphGetNodes)(cudaGraph_t, cudaGraphNode_t*, size_t*) = nullptr;
    cudaError_t (*graphNodeGetType)(cudaGraphNode_t, cudaGraphNodeType*) = nullptr;
};

constexpr CUpti_ActivityKind kActivityKinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
    CUPTI_ACTIVITY_KIND_MEMCPY,
    CUPTI_ACTIVITY_KIND_MEMSET,
    CUPTI_ACTIVITY_KIND_RUNTIME,
    CUPTI_ACTIVITY_KIND_DRIVER,
    CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
};

CuptiApi g_api;
std::mutex g_init_mu;
bool g_api_loaded = false;
bool g_tracker_initialized = false;
bool g_callbacks_registered = false;
bool g_activity_active = false;
CUpti_SubscriberHandle g_subscriber = nullptr;

std::mutex g_clone_mu;
std::unordered_map<uint64_t, uint64_t> g_clone_map;

struct KernelRec {
    std::string name;
    uint32_t device, stream, corr_id, graph_id;
    uint64_t start, end, graph_node_id;
    int32_t gx, gy, gz, bx, by, bz;
    uint16_t regs;
    int32_t static_smem, dyn_smem;
};

struct MemcpyRec {
    uint8_t copy_kind;
    uint64_t bytes, start, end, graph_node_id;
    uint32_t device, stream, corr_id, graph_id;
};

struct MemsetRec {
    uint64_t bytes, start, end, graph_node_id;
    uint32_t device, stream, corr_id, graph_id;
};

std::mutex g_act_mu;
std::vector<KernelRec> g_kernels;
std::vector<MemcpyRec> g_memcpys;
std::vector<MemsetRec> g_memsets;
std::unordered_map<uint32_t, uint64_t> g_ext_corr;
uint64_t g_dropped_records = 0;
uint64_t g_parse_errors = 0;

void clear_activity_records() {
    std::lock_guard<std::mutex> alk(g_act_mu);
    g_kernels.clear();
    g_memcpys.clear();
    g_memsets.clear();
    g_ext_corr.clear();
    g_dropped_records = 0;
    g_parse_errors = 0;
}

template <typename Fn>
bool load_sym(void* handle, const char* name, Fn& out, std::string& err) {
    void* sym = dlsym(handle, name);
    if (!sym) {
        const char* dlerr = dlerror();
        err = std::string("dlsym failed for ") + name + ": " + (dlerr ? dlerr : "unknown");
        return false;
    }
    out = reinterpret_cast<Fn>(sym);
    return true;
}

void* dlopen_lib(const char* path, const char* label, std::string& err) {
    void* h = dlopen(path, RTLD_NOLOAD | RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        const char* dlerr = dlerror();
        err = std::string("dlopen ") + label + " failed (" + path + "): " + (dlerr ? dlerr : "unknown");
    }
    return h;
}

bool ensure_api_loaded(const char* cupti_path, const char* cudart_path, std::string& err) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_api_loaded) return true;
    void* ch = dlopen_lib(cupti_path, "CUPTI", err);
    if (!ch) return false;
    void* rh = dlopen_lib(cudart_path, "CUDART", err);
    if (!rh) return false;
    g_api.cupti_handle = ch;
    g_api.cudart_handle = rh;
    g_api.cupti_path = cupti_path;
    g_api.cudart_path = cudart_path;

    if (!load_sym(ch, "cuptiSubscribe", g_api.subscribe, err)) return false;
    if (!load_sym(ch, "cuptiUnsubscribe", g_api.unsubscribe, err)) return false;
    if (!load_sym(ch, "cuptiEnableCallback", g_api.enableCallback, err)) return false;
    if (!load_sym(ch, "cuptiGetGraphNodeId", g_api.getGraphNodeId, err)) return false;
    if (!load_sym(ch, "cuptiGetGraphId", g_api.getGraphId, err)) return false;
    if (!load_sym(ch, "cuptiGetTimestamp", g_api.getTimestamp, err)) return false;
    if (!load_sym(ch, "cuptiActivityRegisterCallbacks", g_api.actRegisterCallbacks, err)) return false;
    if (!load_sym(ch, "cuptiActivityEnable", g_api.actEnable, err)) return false;
    if (!load_sym(ch, "cuptiActivityDisable", g_api.actDisable, err)) return false;
    if (!load_sym(ch, "cuptiActivityFlushAll", g_api.actFlushAll, err)) return false;
    if (!load_sym(ch, "cuptiActivityGetNextRecord", g_api.actGetNextRecord, err)) return false;
    if (!load_sym(ch, "cuptiActivityGetNumDroppedRecords", g_api.actGetNumDroppedRecords, err)) return false;
    if (!load_sym(ch, "cuptiActivityPushExternalCorrelationId", g_api.actPushExtCorr, err)) return false;
    if (!load_sym(ch, "cuptiActivityPopExternalCorrelationId", g_api.actPopExtCorr, err)) return false;
    if (!load_sym(ch, "cuptiGetResultString", g_api.getResultString, err)) return false;

    std::string cap_v2_err;
    if (!load_sym(rh, "cudaStreamGetCaptureInfo_v2", g_api.streamGetCaptureInfo_v2, cap_v2_err)) {
        std::string cap_v3_err;
        if (!load_sym(rh, "cudaStreamGetCaptureInfo", g_api.streamGetCaptureInfo_v3, cap_v3_err) &&
            !load_sym(rh, "cudaStreamGetCaptureInfo_ptsz", g_api.streamGetCaptureInfo_v3, cap_v3_err)) {
            err = cap_v2_err + "; " + cap_v3_err;
            return false;
        }
    }
    if (!load_sym(rh, "cudaGraphGetNodes", g_api.graphGetNodes, err)) return false;
    if (!load_sym(rh, "cudaGraphNodeGetType", g_api.graphNodeGetType, err)) return false;

    g_api_loaded = true;
    return true;
}

std::string cupti_err_str(CUptiResult code) {
    const char* msg = nullptr;
    if (g_api.getResultString && g_api.getResultString(code, &msg) == CUPTI_SUCCESS && msg) {
        return std::string(msg) + " (" + std::to_string(static_cast<int>(code)) + ")";
    }
    return "CUPTI error " + std::to_string(static_cast<int>(code));
}

PyObject* set_err(const std::string& msg) {
    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
    return nullptr;
}

PyObject* set_cupti_err(const char* op, CUptiResult st) {
    return set_err(std::string(op) + " failed: " + cupti_err_str(st));
}

bool dict_set_steal(PyObject* d, const char* key, PyObject* val) {
    if (!val) return false;
    int rc = PyDict_SetItemString(d, key, val);
    Py_DECREF(val);
    return rc == 0;
}

template <typename Vec, typename Fn>
PyObject* vec_to_pylist(const Vec& v, Fn build_item) {
    PyObject* lst = PyList_New(v.size());
    if (!lst) return nullptr;
    for (size_t i = 0; i < v.size(); ++i) {
        PyObject* item = build_item(v[i]);
        if (!item) {
            Py_DECREF(lst);
            return nullptr;
        }
        PyList_SET_ITEM(lst, i, item);
    }
    return lst;
}

template <typename Map>
PyObject* map_to_pydict(const Map& m) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    for (const auto& kv : m) {
        PyObject* k = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(kv.first));
        PyObject* v = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(kv.second));
        if (!k || !v || PyDict_SetItem(d, k, v) != 0) {
            Py_XDECREF(k);
            Py_XDECREF(v);
            Py_DECREF(d);
            return nullptr;
        }
        Py_DECREF(k);
        Py_DECREF(v);
    }
    return d;
}

void CUPTIAPI resource_callback(
    void* /*userdata*/, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void* cbdata) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE || !cbdata || cbid != CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) return;
    const auto* res = reinterpret_cast<const CUpti_ResourceData*>(cbdata);
    const auto* gd = reinterpret_cast<const CUpti_GraphData*>(res->resourceDescriptor);
    if (gd && gd->node && gd->originalNode) {
        uint64_t nid = 0, oid = 0;
        if (g_api.getGraphNodeId(gd->node, &nid) == CUPTI_SUCCESS &&
            g_api.getGraphNodeId(gd->originalNode, &oid) == CUPTI_SUCCESS &&
            nid != 0 && oid != 0 && nid != oid) {
            std::lock_guard<std::mutex> lk(g_clone_mu);
            g_clone_map[nid] = oid;
        }
    }
}

constexpr size_t kBufSize = 4 * 1024 * 1024;
constexpr size_t kBufAlign = 8;

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kBufAlign, kBufSize) != 0) {
        *buffer = nullptr;
        *size = 0;
        *maxNumRecords = 0;
        return;
    }
    *buffer = static_cast<uint8_t*>(ptr);
    *size = kBufSize;
    *maxNumRecords = 0;
}

void CUPTIAPI buffer_completed(
    CUcontext ctx, uint32_t streamId, uint8_t* buffer, size_t /*size*/, size_t validSize) {
    uint64_t local_parse_errors = 0;
    size_t dropped = 0;
    if (g_api.actGetNumDroppedRecords &&
        g_api.actGetNumDroppedRecords(ctx, streamId, &dropped) != CUPTI_SUCCESS) {
        ++local_parse_errors;
    }
    if (!buffer) {
        if (dropped > 0 || local_parse_errors > 0) {
            std::lock_guard<std::mutex> lk(g_act_mu);
            g_dropped_records += static_cast<uint64_t>(dropped);
            g_parse_errors += local_parse_errors;
        }
        return;
    }
    std::vector<KernelRec> local_kernels;
    std::vector<MemcpyRec> local_memcpys;
    std::vector<MemsetRec> local_memsets;
    std::vector<std::pair<uint32_t, uint64_t>> local_ext;
    if (validSize > 0) {
        CUpti_Activity* record = nullptr;
        while (true) {
            CUptiResult st = g_api.actGetNextRecord(buffer, validSize, &record);
            if (st == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            if (st != CUPTI_SUCCESS || !record) {
                ++local_parse_errors;
                break;
            }
            switch (record->kind) {
                case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
                case CUPTI_ACTIVITY_KIND_KERNEL: {
                    const auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
                    local_kernels.push_back(KernelRec{
                        k->name ? std::string(k->name) : std::string("<unnamed>"),
                        k->deviceId, k->streamId, k->correlationId, k->graphId,
                        k->start, k->end, k->graphNodeId,
                        k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ,
                        k->registersPerThread, k->staticSharedMemory, k->dynamicSharedMemory,
                    });
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMCPY: {
#if defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 26
                    const auto* m = reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
#else
                    const auto* m = reinterpret_cast<const CUpti_ActivityMemcpy5*>(record);
#endif
                    local_memcpys.push_back(MemcpyRec{
                        m->copyKind, m->bytes, m->start, m->end, m->graphNodeId,
                        m->deviceId, m->streamId, m->correlationId, m->graphId,
                    });
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMSET: {
                    const auto* ms = reinterpret_cast<const CUpti_ActivityMemset4*>(record);
                    local_memsets.push_back(MemsetRec{
                        ms->bytes, ms->start, ms->end, ms->graphNodeId,
                        ms->deviceId, ms->streamId, ms->correlationId, ms->graphId,
                    });
                    break;
                }
                case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
                    const auto* ec = reinterpret_cast<const CUpti_ActivityExternalCorrelation*>(record);
                    if (ec->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) {
                        local_ext.emplace_back(ec->correlationId, ec->externalId);
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    if (!local_kernels.empty() || !local_memcpys.empty() || !local_memsets.empty() ||
        !local_ext.empty() || dropped > 0 || local_parse_errors > 0) {
        std::lock_guard<std::mutex> lk(g_act_mu);
        g_kernels.insert(g_kernels.end(),
                         std::make_move_iterator(local_kernels.begin()),
                         std::make_move_iterator(local_kernels.end()));
        g_memcpys.insert(g_memcpys.end(), local_memcpys.begin(), local_memcpys.end());
        g_memsets.insert(g_memsets.end(), local_memsets.begin(), local_memsets.end());
        for (const auto& kv : local_ext) g_ext_corr[kv.first] = kv.second;
        g_dropped_records += static_cast<uint64_t>(dropped);
        g_parse_errors += local_parse_errors;
    }
    free(buffer);
}

static PyObject* py_ensure_subscribed(PyObject* /*self*/, PyObject* /*args*/) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!g_api_loaded) return set_err("Call init() before ensure_subscribed()");
    if (!g_tracker_initialized) {
        CUptiResult st = g_api.subscribe(&g_subscriber, resource_callback, nullptr);
        if (st == CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED) {
            return set_err(
                "cuptiSubscribe failed: CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED "
                "(another CUPTI subscriber such as torch.profiler/Kineto or nsys is already active in this process)");
        }
        if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiSubscribe", st);
        st = g_api.enableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
        if (st != CUPTI_SUCCESS) {
            g_api.unsubscribe(g_subscriber);
            g_subscriber = nullptr;
            return set_cupti_err("cuptiEnableCallback(GRAPHNODE_CLONED)", st);
        }
        g_tracker_initialized = true;
    }
    Py_RETURN_NONE;
}

static PyObject* py_unsubscribe_tracker(PyObject* /*self*/, PyObject* /*args*/) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_tracker_initialized && g_subscriber) {
        g_api.enableCallback(0, g_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
        CUptiResult st = g_api.unsubscribe(g_subscriber);
        g_subscriber = nullptr;
        g_tracker_initialized = false;
        if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiUnsubscribe", st);
    }
    Py_RETURN_NONE;
}

static PyObject* py_is_subscribed(PyObject* /*self*/, PyObject* /*args*/) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    return PyBool_FromLong(g_tracker_initialized ? 1 : 0);
}

static PyObject* py_init(PyObject* /*self*/, PyObject* args) {
    const char* cupti_path = nullptr;
    const char* cudart_path = nullptr;
    if (!PyArg_ParseTuple(args, "ss", &cupti_path, &cudart_path)) return nullptr;
    std::string err;
    if (!ensure_api_loaded(cupti_path, cudart_path, err)) return set_err(err);
    return py_ensure_subscribed(nullptr, nullptr);
}

static PyObject* py_start_activity(PyObject* /*self*/, PyObject* /*args*/) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!g_api_loaded) return set_err("Call init() before start_activity()");
    if (g_activity_active) return set_err("CUPTI activity collection is already active");
    CUptiResult reg_st = g_api.actRegisterCallbacks(buffer_requested, buffer_completed);
    if (reg_st != CUPTI_SUCCESS) return set_cupti_err("cuptiActivityRegisterCallbacks", reg_st);
    g_callbacks_registered = true;
    clear_activity_records();
    size_t enabled_count = 0;
    for (CUpti_ActivityKind kind : kActivityKinds) {
        CUptiResult st = g_api.actEnable(kind);
        if (st != CUPTI_SUCCESS) {
            Py_BEGIN_ALLOW_THREADS
            for (size_t i = enabled_count; i > 0; --i) g_api.actDisable(kActivityKinds[i - 1]);
            g_api.actFlushAll(1);
            Py_END_ALLOW_THREADS
            clear_activity_records();
            return set_cupti_err("cuptiActivityEnable", st);
        }
        ++enabled_count;
    }
    g_activity_active = true;
    Py_RETURN_NONE;
}

static PyObject* py_push_external_id(PyObject* /*self*/, PyObject* args) {
    unsigned long long ext_id = 0;
    if (!PyArg_ParseTuple(args, "K", &ext_id)) return nullptr;
    if (!g_api_loaded) return set_err("CUPTI not initialized");
    CUptiResult st = g_api.actPushExtCorr(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, static_cast<uint64_t>(ext_id));
    if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiActivityPushExternalCorrelationId", st);
    Py_RETURN_NONE;
}

static PyObject* py_pop_external_id(PyObject* /*self*/, PyObject* /*args*/) {
    if (!g_api_loaded) return set_err("CUPTI not initialized");
    uint64_t popped = 0;
    CUptiResult st = g_api.actPopExtCorr(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &popped);
    if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiActivityPopExternalCorrelationId", st);
    return PyLong_FromUnsignedLongLong(popped);
}

static PyObject* py_stop_and_flush(PyObject* /*self*/, PyObject* /*args*/) {
    {
        std::lock_guard<std::mutex> lk(g_init_mu);
        if (!g_activity_active) return set_err("CUPTI activity collection is not active");
        Py_BEGIN_ALLOW_THREADS
        for (CUpti_ActivityKind kind : kActivityKinds) g_api.actDisable(kind);
        g_api.actFlushAll(1);
        Py_END_ALLOW_THREADS
        g_activity_active = false;
    }

    std::vector<KernelRec> kernels;
    std::vector<MemcpyRec> memcpys;
    std::vector<MemsetRec> memsets;
    std::unordered_map<uint32_t, uint64_t> ext_corr;
    std::unordered_map<uint64_t, uint64_t> clone_map;
    uint64_t dropped_records = 0, parse_errors = 0;
    {
        std::lock_guard<std::mutex> alk(g_act_mu);
        kernels.swap(g_kernels);
        memcpys.swap(g_memcpys);
        memsets.swap(g_memsets);
        ext_corr.swap(g_ext_corr);
        dropped_records = g_dropped_records;
        parse_errors = g_parse_errors;
        g_dropped_records = 0;
        g_parse_errors = 0;
    }
    {
        std::lock_guard<std::mutex> clk(g_clone_mu);
        clone_map = g_clone_map;
    }

    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    bool ok =
        dict_set_steal(out, "kernels", vec_to_pylist(kernels, [](const KernelRec& k) {
            return Py_BuildValue(
                "(sIIKKIIKiiiiiiHii)", k.name.c_str(), k.device, k.stream,
                static_cast<unsigned long long>(k.start), static_cast<unsigned long long>(k.end),
                k.corr_id, k.graph_id, static_cast<unsigned long long>(k.graph_node_id),
                k.gx, k.gy, k.gz, k.bx, k.by, k.bz, k.regs, k.static_smem, k.dyn_smem);
        })) &&
        dict_set_steal(out, "memcpys", vec_to_pylist(memcpys, [](const MemcpyRec& m) {
            return Py_BuildValue(
                "(BKIIKKIIK)", static_cast<unsigned int>(m.copy_kind),
                static_cast<unsigned long long>(m.bytes), m.device, m.stream,
                static_cast<unsigned long long>(m.start), static_cast<unsigned long long>(m.end),
                m.corr_id, m.graph_id, static_cast<unsigned long long>(m.graph_node_id));
        })) &&
        dict_set_steal(out, "memsets", vec_to_pylist(memsets, [](const MemsetRec& ms) {
            return Py_BuildValue(
                "(KIIKKIIK)", static_cast<unsigned long long>(ms.bytes), ms.device, ms.stream,
                static_cast<unsigned long long>(ms.start), static_cast<unsigned long long>(ms.end),
                ms.corr_id, ms.graph_id, static_cast<unsigned long long>(ms.graph_node_id));
        })) &&
        dict_set_steal(out, "external_corrs", map_to_pydict(ext_corr)) &&
        dict_set_steal(out, "clone_map", map_to_pydict(clone_map)) &&
        dict_set_steal(out, "dropped_records", PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(dropped_records))) &&
        dict_set_steal(out, "parse_errors", PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(parse_errors)));
    if (!ok) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

static PyObject* py_capture_snapshot(PyObject* /*self*/, PyObject* args) {
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "K", &stream_ptr)) return nullptr;
    if (!g_api_loaded) return set_err("CUPTI not initialized");
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long seq = 0;
    cudaGraph_t graph = nullptr;
    cudaError_t ce = g_api.streamGetCaptureInfo_v2
        ? g_api.streamGetCaptureInfo_v2(
            reinterpret_cast<cudaStream_t>(stream_ptr), &status, &seq, &graph, nullptr, nullptr)
        : g_api.streamGetCaptureInfo_v3(
            reinterpret_cast<cudaStream_t>(stream_ptr), &status, &seq, &graph, nullptr, nullptr, nullptr);
    if (ce != cudaSuccess || status != cudaStreamCaptureStatusActive || !graph) {
        return set_err("Graph capture is not active on this stream");
    }
    uint32_t graph_id = 0;
    CUptiResult st = g_api.getGraphId(reinterpret_cast<CUgraph>(graph), &graph_id);
    if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiGetGraphId", st);
    size_t count = 0;
    if (g_api.graphGetNodes(graph, nullptr, &count) != cudaSuccess) {
        return set_err("cudaGraphGetNodes(count) failed");
    }
    PyObject* py_nodes = PyList_New(count);
    if (!py_nodes) return nullptr;
    if (count > 0) {
        std::vector<cudaGraphNode_t> handles(count);
        if (g_api.graphGetNodes(graph, handles.data(), &count) != cudaSuccess) {
            Py_DECREF(py_nodes);
            return set_err("cudaGraphGetNodes failed");
        }
        for (size_t i = 0; i < count; ++i) {
            uint64_t nid = 0;
            st = g_api.getGraphNodeId(reinterpret_cast<CUgraphNode>(handles[i]), &nid);
            if (st != CUPTI_SUCCESS) {
                Py_DECREF(py_nodes);
                return set_cupti_err("cuptiGetGraphNodeId", st);
            }
            cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
            int type_code = (g_api.graphNodeGetType(handles[i], &ntype) == cudaSuccess)
                ? static_cast<int>(ntype) : -1;
            PyObject* item = Py_BuildValue("(Ki)", static_cast<unsigned long long>(nid), type_code);
            if (!item) {
                Py_DECREF(py_nodes);
                return nullptr;
            }
            PyList_SET_ITEM(py_nodes, i, item);
        }
    }
    PyObject* res = Py_BuildValue("(IO)", graph_id, py_nodes);
    Py_DECREF(py_nodes);
    return res;
}

static PyObject* py_get_timestamp(PyObject* /*self*/, PyObject* /*args*/) {
    if (!g_api_loaded) return set_err("CUPTI not initialized");
    uint64_t ts = 0;
    CUptiResult st = g_api.getTimestamp(&ts);
    if (st != CUPTI_SUCCESS) return set_cupti_err("cuptiGetTimestamp", st);
    return PyLong_FromUnsignedLongLong(ts);
}

static PyMethodDef kMethods[] = {
    {"init", py_init, METH_VARARGS, "Load CUPTI/CUDART and subscribe graph node clone tracker."},
    {"ensure_subscribed", py_ensure_subscribed, METH_NOARGS, "Subscribe graph node clone tracker if not currently subscribed."},
    {"unsubscribe_tracker", py_unsubscribe_tracker, METH_NOARGS, "Unsubscribe graph node clone callback while retaining clone map."},
    {"is_subscribed", py_is_subscribed, METH_NOARGS, "Return whether the CUPTI graph node clone subscriber is currently active."},
    {"start_activity", py_start_activity, METH_NOARGS, "Enable CUPTI GPU activity collection."},
    {"push_external_id", py_push_external_id, METH_VARARGS, "Push CUSTOM0 external correlation ID."},
    {"pop_external_id", py_pop_external_id, METH_NOARGS, "Pop CUSTOM0 external correlation ID."},
    {"stop_and_flush", py_stop_and_flush, METH_NOARGS, "Flush & disable CUPTI activity and return records."},
    {"capture_snapshot", py_capture_snapshot, METH_VARARGS, "Return (graph_id, [(node_id, node_type), ...]) for active stream capture."},
    {"get_timestamp", py_get_timestamp, METH_NOARGS, "Return CUPTI nanosecond timestamp."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_tokenspeed_cupti_ext",
    "In-process CUPTI Activity collector for TokenSpeed",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__tokenspeed_cupti_ext(void) {
    return PyModule_Create(&kModule);
}
"""


def _first_file(candidates: tuple[Path, ...]) -> str | None:
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return None


def _adjacent_cupti_include(lib_paths: list[Path]) -> str | None:
    for lib_path in lib_paths:
        base = lib_path.parent.parent
        for cand in (
            base / "include",
            base / "extras/CUPTI/include",
            base.parent.parent / "extras/CUPTI/include",
        ):
            if (cand / "cupti.h").is_file():
                return str(cand)
    return None


def discover_cupti_and_cudart() -> tuple[str, str, str, str]:
    """Locate (cupti_lib, cupti_include, cudart_lib, cuda_include) on this host."""
    loaded_cupti = loaded_cudart = None
    cupti_raw: Path | None = None
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if not parts or not parts[-1].startswith("/"):
            continue
        p = Path(parts[-1])
        if loaded_cupti is None and p.name.startswith("libcupti.so"):
            cupti_raw = p
            loaded_cupti = str(p.resolve())
        if loaded_cudart is None and p.name.startswith("libcudart.so"):
            loaded_cudart = str(p.resolve())

    def _pkg_root(mod_name: str) -> Path | None:
        try:
            mod = __import__(mod_name, fromlist=["__path__"])
            return Path(next(iter(mod.__path__)))
        except Exception:
            return None

    cupti_pkg = _pkg_root("nvidia.cuda_cupti")
    cudart_pkg = _pkg_root("nvidia.cuda_runtime")
    toolkit_roots = (
        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")),
        Path("/usr/local/cuda-12.8"),
        Path("/usr/local/cuda-12.4"),
        Path("/usr/local/cuda"),
    )

    cupti_lib = loaded_cupti
    if cupti_lib is None and cupti_pkg is not None:
        cupti_lib = _first_file(
            (cupti_pkg / "lib/libcupti.so.12", cupti_pkg / "lib/libcupti.so")
        )
    if cupti_lib is None:
        for root in toolkit_roots:
            for cand in (
                root / "extras/CUPTI/lib64/libcupti.so.12",
                root / "extras/CUPTI/lib64/libcupti.so",
            ):
                if cand.is_file():
                    cupti_raw = cand
                    cupti_lib = str(cand.resolve())
                    break
            if cupti_lib is not None:
                break

    # Prefer cupti.h adjacent to the resolved libcupti.so so headers stay version-aligned.
    cupti_inc = None
    if cupti_lib is not None:
        search_paths = [Path(cupti_lib)]
        if cupti_raw is not None and cupti_raw != search_paths[0]:
            search_paths.append(cupti_raw)
        cupti_inc = _adjacent_cupti_include(search_paths)
    if (
        cupti_inc is None
        and cupti_pkg is not None
        and (cupti_pkg / "include/cupti.h").is_file()
    ):
        cupti_inc = str(cupti_pkg / "include")

    cuda_inc = None
    cudart_lib = loaded_cudart
    if cudart_pkg is not None:
        if (cudart_pkg / "include/cuda_runtime_api.h").is_file() and (
            cudart_pkg / "include/crt/host_defines.h"
        ).is_file():
            cuda_inc = str(cudart_pkg / "include")
        if cudart_lib is None:
            cudart_lib = _first_file(
                (cudart_pkg / "lib/libcudart.so.12", cudart_pkg / "lib/libcudart.so")
            )

    for root in toolkit_roots:
        if cupti_inc is None and (root / "extras/CUPTI/include/cupti.h").is_file():
            cupti_inc = str(root / "extras/CUPTI/include")
        if cuda_inc is None and (root / "include/cuda_runtime_api.h").is_file():
            cuda_inc = str(root / "include")
        if cudart_lib is None:
            cudart_lib = _first_file(
                (root / "lib64/libcudart.so.12", root / "lib64/libcudart.so")
            )

    if not all((cupti_lib, cupti_inc, cudart_lib, cuda_inc)):
        raise RuntimeError(
            "Unable to locate CUPTI/CUDART libraries and headers: "
            f"cupti_lib={cupti_lib}, cupti_inc={cupti_inc}, "
            f"cudart_lib={cudart_lib}, cuda_inc={cuda_inc}"
        )
    return cupti_lib, cupti_inc, cudart_lib, cuda_inc


@lru_cache(maxsize=1)
def load_cupti_extension():
    """Compile (once, cached) and initialize the in-process CUPTI C++ extension."""
    cupti_lib, cupti_inc, cudart_lib, cuda_inc = discover_cupti_and_cudart()
    py_inc = next(
        (
            cand
            for cand in (
                sysconfig.get_paths()["include"],
                str(
                    Path(sys.base_prefix)
                    / "include"
                    / f"python{sys.version_info.major}.{sys.version_info.minor}"
                ),
                *(p for p in os.environ.get("CPATH", "").split(":") if p),
                "/usr/local/conda/include/python3.11",
            )
            if cand and (Path(cand) / "Python.h").is_file()
        ),
        None,
    )
    if py_inc is None:
        raise RuntimeError("Unable to locate Python.h for CUPTI extension build")
    cache_root = Path(
        os.environ.get(
            "TOKENSPEED_CUPTI_CACHE_DIR",
            os.environ.get(
                "TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache/tokenspeed/cupti")
            ),
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        f"{_CPP_SOURCE}|{cupti_inc}|{cuda_inc}|{py_inc}|{sys.version}".encode()
    ).hexdigest()[:16]
    so_path = cache_root / f"_tokenspeed_cupti_ext_{key}.so"
    if not so_path.is_file():
        lock_path = cache_root / f"_tokenspeed_cupti_ext_{key}.lock"
        with open(lock_path, "a+") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.is_file():
                    pid, tid = os.getpid(), threading.get_ident()
                    src_path = (
                        cache_root / f"_tokenspeed_cupti_ext_{key}.{pid}.{tid}.tmp.cpp"
                    )
                    tmp_so = (
                        cache_root / f"_tokenspeed_cupti_ext_{key}.{pid}.{tid}.tmp.so"
                    )
                    try:
                        src_path.write_text(_CPP_SOURCE)
                        cmd = [
                            "g++",
                            "-O2",
                            "-shared",
                            "-fPIC",
                            "-std=c++17",
                            f"-I{py_inc}",
                            f"-I{cupti_inc}",
                            f"-I{cuda_inc}",
                            str(src_path),
                            "-o",
                            str(tmp_so),
                            "-ldl",
                        ]
                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        if proc.returncode != 0:
                            raise RuntimeError(
                                f"Failed to compile TokenSpeed CUPTI extension:\n{proc.stderr}"
                            )
                        os.replace(tmp_so, so_path)
                    finally:
                        src_path.unlink(missing_ok=True)
                        tmp_so.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
    spec = importlib.util.spec_from_file_location("_tokenspeed_cupti_ext", str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load compiled CUPTI extension from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.init(cupti_lib, cudart_lib)
    return mod, cupti_lib, cudart_lib


class CuptiGraphNodes:
    """Drop-in GraphNodes backend powered by the in-process CUPTI extension."""

    def __init__(self) -> None:
        self._ext, self.cupti_library, self.cuda_runtime_library = (
            load_cupti_extension()
        )
        self.node_types: dict[int, dict[str, Any]] = {}

    def snapshot(self) -> tuple[int, set[int]]:
        graph_id, entries = self._ext.capture_snapshot(
            int(torch.cuda.current_stream().cuda_stream)
        )
        ids: set[int] = set()
        for nid, ntype in entries:
            ids.add(nid)
            if nid not in self.node_types:
                self.node_types[nid] = {
                    "graph_node_id": nid,
                    "graph_id": graph_id,
                    "cuda_graph_node_type": ntype if ntype >= 0 else None,
                    "unavailable_reason": (
                        None if ntype >= 0 else "cudaGraphNodeGetType failed"
                    ),
                }
        return graph_id, ids


_MEMCPY_KIND_NAMES = {
    0: "Memcpy Unknown",
    1: "Memcpy HtoD",
    2: "Memcpy DtoH",
    3: "Memcpy HtoA",
    4: "Memcpy AtoH",
    5: "Memcpy AtoA",
    6: "Memcpy AtoD",
    7: "Memcpy DtoA",
    8: "Memcpy DtoD",
    9: "Memcpy HtoH",
    10: "Memcpy PtoP",
}


def _resolve_clone(node_id: int, clone_map: dict[int, int]) -> int:
    seen: set[int] = set()
    cur = node_id
    while cur in clone_map and cur not in seen:
        seen.add(cur)
        cur = clone_map[cur]
    return cur


def _merged_span(intervals: list[tuple[int, int]]) -> tuple[int, int, int] | None:
    if not intervals:
        return None
    ordered = sorted(intervals)
    lo, hi = ordered[0]
    total = 0
    for s, e in ordered[1:]:
        if s <= hi:
            hi = max(hi, e)
        else:
            total += hi - lo
            lo, hi = s, e
    return ordered[0][0], max(e for _, e in ordered), total + (hi - lo)


def _serialize_scope_kernels(
    evs: tuple[dict[str, Any], ...] | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in sorted(evs, key=lambda e: (e["start_ns"], e["end_ns"])):
        item: dict[str, Any] = {
            "name": ev["name"],
            "cat": ev["cat"],
            "stream": ev["stream"],
            "dur_ns": max(0, ev["end_ns"] - ev["start_ns"]),
        }
        args = ev["args"]
        for dst, src in (
            ("grid", "grid"),
            ("block", "block"),
            ("regs", "registers per thread"),
            ("smem", "shared memory"),
            ("bytes", "bytes"),
        ):
            val = args.get(src)
            if val is not None:
                item[dst] = val
        out.append(item)
    return out


def _decode_snapshot_values(
    host_buf: torch.Tensor, snapshots: list[dict[str, Any]]
) -> dict[tuple[str, str], tuple[int, ...]]:
    dtype_map = {
        "torch.int32": torch.int32,
        "torch.int64": torch.int64,
        "torch.int16": torch.int16,
        "torch.uint8": torch.uint8,
    }
    resolved: dict[tuple[str, str], tuple[int, ...]] = {}
    for snap in snapshots:
        dt = dtype_map.get(snap["dtype"])
        if dt is None:
            continue
        nbytes = snap["count"] * torch.empty((), dtype=dt).element_size()
        raw = host_buf[snap["offset"] : snap["offset"] + nbytes].view(dt)
        resolved[(snap["trace_label"], snap["name"])] = tuple(
            int(v) for v in raw.tolist()
        )
    return resolved


_current_graph_capture: ContextVar[GraphCapture | None] = ContextVar(
    "tokenspeed_graph_capture", default=None
)


@dataclass(frozen=True)
class IntegerSnapshot:
    trace_label: str
    name: str
    offset: int
    count: int
    dtype: str


class GraphCapture:
    """In-memory CUDA Graph node-to-scope ownership; observer nodes tracked separately."""

    def __init__(
        self,
        *,
        session: ProfileSession,
        costs: CostRegistry,
        hardware: HardwareProfile,
        capture_id: str,
        graph_key: tuple,
        nodes: Any,
        max_metadata_bytes: int,
        max_scopes: int,
        metadata: dict,
        modules: list,
        capture_integer_snapshots: bool = True,
    ):
        self.session, self.costs, self.hardware = session, costs, hardware
        self.capture_id, self.graph_key, self.nodes = capture_id, graph_key, nodes
        self.max_metadata_bytes, self.max_scopes = max_metadata_bytes, max_scopes
        self.metadata, self.modules = metadata, modules
        self.capture_integer_snapshots = bool(capture_integer_snapshots)
        self.storage = (
            torch.zeros(
                max_metadata_bytes,
                dtype=torch.uint8,
                device=torch.cuda.current_device(),
            )
            if self.capture_integer_snapshots and max_metadata_bytes > 0
            else None
        )
        self.used = 0
        self.snapshots: list[IntegerSnapshot] = []
        self.scopes: list[dict] = []
        self.observer_nodes: set[int] = set()
        self.unavailable: list[dict] = []
        self.report: dict[str, Any] | None = None
        self._stack: list[int] = []
        self._observer_depth = 0
        self._capture_token = None
        self._thread = threading.get_native_id()
        self._contexts = ExitStack()

    @staticmethod
    def current() -> GraphCapture | None:
        return _current_graph_capture.get()

    def _diff(self, before: tuple[int, set[int]], error: str) -> tuple[int, set[int]]:
        graph, after = self.nodes.snapshot()
        if graph != before[0] or not before[1] <= after:
            raise RuntimeError(error)
        return graph, after - before[1]

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        """Mark all CUDA Graph nodes added inside this block as profiler observer overhead."""
        before = self.nodes.snapshot() if self._observer_depth == 0 else None
        self._observer_depth += 1
        try:
            yield
            if self._observer_depth == 1 and before is not None:
                self.observer_nodes.update(
                    self._diff(before, "Observer scope changed capture graph identity")[
                        1
                    ]
                )
        finally:
            self._observer_depth -= 1

    def __enter__(self) -> GraphCapture:
        self._capture_token = _current_graph_capture.set(self)
        try:
            with ExitStack() as ctxs:
                ctxs.enter_context(self.session.watch_module_hierarchy(self.modules))
                ctxs.enter_context(self.session.observe(self))
                ctxs.enter_context(
                    self.session.iteration(iter_id=0, metadata=self.metadata)
                )
                self._contexts = ctxs.pop_all()
        except BaseException:
            _current_graph_capture.reset(self._capture_token)
            self._capture_token = None
            raise
        return self

    def __exit__(self, kind, error, traceback) -> None:
        try:
            self._contexts.__exit__(kind, error, traceback)
        finally:
            if self._capture_token is not None:
                _current_graph_capture.reset(self._capture_token)
                self._capture_token = None
        if error is not None:
            return
        targets = {str(id(op.tensor_values)): op.trace_label for op in self.session.ops}
        self.snapshots = [
            replace(i, trace_label=targets[i.trace_label]) for i in self.snapshots
        ]
        for i in self.unavailable:
            i["trace_label"] = targets[i["trace_label"]]
        for s in self.scopes:
            s["graph_node_ids"] = sorted(set(s["graph_node_ids"]) - self.observer_nodes)
        all_nodes = self.observer_nodes.union(
            *(set(s["graph_node_ids"]) for s in self.scopes)
        )
        self.report = {
            **self.session.report(costs=self.costs),
            "execution_mode": "cuda_graph_capture",
            "capture_id": self.capture_id,
            "graph_key": self.graph_key,
            "session_id": self.session.run_id,
            "run_id": self.metadata["run_id"],
            "process_id": os.getpid(),
            "thread_id": self._thread,
            "hardware": asdict(self.hardware),
            "graph_scopes": self.scopes,
            "graph_node_types": [self.nodes.node_types[n] for n in sorted(all_nodes)],
            "graph_node_type_api": "cudaGraphNodeGetType",
            "observer_graph_node_ids": sorted(self.observer_nodes),
            "capture_integer_snapshots": self.capture_integer_snapshots,
            "integer_snapshots": [asdict(i) for i in self.snapshots],
            "integer_metadata_bytes": self.used,
            "unavailable_integer_metadata": self.unavailable,
            "static_metadata": self.metadata,
        }

    def snapshot_integer_selection(self, producer, target, inputs, name) -> None:
        if not self.capture_integer_snapshots:
            target[name] = None
            self.unavailable.append(
                {
                    "trace_label": str(id(target)),
                    "name": name,
                    "reason": "graph_integer_snapshots_disabled_for_zero_idle_overhead",
                }
            )
            return
        from tokenspeed_kernel.op_profile import _snapshot_selection

        with self.observer_scope():
            _snapshot_selection(self, producer, target, inputs, name)

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        target[name] = None
        if not self.capture_integer_snapshots:
            self.unavailable.append(
                {
                    "trace_label": str(id(target)),
                    "name": name,
                    "reason": "graph_integer_snapshots_disabled_for_zero_idle_overhead",
                }
            )
            return
        start = (self.used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        if source.device.type != "cuda":
            reason = "cpu_integer_argument_not_dynamic_capture_bound"
        elif source.device.index != torch.cuda.current_device():
            reason = "integer_argument_on_other_device"
        elif self.storage is None or end > self.max_metadata_bytes:
            reason = "capture_metadata_byte_capacity"
        else:
            reason = None
        if reason:
            self.unavailable.append(
                {"trace_label": str(id(target)), "name": name, "reason": reason}
            )
            return
        with self.observer_scope():
            self.storage[start:end].view(source.dtype).copy_(source, non_blocking=True)
        self.snapshots.append(
            IntegerSnapshot(
                str(id(target)), name, start, source.numel(), str(source.dtype)
            )
        )
        self.used = end

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        if threading.get_native_id() != self._thread:
            raise RuntimeError("Graph capture must remain on its execution thread")
        if len(self.scopes) >= self.max_scopes:
            raise RuntimeError("Graph profile max_scopes exhausted")
        scope = {
            "scope_id": len(self.scopes),
            "parent_scope_id": self._stack[-1] if self._stack else None,
            "trace_label": label,
            "display_name": display_name,
        }
        before = self.nodes.snapshot()
        self.scopes.append(scope)
        self._stack.append(scope["scope_id"])
        try:
            yield
            graph, added = self._diff(
                before, "Capture graph identity changed or nodes were removed"
            )
            scope.update(graph_id=graph, graph_node_ids=sorted(added))
        except BaseException:
            del self.scopes[scope["scope_id"] :]
            raise
        finally:
            self._stack.pop()


class _CuptiEagerObserver:
    """ProfileObserver bridging ProfileSession eager scopes into CuptiTimelineSession."""

    def __init__(self, cupti: CuptiTimelineSession, *, max_metadata_bytes: int) -> None:
        self._cupti = cupti
        self._max_metadata_bytes = max_metadata_bytes
        self._pending_bytes = 0
        self._pending: list[tuple[dict[str, Any], str, torch.Tensor, int]] = []
        self._streams: set[torch.cuda.Stream] = set()

    def record_func(self, label: str, *, display_name: str):
        return self._cupti.eager_record_func(label, display_name=display_name)

    def observer_scope(self):
        return self._cupti.observer_scope()

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict[str, Any], name: str
    ) -> None:
        if source.device.type == "cpu":
            target[name] = tuple(source.tolist())
            return
        if not source.is_cuda:
            target[name] = None
            return
        nbytes = source.numel() * source.element_size()
        if (
            self._pending_bytes + nbytes > self._max_metadata_bytes
            or not self._cupti._reserve_pinned_bytes(nbytes)
        ):
            target[name] = None
            return
        stream = torch.cuda.current_stream(source.device)
        with self._cupti.observer_scope():
            host = torch.empty_like(source, device="cpu", pin_memory=True)
            host.copy_(source, non_blocking=True)
        source.record_stream(stream)
        self._pending_bytes += nbytes
        self._pending.append((target, name, host, nbytes))
        self._streams.add(stream)

    def snapshot_integer_selection(self, producer, target, inputs, name) -> None:
        from tokenspeed_kernel.op_profile import _snapshot_selection

        with self._cupti.observer_scope():
            _snapshot_selection(self, producer, target, inputs, name)

    def _finish(self, *, apply: bool) -> None:
        for stream in self._streams:
            stream.synchronize()
        for target, name, host, nbytes in self._pending:
            if apply:
                target[name] = tuple(host.tolist())
            self._cupti._release_pinned_bytes(nbytes)
        self._pending.clear()
        self._pending_bytes = 0
        self._streams.clear()

    def resolve_pending(self) -> None:
        self._finish(apply=True)

    def discard(self) -> None:
        if not self._pending:
            self._pending_bytes = 0
            self._streams.clear()
            return
        events = []
        for stream in self._streams:
            ev = torch.cuda.Event()
            ev.record(stream)
            events.append(ev)
        hosts = [host for _, _, host, _ in self._pending]
        total_bytes = sum(nbytes for _, _, _, nbytes in self._pending)
        self._pending.clear()
        self._pending_bytes = 0
        self._streams.clear()
        self._cupti._defer_discarded_eager(events, hosts, total_bytes)


class CuptiTimelineSession:
    """In-process CUPTI Activity collector supporting both CUDA Graph & Eager."""

    def __init__(
        self,
        *,
        run_id: str,
        rank: int,
        hardware: HardwareProfile,
        costs: CostRegistry,
        max_metadata_bytes: int = 1 << 20,
        metadata_slots: int = 8,
    ) -> None:
        self.run_id = run_id
        self.rank = rank
        self.hardware = hardware
        self.costs = costs
        self.max_metadata_bytes = max(int(max_metadata_bytes), 0)
        self.metadata_slots = max(int(metadata_slots), 1)
        self._ext, self.cupti_library, self.cuda_runtime_library = (
            load_cupti_extension()
        )
        self.nodes = CuptiGraphNodes()
        self._active = False
        self._next_ext_id = 1
        self._next_step_ext_id = 1 << 32
        self._replays: list[dict[str, Any]] = []
        self._eager_scopes: list[dict[str, Any]] = []
        self._eager_scope_stack: list[int] = []
        self._observer_ext_ids: set[int] = set()
        self._eager_sessions: list[dict[str, Any]] = []
        self._selected_step_ext_ids: set[int] = set()
        self._pending_eager: list[tuple[ProfileSession, _CuptiEagerObserver]] = []
        self._discarded_eager: list[tuple[tuple[Any, ...], list[torch.Tensor], int]] = (
            []
        )
        self._metadata_lock = threading.Lock()
        self._outstanding_replays: dict[str, dict[str, Any]] = {}
        self._inflight_decodes: dict[str, threading.Event] = {}
        self._outstanding_pinned_bytes = 0
        self._outstanding_replay_slots = 0
        self._pinned_pool: list[torch.Tensor] = []
        self._export_thread: threading.Thread | None = None
        self._export_result: dict[str, Any] | None = None
        self._export_error: BaseException | None = None

    def on_capture_begin(self) -> None:
        """Ensure the CUPTI graph-node clone subscriber is armed before graph capture."""
        self._ext.ensure_subscribed()

    def on_capture_complete(self) -> None:
        """Release the CUPTI subscriber slot after graph capture; clone map stays valid."""
        self._ext.unsubscribe_tracker()

    def wait_export(self) -> dict[str, Any] | None:
        """Block until any background async trace export finishes and surface errors."""
        thread = self._export_thread
        if thread is not None:
            thread.join()
            self._export_thread = None
        if self._export_error is not None:
            err, self._export_error = self._export_error, None
            raise err
        return self._export_result

    def _acquire_pinned_buffer(self, nbytes: int) -> torch.Tensor:
        with self._metadata_lock:
            best_idx: int | None = None
            best_size: int | None = None
            for idx, buf in enumerate(self._pinned_pool):
                size = buf.numel()
                if size >= nbytes and (best_size is None or size < best_size):
                    best_idx = idx
                    best_size = size
            if best_idx is not None:
                return self._pinned_pool.pop(best_idx)
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    def _recycle_pinned_buffer(self, buf: torch.Tensor | None) -> None:
        if buf is None:
            return
        with self._metadata_lock:
            if len(self._pinned_pool) < 2 * self.metadata_slots:
                self._pinned_pool.append(buf)

    def _defer_discarded_eager(
        self,
        events: list[Any],
        hosts: list[torch.Tensor],
        nbytes: int,
    ) -> None:
        if not events:
            self._release_pinned_bytes(nbytes)
            return
        with self._metadata_lock:
            self._discarded_eager.append((tuple(events), list(hosts), nbytes))

    def _drain_discarded_eager(self, *, sync: bool = False) -> None:
        with self._metadata_lock:
            if not self._discarded_eager:
                return
            pending = list(self._discarded_eager)
            self._discarded_eager.clear()
        still_pending = []
        released_bytes = 0
        for events, hosts, nbytes in pending:
            if sync:
                for ev in events:
                    try:
                        ev.synchronize()
                    except Exception:
                        pass
                released_bytes += nbytes
                continue
            if all(ev.query() for ev in events):
                released_bytes += nbytes
            else:
                still_pending.append((events, hosts, nbytes))
        with self._metadata_lock:
            if still_pending:
                self._discarded_eager.extend(still_pending)
            if released_bytes:
                self._outstanding_pinned_bytes = max(
                    0, self._outstanding_pinned_bytes - released_bytes
                )

    def _reserve_pinned_bytes(self, nbytes: int, *, replay_slot: bool = False) -> bool:
        with self._metadata_lock:
            if replay_slot and self._outstanding_replay_slots + 1 > self.metadata_slots:
                return False
            if self.max_metadata_bytes > 0:
                total_budget = self.max_metadata_bytes * self.metadata_slots
                if (
                    nbytes > self.max_metadata_bytes
                    or self._outstanding_pinned_bytes + nbytes > total_budget
                ):
                    return False
            self._outstanding_pinned_bytes += nbytes
            if replay_slot:
                self._outstanding_replay_slots += 1
            return True

    def _release_pinned_bytes(self, nbytes: int, *, replay_slot: bool = False) -> None:
        with self._metadata_lock:
            self._outstanding_pinned_bytes = max(
                0, self._outstanding_pinned_bytes - nbytes
            )
            if replay_slot:
                self._outstanding_replay_slots = max(
                    0, self._outstanding_replay_slots - 1
                )

    def _wait_inflight_decodes(self) -> None:
        while True:
            with self._metadata_lock:
                events = list(self._inflight_decodes.values())
            if not events:
                return
            for ev in events:
                ev.wait()

    def _decode_and_release_outstanding(
        self, step_id: str, *, sync_event: bool
    ) -> bool:
        with self._metadata_lock:
            replay = self._outstanding_replays.pop(step_id, None)
            if replay is None:
                done_event = self._inflight_decodes.get(step_id) if sync_event else None
            else:
                host_buf = replay.get("host_buf")
                seq_lens_buf = replay.get("seq_lens_buf")
                seq_lens_meta = replay.get("seq_lens_meta")
                copy_event = replay.get("copy_event")
                pinned_bytes = replay.get("pinned_bytes", 0)
                took_slot = bool(replay.get("took_replay_slot", host_buf is not None))
                replay["host_buf"] = None
                replay["seq_lens_buf"] = None
                replay["seq_lens_meta"] = None
                replay["copy_event"] = None
                if host_buf is None and seq_lens_buf is None:
                    return True
                done_event = threading.Event()
                self._inflight_decodes[step_id] = done_event
        if replay is None:
            if done_event is not None:
                done_event.wait()
            return True
        try:
            if sync_event and copy_event is not None:
                copy_event.synchronize()
            if host_buf is not None:
                cap = replay.get("capture_report") or {}
                replay["decoded_snaps"] = _decode_snapshot_values(
                    host_buf, cap.get("integer_snapshots", [])
                )
            if seq_lens_buf is not None and seq_lens_meta is not None:
                sl_dtype, sl_numel, sl_nbytes = seq_lens_meta
                if "step_seq_lens" not in (replay.get("geometry") or {}):
                    replay.setdefault("geometry", {})["step_seq_lens"] = [
                        int(v)
                        for v in seq_lens_buf[:sl_nbytes]
                        .view(sl_dtype)[:sl_numel]
                        .tolist()
                    ]
            return True
        finally:
            self._recycle_pinned_buffer(host_buf)
            self._recycle_pinned_buffer(seq_lens_buf)
            with self._metadata_lock:
                self._outstanding_pinned_bytes = max(
                    0, self._outstanding_pinned_bytes - pinned_bytes
                )
                if took_slot:
                    self._outstanding_replay_slots = max(
                        0, self._outstanding_replay_slots - 1
                    )
                if self._inflight_decodes.get(step_id) is done_event:
                    self._inflight_decodes.pop(step_id, None)
            done_event.set()

    def _drain_completed_replays(self) -> None:
        self._drain_discarded_eager(sync=False)
        with self._metadata_lock:
            pending = [
                (step_id, replay.get("copy_event"))
                for step_id, replay in self._outstanding_replays.items()
            ]
        for step_id, copy_event in pending:
            if copy_event is not None and not copy_event.query():
                continue
            self._decode_and_release_outstanding(step_id, sync_event=False)

    def finalize_replay_metadata(self, step_id: str) -> None:
        """Decode and recycle pinned metadata for a completed replay step."""
        self._decode_and_release_outstanding(step_id, sync_event=True)

    def _finalize_all_outstanding_replays(self) -> None:
        while True:
            with self._metadata_lock:
                if not self._outstanding_replays:
                    break
                step_id = next(iter(self._outstanding_replays))
            self.finalize_replay_metadata(step_id)
        self._wait_inflight_decodes()

    def _reset_state(
        self, *, sync_outstanding: bool = False, clear_pool: bool = False
    ) -> None:
        if sync_outstanding:
            with self._metadata_lock:
                pending_replays = list(self._outstanding_replays.values())
                self._outstanding_replays.clear()
            for replay in pending_replays:
                copy_event = replay.get("copy_event")
                if copy_event is not None:
                    try:
                        copy_event.synchronize()
                    except Exception:
                        pass
                replay["host_buf"] = None
                replay["seq_lens_buf"] = None
                replay["seq_lens_meta"] = None
                replay["copy_event"] = None
        self._wait_inflight_decodes()
        for _, observer in self._pending_eager:
            observer.discard()
        self._pending_eager.clear()
        self._drain_discarded_eager(sync=sync_outstanding)
        with self._metadata_lock:
            self._discarded_eager.clear()
        self._replays.clear()
        self._eager_scopes.clear()
        self._eager_scope_stack.clear()
        self._observer_ext_ids.clear()
        self._selected_step_ext_ids.clear()
        self._eager_sessions.clear()
        with self._metadata_lock:
            self._outstanding_replays.clear()
            self._outstanding_pinned_bytes = 0
            self._outstanding_replay_slots = 0
            if clear_pool:
                self._pinned_pool.clear()

    def set_hardware(self, hardware: HardwareProfile) -> None:
        """Update the collector's hardware profile after device validation."""
        self.hardware = hardware

    @contextmanager
    def selected_step_scope(self) -> Iterator[None]:
        """Mark all GPU launches inside one selected step for coverage accounting."""
        if not self._active:
            yield
            return
        ext_id = self._next_step_ext_id
        self._next_step_ext_id += 1
        self._selected_step_ext_ids.add(ext_id)
        self._ext.push_external_id(ext_id)
        try:
            yield
        finally:
            self._ext.pop_external_id()

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        """Tag profiler-owned metadata work with an excluded correlation ID or graph nodes."""
        capture = GraphCapture.current()
        if capture is not None:
            with capture.observer_scope():
                yield
            return
        if not self._active:
            yield
            return
        ext_id = self._next_ext_id
        self._next_ext_id += 1
        self._observer_ext_ids.add(ext_id)
        self._ext.push_external_id(ext_id)
        try:
            yield
        finally:
            self._ext.pop_external_id()

    def make_eager_observer(
        self, *, max_metadata_bytes: int | None = None
    ) -> _CuptiEagerObserver:
        budget = (
            self.max_metadata_bytes
            if max_metadata_bytes is None
            else max_metadata_bytes
        )
        return _CuptiEagerObserver(self, max_metadata_bytes=budget)

    def register_pending_eager(
        self, session: ProfileSession, observer: _CuptiEagerObserver
    ) -> None:
        self._pending_eager.append((session, observer))

    def start(self) -> None:
        self.wait_export()
        if self._active:
            return
        self._reset_state()
        self._ext.start_activity()
        self._active = True

    def abort(self) -> None:
        """Idempotently disable CUPTI activity collection and release retained buffers."""
        if self._export_thread is not None:
            self._export_thread.join()
            self._export_thread = None
            self._export_error = None
        if self._active:
            try:
                self._ext.stop_and_flush()
            finally:
                self._active = False
        self._reset_state(sync_outstanding=True, clear_pool=True)

    @contextmanager
    def replay_scope(
        self,
        *,
        step_id: str,
        iter_id: int,
        capture: Any,
        geometry: dict[str, Any] | None = None,
        seq_lens: Any = None,
    ) -> Iterator[None]:
        """Wrap one ``graph.replay()`` call with a unique CUPTI external correlation ID."""
        if not self._active or capture is None:
            yield
            return
        seq_lens_buf = None
        seq_lens_meta: tuple[torch.dtype, int, int] | None = None
        seq_lens_pinned_bytes = 0
        seq_lens_took_slot = False
        seq_lens_is_cuda = False
        seq_lens_device = None
        metadata_overflow = False
        geom_copy = dict(geometry or {})
        if isinstance(seq_lens, torch.Tensor) and seq_lens.numel() > 0:
            flat_sl = seq_lens.reshape(-1)
            if flat_sl.device.type == "cpu":
                geom_copy["step_seq_lens"] = [int(v) for v in flat_sl.tolist()]
            else:
                sl_nbytes = flat_sl.numel() * flat_sl.element_size()
                take_slot = capture.used == 0
                self._drain_completed_replays()
                if self._reserve_pinned_bytes(sl_nbytes, replay_slot=take_slot):
                    seq_lens_pinned_bytes = sl_nbytes
                    seq_lens_took_slot = take_slot
                    try:
                        with self.observer_scope():
                            seq_lens_buf = self._acquire_pinned_buffer(sl_nbytes)
                            seq_lens_buf[:sl_nbytes].view(flat_sl.dtype)[
                                : flat_sl.numel()
                            ].copy_(flat_sl, non_blocking=True)
                            if flat_sl.is_cuda:
                                seq_lens_is_cuda = True
                                seq_lens_device = flat_sl.device
                                flat_sl.record_stream(
                                    torch.cuda.current_stream(flat_sl.device)
                                )
                        seq_lens_meta = (flat_sl.dtype, flat_sl.numel(), sl_nbytes)
                    except BaseException:
                        self._recycle_pinned_buffer(seq_lens_buf)
                        self._release_pinned_bytes(
                            seq_lens_pinned_bytes, replay_slot=seq_lens_took_slot
                        )
                        raise
                else:
                    metadata_overflow = True
        ext_id = self._next_ext_id
        self._next_ext_id += 1
        cpu_start_ns = self._ext.get_timestamp()
        self._ext.push_external_id(ext_id)
        try:
            yield
        except BaseException:
            if seq_lens_buf is not None:
                if seq_lens_is_cuda and seq_lens_device is not None:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(seq_lens_device))
                    self._defer_discarded_eager(
                        [ev], [seq_lens_buf], seq_lens_pinned_bytes
                    )
                    if seq_lens_took_slot:
                        self._release_pinned_bytes(0, replay_slot=True)
                else:
                    self._recycle_pinned_buffer(seq_lens_buf)
                    self._release_pinned_bytes(
                        seq_lens_pinned_bytes, replay_slot=seq_lens_took_slot
                    )
            raise
        finally:
            self._ext.pop_external_id()
        cpu_end_ns = self._ext.get_timestamp()
        host_buf = copy_event = None
        pinned_bytes = 0
        if capture.used > 0:
            self._drain_completed_replays()
            if self._reserve_pinned_bytes(capture.used, replay_slot=True):
                pinned_bytes = capture.used
                try:
                    with self.observer_scope():
                        host_buf = self._acquire_pinned_buffer(capture.used)
                        host_buf[: capture.used].copy_(
                            capture.storage[: capture.used], non_blocking=True
                        )
                        if capture.storage.is_cuda:
                            stream = torch.cuda.current_stream(capture.storage.device)
                            capture.storage.record_stream(stream)
                            copy_event = torch.cuda.Event()
                            copy_event.record(stream)
                except BaseException:
                    self._recycle_pinned_buffer(host_buf)
                    self._release_pinned_bytes(pinned_bytes, replay_slot=True)
                    raise
            else:
                metadata_overflow = True
        if copy_event is None and seq_lens_buf is not None and seq_lens_is_cuda:
            stream = torch.cuda.current_stream(seq_lens_device)
            copy_event = torch.cuda.Event()
            copy_event.record(stream)
        total_pinned_bytes = pinned_bytes + seq_lens_pinned_bytes
        took_replay_slot = (host_buf is not None) or seq_lens_took_slot
        replay = {
            "ext_id": ext_id,
            "step_id": step_id,
            "iter_id": iter_id,
            "capture_report": capture.report,
            "geometry": geom_copy,
            "seq_lens_buf": seq_lens_buf,
            "seq_lens_meta": seq_lens_meta,
            "host_buf": host_buf,
            "copy_event": copy_event,
            "decoded_snaps": None,
            "pinned_bytes": total_pinned_bytes,
            "took_replay_slot": took_replay_slot,
            "metadata_overflow": metadata_overflow,
            "cpu_start_ns": cpu_start_ns,
            "cpu_end_ns": cpu_end_ns,
        }
        self._replays.append(replay)
        if host_buf is not None or seq_lens_buf is not None:
            with self._metadata_lock:
                duplicate = step_id in self._outstanding_replays
            if duplicate:
                self.finalize_replay_metadata(step_id)
            with self._metadata_lock:
                self._outstanding_replays[step_id] = replay

    @contextmanager
    def eager_record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        """Observer hook for eager scopes recorded under the same CUPTI activity session."""
        if not self._active:
            yield
            return
        ext_id = self._next_ext_id
        self._next_ext_id += 1
        parent = self._eager_scope_stack[-1] if self._eager_scope_stack else None
        cpu_start_ns = self._ext.get_timestamp()
        self._ext.push_external_id(ext_id)
        self._eager_scope_stack.append(ext_id)
        try:
            yield
        finally:
            self._ext.pop_external_id()
            cpu_end_ns = self._ext.get_timestamp()
            self._eager_scope_stack.pop()
            self._eager_scopes.append(
                {
                    "ext_id": ext_id,
                    "parent_ext_id": parent,
                    "trace_label": label,
                    "display_name": display_name,
                    "cpu_start_ns": cpu_start_ns,
                    "cpu_end_ns": cpu_end_ns,
                }
            )

    def stop_and_export(
        self,
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
        async_export: bool = False,
    ) -> dict[str, Any] | None:
        """Flush CUPTI activity, compute MFU/MBU, and export Perfetto JSON (sync or async)."""
        self.wait_export()
        snapshot = self._flush_window_snapshot()
        if async_export:
            self._export_result = None
            self._export_error = None

            def _worker() -> None:
                try:
                    self._export_result = self._build_and_write_export(
                        snapshot, trace_path=trace_path, summary_path=summary_path
                    )
                    logger.info(
                        f"Async CUPTI utilization export completed: "
                        f"trace={trace_path} summary={summary_path}"
                    )
                except BaseException as exc:
                    self._export_error = exc
                    logger.exception(
                        f"Async CUPTI utilization export failed: trace={trace_path}"
                    )

            thread = threading.Thread(
                target=_worker,
                name=f"tokenspeed-cupti-export-r{self.rank}",
                daemon=True,
            )
            self._export_thread = thread
            thread.start()
            return None
        result = self._build_and_write_export(
            snapshot, trace_path=trace_path, summary_path=summary_path
        )
        self._export_result = result
        return result

    def _flush_window_snapshot(self) -> dict[str, Any]:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if self._active:
                try:
                    raw = self._ext.stop_and_flush()
                finally:
                    self._active = False
            else:
                raw = {
                    "kernels": [],
                    "memcpys": [],
                    "memsets": [],
                    "external_corrs": {},
                    "clone_map": {},
                    "dropped_records": 0,
                    "parse_errors": 0,
                }
            for session, observer in self._pending_eager:
                observer.resolve_pending()
                if session.ops or session.layers:
                    self._eager_sessions.append(session.report(costs=self.costs))
            self._pending_eager.clear()
            self._finalize_all_outstanding_replays()
            self._drain_discarded_eager(sync=False)
            replays = list(self._replays)
            snapshot = {
                "raw": raw,
                "replays": replays,
                "eager_sessions": list(self._eager_sessions),
                "eager_scopes": list(self._eager_scopes),
                "observer_ext_ids": set(self._observer_ext_ids),
                "selected_step_ext_ids": set(self._selected_step_ext_ids),
            }
            return snapshot
        finally:
            if self._active:
                try:
                    self._ext.stop_and_flush()
                except Exception:
                    pass
                finally:
                    self._active = False
            self._reset_state(sync_outstanding=True)

    def _build_and_write_export(
        self,
        snapshot: dict[str, Any],
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
    ) -> dict[str, Any]:
        raw = snapshot["raw"]
        replays = snapshot["replays"]
        eager_sessions = snapshot["eager_sessions"]
        eager_scopes = snapshot["eager_scopes"]
        observer_ext_ids = snapshot["observer_ext_ids"]
        selected_step_ext_ids = snapshot.get("selected_step_ext_ids") or set()
        selected_ext_ids = (
            {r["ext_id"] for r in replays}
            | {sc["ext_id"] for sc in eager_scopes}
            | selected_step_ext_ids
        )
        ext_corr: dict[int, int] = raw["external_corrs"]
        clone_map: dict[int, int] = raw["clone_map"]
        dropped_records = int(raw.get("dropped_records", 0))
        parse_errors = int(raw.get("parse_errors", 0))
        cupti_loss_reason = (
            f"CUPTI activity incomplete (dropped_records={dropped_records}, parse_errors={parse_errors})"
            if (dropped_records > 0 or parse_errors > 0)
            else None
        )

        # Normalize GPU events into one list keyed by external_id.
        by_ext: dict[int, list[dict[str, Any]]] = defaultdict(list)
        all_gpu_events: list[dict[str, Any]] = []

        def _add_gpu_event(
            cat: str,
            name: str,
            dev: int,
            stream: int,
            start: int,
            end: int,
            corr: int,
            gid: int,
            gnid: int,
            extra_args: dict[str, Any],
        ) -> None:
            orig_gnid = _resolve_clone(gnid, clone_map) if gnid else 0
            ev = {
                "cat": cat,
                "name": name,
                "device": dev,
                "stream": stream,
                "start_ns": start,
                "end_ns": end,
                "corr_id": corr,
                "ext_id": ext_corr.get(corr),
                "graph_id": gid,
                "graph_node_id": gnid,
                "orig_graph_node_id": orig_gnid,
                "args": {
                    "device": dev,
                    "stream": stream,
                    "correlation": corr,
                    "graph_id": gid,
                    "graph_node_id": gnid,
                    "orig_graph_node_id": orig_gnid,
                    **extra_args,
                },
            }
            all_gpu_events.append(ev)
            if ev["ext_id"] is not None:
                by_ext[ev["ext_id"]].append(ev)

        for (
            name,
            dev,
            stream,
            start,
            end,
            corr,
            gid,
            gnid,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            regs,
            s_smem,
            d_smem,
        ) in raw["kernels"]:
            _add_gpu_event(
                "kernel",
                name,
                dev,
                stream,
                start,
                end,
                corr,
                gid,
                gnid,
                {
                    "grid": [gx, gy, gz],
                    "block": [bx, by, bz],
                    "registers per thread": regs,
                    "shared memory": s_smem + d_smem,
                },
            )
        for copy_kind, nbytes, dev, stream, start, end, corr, gid, gnid in raw[
            "memcpys"
        ]:
            _add_gpu_event(
                "gpu_memcpy",
                _MEMCPY_KIND_NAMES.get(copy_kind, f"Memcpy({copy_kind})"),
                dev,
                stream,
                start,
                end,
                corr,
                gid,
                gnid,
                {"bytes": nbytes},
            )
        for nbytes, dev, stream, start, end, corr, gid, gnid in raw["memsets"]:
            _add_gpu_event(
                "gpu_memset",
                "Memset (Device)",
                dev,
                stream,
                start,
                end,
                corr,
                gid,
                gnid,
                {"bytes": nbytes},
            )

        all_rows: list[dict[str, Any]] = []
        tokenspeed_events: list[dict[str, Any]] = []
        replay_cpu_events: list[dict[str, Any]] = []
        covered_event_ids: set[int] = set()
        observer_event_ids: set[int] = {
            id(ev) for ev in all_gpu_events if ev["ext_id"] in observer_ext_ids
        }

        # Base timestamp (in ns) for clean readable Perfetto timelines starting near 0.
        all_ts = [e["start_ns"] for e in all_gpu_events] + [
            r["cpu_start_ns"] for r in replays
        ]
        t0_ns = min(all_ts) if all_ts else 0

        def _x_event(
            cat: str,
            name: str,
            pid: str,
            tid: str,
            start_ns: int,
            end_ns: int,
            args: dict[str, Any],
            *,
            min_dur: float = 0.001,
        ) -> dict[str, Any]:
            return {
                "ph": "X",
                "cat": cat,
                "name": name,
                "pid": pid,
                "tid": tid,
                "ts": (start_ns - t0_ns) / 1000.0,
                "dur": max(min_dur, (end_ns - start_ns) / 1000.0),
                "args": args,
            }

        def _descendant_ops(
            root_id: int,
            children: dict[int, list[int]],
            id_to_label: dict[int, str],
            op_labels: set[str],
        ) -> list[str]:
            found: list[str] = []
            for cid in children.get(root_id, ()):
                clbl = id_to_label.get(cid)
                if clbl in op_labels:
                    found.append(clbl)
                found.extend(_descendant_ops(cid, children, id_to_label, op_labels))
            return found

        def _build_scope_timing(
            lbl: str,
            evs_for_scope: list[dict[str, Any]],
            obs_ivs: list[tuple[int, int]],
            pdl_by_event: dict[int, tuple[float, float]],
            scope_spans: dict[str, tuple[int, int, int]],
            *,
            missing_reason: str | None = None,
            empty_reason: str,
        ) -> ScopeTiming:
            ivs = [(e["start_ns"], e["end_ns"]) for e in evs_for_scope]
            merged = _merged_span(ivs)
            if cupti_loss_reason is not None:
                s_ns, e_ns = (merged[0], merged[1]) if merged is not None else (0, 0)
                return ScopeTiming(
                    lbl, s_ns, e_ns, 0, unavailable_reason=cupti_loss_reason
                )
            if merged is not None and missing_reason is None:
                s_ns, e_ns, active_ns = merged
                scope_spans[lbl] = (s_ns, e_ns, active_ns)
                obs_overhead = subtract_observer_overhead_ns(ivs, obs_ivs, s_ns, e_ns)
                dur_ns = (
                    max(1.0, (e_ns - s_ns) - obs_overhead) if (e_ns - s_ns) > 0 else 0.0
                )
                pdl_wait = sum(
                    pdl_by_event.get(id(e), (0.0, 0.0))[0] for e in evs_for_scope
                )
                excl_ns = (
                    sum(
                        pdl_by_event.get(
                            id(e), (0.0, float(e["end_ns"] - e["start_ns"]))
                        )[1]
                        for e in evs_for_scope
                    )
                    if pdl_wait > 0
                    else None
                )
                return ScopeTiming(
                    lbl,
                    s_ns,
                    e_ns,
                    dur_ns,
                    pdl_wait_ns=pdl_wait,
                    exclusive_gpu_duration_ns=excl_ns,
                    concurrent_overlap_ns=compute_concurrent_overlap_ns(evs_for_scope),
                    observer_overhead_ns=obs_overhead,
                    gpu_events=tuple(evs_for_scope),
                )
            return ScopeTiming(
                lbl, 0, 0, 0, unavailable_reason=missing_reason or empty_reason
            )

        def _emit_scope_rows(
            rows: list[dict[str, Any]],
            timings: list[ScopeTiming],
            scope_spans: dict[str, tuple[int, int, int]],
            *,
            mode: str,
            step_id: str | None = None,
        ) -> None:
            timing_by_label = {t.trace_label: t for t in timings}
            for row in rows:
                if step_id is not None:
                    row["step_id"] = step_id
                row["execution_mode"] = mode
                lbl = row["trace_label"]
                if lbl in scope_spans:
                    s_ns, e_ns, active_ns = scope_spans[lbl]
                    row["gpu_active_ns"] = active_ns
                    row["gpu_start_ns"] = s_ns - t0_ns
                    row["gpu_end_ns"] = e_ns - t0_ns
                if row["kind"] == "op":
                    timing = timing_by_label.get(lbl)
                    if timing is not None and timing.gpu_events:
                        row["kernels"] = _serialize_scope_kernels(timing.gpu_events)
                all_rows.append(row)
                if lbl not in scope_spans:
                    continue
                s_ns, e_ns, _ = scope_spans[lbl]
                tid = (
                    "Model"
                    if row["kind"] == "layer" and row["layer_id"] is None
                    else ("Layer" if row["kind"] == "layer" else "Op")
                )
                extra = {"execution_mode": mode}
                if step_id is not None:
                    extra["step_id"] = step_id
                tokenspeed_events.append(
                    _x_event(
                        "tokenspeed",
                        row["nvtx_label"],
                        f"Rank {self.rank} TokenSpeed",
                        tid,
                        s_ns,
                        e_ns,
                        {**_torch_trace_args(row), **extra},
                    )
                )

        # 1. Attribute every CUDA Graph replay step using exact graphNodeId matching.
        for replay in replays:
            cap = replay["capture_report"]
            if cap is None:
                continue
            step_iter = replay["iter_id"]
            replay_evs = by_ext.get(replay["ext_id"], [])
            replay_cpu_events.append(
                _x_event(
                    "cpu_op",
                    f"cudaGraphLaunch | {replay['step_id']}",
                    f"Rank {self.rank} CPU",
                    "Graph Replay",
                    replay["cpu_start_ns"],
                    replay["cpu_end_ns"],
                    {
                        "step_id": replay["step_id"],
                        "iter_id": step_iter,
                        "gpu_events": len(replay_evs),
                        **replay["geometry"],
                    },
                    min_dur=0.0,
                )
            )

            # Build per-replay concrete report with this step's live integer snapshots.
            snap_vals = replay.get("decoded_snaps") or {}
            snaps_by_lbl: dict[str, dict[str, list[int]]] = defaultdict(dict)
            for (lbl, name), vals in snap_vals.items():
                snaps_by_lbl[lbl][name] = list(vals)
            overflow_by_lbl: dict[str, list[str]] = defaultdict(list)
            if replay.get("metadata_overflow"):
                for snap in cap.get("integer_snapshots", ()):
                    overflow_by_lbl[snap["trace_label"]].append(snap["name"])

            replay_geom = replay.get("geometry") or {}
            padded_batch = replay_geom.get("padded_batch_size")
            if type(padded_batch) is not int:
                padded_batch = (cap.get("graph_capture") or {}).get("batch_size")
            if type(padded_batch) is not int:
                padded_batch = (cap.get("static_metadata") or {}).get("logical_batch")
            live_batch = replay_geom.get("batch_size")
            packed_cap = replay_geom.get("packed_query_capacity")
            live_queries = replay_geom.get("live_query_tokens")
            packed_padded = bool(replay_geom.get("packed_verify")) and (
                type(packed_cap) is not int
                or type(live_queries) is not int
                or live_queries != packed_cap
            )
            padded_replay = (
                (
                    type(padded_batch) is int
                    and type(live_batch) is int
                    and live_batch != padded_batch
                )
                or bool(replay_geom.get("query_shard"))
                or bool(replay_geom.get("query_sharded"))
                or packed_padded
            )
            step_ops = []
            for op in cap["ops"]:
                op_copy = dict(op)
                op_copy["iter_id"] = step_iter
                if replay_geom:
                    sa = dict(op.get("scalar_args") or {})
                    if live_batch is not None:
                        sa["logical_batch"] = live_batch
                    if replay_geom.get("input_tokens") is not None:
                        sa["logical_tokens"] = replay_geom["input_tokens"]
                    if replay_geom.get("query_width") is not None:
                        sa["query_width"] = replay_geom["query_width"]
                    if replay_geom.get("step_seq_lens") is not None:
                        sa["step_seq_lens"] = list(replay_geom["step_seq_lens"])
                    op_copy["scalar_args"] = sa
                tv = dict(op.get("tensor_values") or {})
                lbl = op["trace_label"]
                if lbl in snaps_by_lbl:
                    tv.update(snaps_by_lbl[lbl])
                for name in overflow_by_lbl.get(lbl, ()):
                    tv[name] = None
                op_copy["tensor_values"] = tv
                step_ops.append(op_copy)
            step_layers = [{**ly, "iter_id": step_iter} for ly in cap["layers"]]
            step_report = {**cap, "ops": step_ops, "layers": step_layers}
            step_report["analysis"] = self.costs.analyze_recorded(step_report)
            if padded_replay:
                for entry in step_report["analysis"]["ops"]:
                    if entry.get("cost") is not None:
                        entry["cost"] = None
                        entry["missing_reason"] = (
                            "padded or query-sharded graph replay cannot separate live rows from bucket capacity"
                        )

            # Map original capture graph_node_id -> GPU activity events for this replay.
            node_events: dict[int, list[dict[str, Any]]] = defaultdict(list)
            observer_nodes = set(cap.get("observer_graph_node_ids", ()))
            replay_non_obs_evs: list[dict[str, Any]] = []
            replay_obs_ivs: list[tuple[int, int]] = []
            for ev in replay_evs:
                orig_id = ev["orig_graph_node_id"]
                if orig_id in observer_nodes or id(ev) in observer_event_ids:
                    observer_event_ids.add(id(ev))
                    replay_obs_ivs.append((ev["start_ns"], ev["end_ns"]))
                elif orig_id:
                    node_events[orig_id].append(ev)
                    replay_non_obs_evs.append(ev)
            pdl_by_event = compute_pdl_event_attribution(replay_non_obs_evs)

            # Identify non-GPU-activity graph nodes that never emit CUPTI kernel/memcpy/memset records:
            # HOST(3), GRAPH/ChildGraph(4), EMPTY(5), WAIT_EVENT(6), EVENT_RECORD(7),
            # EXT_SEMAPHORE_SIGNAL(8), EXT_SEMAPHORE_WAIT(9), MEM_ALLOC(10), MEM_FREE(11), CONDITIONAL(13).
            dependency_nodes = {
                item["graph_node_id"]
                for item in cap.get("graph_node_types", ())
                if item.get("unavailable_reason") is None
                and item.get("cuda_graph_node_type")
                in {3, 4, 5, 6, 7, 8, 9, 10, 11, 13}
            }
            graph_scopes_raw = cap.get("graph_scopes", ())
            scope_nodes = {
                s["trace_label"]: set(s.get("graph_node_ids", ())) - observer_nodes
                for s in graph_scopes_raw
            }
            gs_id_to_label = {
                s["scope_id"]: s["trace_label"]
                for s in graph_scopes_raw
                if "scope_id" in s
            }
            gs_children: dict[int, list[int]] = defaultdict(list)
            for s in graph_scopes_raw:
                pid = s.get("parent_scope_id")
                if pid is not None and "scope_id" in s:
                    gs_children[pid].append(s["scope_id"])
            op_labels = {op["trace_label"] for op in step_ops}
            graph_descendants = {
                s["trace_label"]: _descendant_ops(
                    s["scope_id"], gs_children, gs_id_to_label, op_labels
                )
                for s in graph_scopes_raw
                if "scope_id" in s
            }
            timings: list[ScopeTiming] = []
            scope_spans: dict[str, tuple[int, int, int]] = {}
            for rec in step_ops + step_layers:
                lbl = rec["trace_label"]
                owned = scope_nodes.get(lbl, set())
                required = owned - dependency_nodes
                evs_for_scope: list[dict[str, Any]] = []
                matched_ids: set[int] = set()
                for nid in owned:
                    n_evs = node_events.get(nid, ())
                    if n_evs:
                        matched_ids.add(nid)
                        evs_for_scope.extend(n_evs)
                if lbl in op_labels:
                    covered_event_ids.update(id(e) for e in evs_for_scope)
                missing = required - matched_ids
                timings.append(
                    _build_scope_timing(
                        lbl,
                        evs_for_scope,
                        replay_obs_ivs,
                        pdl_by_event,
                        scope_spans,
                        missing_reason=(
                            f"missing GPU activity for {len(missing)}/{len(required)} captured graphNodeIds"
                            if missing
                            else None
                        ),
                        empty_reason="no GPU activity matched captured graphNodeIds",
                    )
                )

            rows = analyze_utilization(
                step_report, timings, self.hardware, descendant_ops=graph_descendants
            )
            _emit_scope_rows(
                rows,
                timings,
                scope_spans,
                mode="cuda_graph_replay",
                step_id=replay["step_id"],
            )

        # 2. Attribute any eager sessions recorded under the same CUPTI window.
        if eager_sessions and eager_scopes:
            children_map: dict[int, list[int]] = defaultdict(list)
            ext_to_label: dict[int, str] = {}
            label_to_ext: dict[str, int] = {}
            for sc in eager_scopes:
                label_to_ext[sc["trace_label"]] = sc["ext_id"]
                ext_to_label[sc["ext_id"]] = sc["trace_label"]
                if sc["parent_ext_id"] is not None:
                    children_map[sc["parent_ext_id"]].append(sc["ext_id"])

            eager_non_obs_evs = [
                ev
                for eid, evs in by_ext.items()
                if eid not in observer_ext_ids and eid in ext_to_label
                for ev in evs
            ]
            eager_pdl = compute_pdl_event_attribution(eager_non_obs_evs)
            eager_obs_ivs = [
                (ev["start_ns"], ev["end_ns"])
                for eid in observer_ext_ids
                for ev in by_ext.get(eid, ())
            ]

            def _subtree_events(root_ext: int) -> list[dict[str, Any]]:
                if root_ext in observer_ext_ids:
                    return []
                out_evs = list(by_ext.get(root_ext, ()))
                for ch in children_map.get(root_ext, ()):
                    out_evs.extend(_subtree_events(ch))
                return out_evs

            for erep in eager_sessions:
                e_op_labels = {op["trace_label"] for op in erep["ops"]}
                eager_descendants = {
                    ly["trace_label"]: _descendant_ops(
                        label_to_ext[ly["trace_label"]],
                        children_map,
                        ext_to_label,
                        e_op_labels,
                    )
                    for ly in erep["layers"]
                    if ly["trace_label"] in label_to_ext
                }
                timings = []
                scope_spans = {}
                for rec in erep["ops"] + erep["layers"]:
                    lbl = rec["trace_label"]
                    eid = label_to_ext.get(lbl)
                    evs_for_scope = _subtree_events(eid) if eid is not None else []
                    if lbl in e_op_labels:
                        covered_event_ids.update(id(e) for e in evs_for_scope)
                    timings.append(
                        _build_scope_timing(
                            lbl,
                            evs_for_scope,
                            eager_obs_ivs,
                            eager_pdl,
                            scope_spans,
                            empty_reason="no GPU activity matched eager scope",
                        )
                    )
                rows = analyze_utilization(
                    erep, timings, self.hardware, descendant_ops=eager_descendants
                )
                _emit_scope_rows(rows, timings, scope_spans, mode="eager")

        # 3. Build Perfetto Chrome trace JSON and coverage/observer accounting.
        trace_events: list[dict[str, Any]] = []
        observer_overhead_count = 0
        observer_overhead_ns_total = 0
        uncovered_kernels: list[dict[str, Any]] = []
        for ev in all_gpu_events:
            ev_args = dict(ev["args"])
            ev_cat = ev["cat"]
            if id(ev) in observer_event_ids:
                observer_overhead_count += 1
                observer_overhead_ns_total += max(0, ev["end_ns"] - ev["start_ns"])
                ev_args.update(
                    original_cat=ev_cat,
                    classification="observer_overhead",
                    observer_overhead=True,
                )
                ev_cat = "observer_overhead"
            elif (
                id(ev) not in covered_event_ids
                and ev_cat == "kernel"
                and ev["ext_id"] in selected_ext_ids
            ):
                uncovered_kernels.append(
                    {
                        "name": ev["name"],
                        "device": ev["device"],
                        "stream": ev["stream"],
                        "gpu_duration_ns": max(0, ev["end_ns"] - ev["start_ns"]),
                        "graph_node_id": ev["orig_graph_node_id"],
                    }
                )
            trace_events.append(
                _x_event(
                    ev_cat,
                    ev["name"],
                    f"Rank {self.rank} GPU {ev['device']}",
                    f"stream {ev['stream']}",
                    ev["start_ns"],
                    ev["end_ns"],
                    ev_args,
                )
            )
        trace_events.extend(tokenspeed_events)
        trace_events.extend(replay_cpu_events)

        trace_obj = {
            "schemaVersion": 1,
            "displayTimeUnit": "ms",
            "traceEvents": trace_events,
        }
        out_trace = Path(trace_path)
        out_trace.parent.mkdir(parents=True, exist_ok=True)
        out_sum = Path(summary_path) if summary_path is not None else None
        if out_sum is not None:
            out_sum.parent.mkdir(parents=True, exist_ok=True)
        if out_trace.exists():
            raise FileExistsError(f"CUPTI trace file already exists: {out_trace}")
        if out_sum is not None and out_sum.exists():
            raise FileExistsError(f"CUPTI summary file already exists: {out_sum}")
        payload = json.dumps(trace_obj, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        summary = {
            "schema": "tokenspeed.cupti_utilization/v1",
            "run_id": self.run_id,
            "rank": self.rank,
            "hardware": asdict(self.hardware),
            "trace": str(out_trace),
            "replays": len(replays),
            "metadata_overflow_replays": sum(
                1 for r in replays if r.get("metadata_overflow")
            ),
            "dropped_records": dropped_records,
            "parse_errors": parse_errors,
            "gpu_events": len(all_gpu_events),
            "clone_map_size": len(clone_map),
            "observer_overhead_count": observer_overhead_count,
            "observer_overhead_ns": observer_overhead_ns_total,
            "uncovered_kernel_count": len(uncovered_kernels),
            "uncovered_gpu_duration_ns": sum(
                k["gpu_duration_ns"] for k in uncovered_kernels
            ),
            "uncovered_kernels": uncovered_kernels,
            "scopes": all_rows,
        }
        tmp_files: list[Path] = []
        published: list[Path] = []
        try:
            fd, tmp_trace_str = tempfile.mkstemp(
                dir=out_trace.parent, prefix=f".{out_trace.name}.", suffix=".tmp"
            )
            tmp_trace = Path(tmp_trace_str)
            tmp_files.append(tmp_trace)
            with os.fdopen(fd, "wb") as raw_fp:
                if out_trace.suffix == ".gz":
                    with gzip.GzipFile(fileobj=raw_fp, mode="wb") as gz:
                        gz.write(payload)
                else:
                    raw_fp.write(payload)
            tmp_sum: Path | None = None
            if out_sum is not None:
                sfd, tmp_sum_str = tempfile.mkstemp(
                    dir=out_sum.parent, prefix=f".{out_sum.name}.", suffix=".tmp"
                )
                tmp_sum = Path(tmp_sum_str)
                tmp_files.append(tmp_sum)
                with os.fdopen(sfd, "w", encoding="utf-8") as sum_fp:
                    sum_fp.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            os.replace(tmp_trace, out_trace)
            tmp_files.remove(tmp_trace)
            published.append(out_trace)
            if out_sum is not None and tmp_sum is not None:
                os.replace(tmp_sum, out_sum)
                tmp_files.remove(tmp_sum)
                published.append(out_sum)
        except BaseException:
            for p in tmp_files:
                p.unlink(missing_ok=True)
            for p in published:
                p.unlink(missing_ok=True)
            raise
        return summary
