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

import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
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
    cudaError_t (*graphGetNodes)(cudaGraph_t, cudaGraphNode_t*, size_t*) = nullptr;
    cudaError_t (*graphNodeGetType)(cudaGraphNode_t, cudaGraphNodeType*) = nullptr;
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
    uint32_t device;
    uint32_t stream;
    uint64_t start;
    uint64_t end;
    uint32_t corr_id;
    uint32_t graph_id;
    uint64_t graph_node_id;
    int32_t gx, gy, gz;
    int32_t bx, by, bz;
    uint16_t regs;
    int32_t static_smem;
    int32_t dyn_smem;
};

struct MemcpyRec {
    uint8_t copy_kind;
    uint64_t bytes;
    uint32_t device;
    uint32_t stream;
    uint64_t start;
    uint64_t end;
    uint32_t corr_id;
    uint32_t graph_id;
    uint64_t graph_node_id;
};

struct MemsetRec {
    uint64_t bytes;
    uint32_t device;
    uint32_t stream;
    uint64_t start;
    uint64_t end;
    uint32_t corr_id;
    uint32_t graph_id;
    uint64_t graph_node_id;
};

std::mutex g_act_mu;
std::vector<KernelRec> g_kernels;
std::vector<MemcpyRec> g_memcpys;
std::vector<MemsetRec> g_memsets;
std::unordered_map<uint32_t, uint64_t> g_ext_corr;
uint64_t g_dropped_records = 0;
uint64_t g_parse_errors = 0;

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

bool ensure_api_loaded(const char* cupti_path, const char* cudart_path, std::string& err) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_api_loaded) {
        return true;
    }
    void* ch = dlopen(cupti_path, RTLD_NOLOAD | RTLD_NOW | RTLD_GLOBAL);
    if (!ch) {
        ch = dlopen(cupti_path, RTLD_NOW | RTLD_GLOBAL);
    }
    if (!ch) {
        const char* dlerr = dlerror();
        err = std::string("dlopen CUPTI failed (") + cupti_path + "): " + (dlerr ? dlerr : "unknown");
        return false;
    }
    void* rh = dlopen(cudart_path, RTLD_NOLOAD | RTLD_NOW | RTLD_GLOBAL);
    if (!rh) {
        rh = dlopen(cudart_path, RTLD_NOW | RTLD_GLOBAL);
    }
    if (!rh) {
        const char* dlerr = dlerror();
        err = std::string("dlopen CUDART failed (") + cudart_path + "): " + (dlerr ? dlerr : "unknown");
        return false;
    }
    g_api.cupti_handle = ch;
    g_api.cudart_handle = rh;
    g_api.cupti_path = cupti_path;
    g_api.cudart_path = cudart_path;

    if (!load_sym(ch, "cuptiSubscribe", g_api.subscribe, err)) return false;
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

    if (!load_sym(rh, "cudaStreamGetCaptureInfo_v2", g_api.streamGetCaptureInfo_v2, err)) return false;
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

void CUPTIAPI resource_callback(
    void* /*userdata*/,
    CUpti_CallbackDomain domain,
    CUpti_CallbackId cbid,
    const void* cbdata) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE || !cbdata) {
        return;
    }
    if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) {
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
    CUcontext ctx,
    uint32_t streamId,
    uint8_t* buffer,
    size_t /*size*/,
    size_t validSize) {
    uint64_t local_parse_errors = 0;
    size_t dropped = 0;
    if (g_api.actGetNumDroppedRecords) {
        if (g_api.actGetNumDroppedRecords(ctx, streamId, &dropped) != CUPTI_SUCCESS) {
            ++local_parse_errors;
        }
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
            if (st == CUPTI_ERROR_MAX_LIMIT_REACHED) {
                break;
            }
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
                        k->deviceId,
                        k->streamId,
                        k->start,
                        k->end,
                        k->correlationId,
                        k->graphId,
                        k->graphNodeId,
                        k->gridX,
                        k->gridY,
                        k->gridZ,
                        k->blockX,
                        k->blockY,
                        k->blockZ,
                        k->registersPerThread,
                        k->staticSharedMemory,
                        k->dynamicSharedMemory,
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
                        m->copyKind,
                        m->bytes,
                        m->deviceId,
                        m->streamId,
                        m->start,
                        m->end,
                        m->correlationId,
                        m->graphId,
                        m->graphNodeId,
                    });
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMSET: {
                    const auto* ms = reinterpret_cast<const CUpti_ActivityMemset4*>(record);
                    local_memsets.push_back(MemsetRec{
                        ms->bytes,
                        ms->deviceId,
                        ms->streamId,
                        ms->start,
                        ms->end,
                        ms->correlationId,
                        ms->graphId,
                        ms->graphNodeId,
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
        for (const auto& kv : local_ext) {
            g_ext_corr[kv.first] = kv.second;
        }
        g_dropped_records += static_cast<uint64_t>(dropped);
        g_parse_errors += local_parse_errors;
    }
    free(buffer);
}

static PyObject* py_init(PyObject* /*self*/, PyObject* args) {
    const char* cupti_path = nullptr;
    const char* cudart_path = nullptr;
    if (!PyArg_ParseTuple(args, "ss", &cupti_path, &cudart_path)) {
        return nullptr;
    }
    std::string err;
    if (!ensure_api_loaded(cupti_path, cudart_path, err)) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!g_tracker_initialized) {
        CUptiResult st = g_api.subscribe(&g_subscriber, resource_callback, nullptr);
        if (st == CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED) {
            PyErr_SetString(
                PyExc_RuntimeError,
                "cuptiSubscribe failed: CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED "
                "(another CUPTI subscriber such as torch.profiler/Kineto or nsys is already active in this process)");
            return nullptr;
        }
        if (st != CUPTI_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError, ("cuptiSubscribe failed: " + cupti_err_str(st)).c_str());
            return nullptr;
        }
        st = g_api.enableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
        if (st != CUPTI_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError, ("cuptiEnableCallback(GRAPHNODE_CLONED) failed: " + cupti_err_str(st)).c_str());
            return nullptr;
        }
        g_tracker_initialized = true;
    }
    Py_RETURN_NONE;
}

static PyObject* py_start_activity(PyObject* /*self*/, PyObject* /*args*/) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!g_api_loaded) {
        PyErr_SetString(PyExc_RuntimeError, "Call init() before start_activity()");
        return nullptr;
    }
    if (g_activity_active) {
        PyErr_SetString(PyExc_RuntimeError, "CUPTI activity collection is already active");
        return nullptr;
    }
    if (!g_callbacks_registered) {
        CUptiResult st = g_api.actRegisterCallbacks(buffer_requested, buffer_completed);
        if (st != CUPTI_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError, ("cuptiActivityRegisterCallbacks failed: " + cupti_err_str(st)).c_str());
            return nullptr;
        }
        g_callbacks_registered = true;
    }
    {
        std::lock_guard<std::mutex> alk(g_act_mu);
        g_kernels.clear();
        g_memcpys.clear();
        g_memsets.clear();
        g_ext_corr.clear();
        g_dropped_records = 0;
        g_parse_errors = 0;
    }
    const CUpti_ActivityKind kinds[] = {
        CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
        CUPTI_ACTIVITY_KIND_MEMCPY,
        CUPTI_ACTIVITY_KIND_MEMSET,
        CUPTI_ACTIVITY_KIND_RUNTIME,
        CUPTI_ACTIVITY_KIND_DRIVER,
        CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
    };
    size_t enabled_count = 0;
    for (CUpti_ActivityKind kind : kinds) {
        CUptiResult st = g_api.actEnable(kind);
        if (st != CUPTI_SUCCESS) {
            Py_BEGIN_ALLOW_THREADS
            for (size_t i = enabled_count; i > 0; --i) {
                g_api.actDisable(kinds[i - 1]);
            }
            g_api.actFlushAll(1);
            Py_END_ALLOW_THREADS
            {
                std::lock_guard<std::mutex> alk(g_act_mu);
                g_kernels.clear();
                g_memcpys.clear();
                g_memsets.clear();
                g_ext_corr.clear();
                g_dropped_records = 0;
                g_parse_errors = 0;
            }
            PyErr_SetString(PyExc_RuntimeError, ("cuptiActivityEnable failed: " + cupti_err_str(st)).c_str());
            return nullptr;
        }
        ++enabled_count;
    }
    g_activity_active = true;
    Py_RETURN_NONE;
}

static PyObject* py_push_external_id(PyObject* /*self*/, PyObject* args) {
    unsigned long long ext_id = 0;
    if (!PyArg_ParseTuple(args, "K", &ext_id)) {
        return nullptr;
    }
    if (!g_api_loaded) {
        PyErr_SetString(PyExc_RuntimeError, "CUPTI not initialized");
        return nullptr;
    }
    CUptiResult st = g_api.actPushExtCorr(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, static_cast<uint64_t>(ext_id));
    if (st != CUPTI_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, ("cuptiActivityPushExternalCorrelationId failed: " + cupti_err_str(st)).c_str());
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_pop_external_id(PyObject* /*self*/, PyObject* /*args*/) {
    if (!g_api_loaded) {
        PyErr_SetString(PyExc_RuntimeError, "CUPTI not initialized");
        return nullptr;
    }
    uint64_t popped = 0;
    CUptiResult st = g_api.actPopExtCorr(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &popped);
    if (st != CUPTI_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, ("cuptiActivityPopExternalCorrelationId failed: " + cupti_err_str(st)).c_str());
        return nullptr;
    }
    return PyLong_FromUnsignedLongLong(popped);
}

static PyObject* py_stop_and_flush(PyObject* /*self*/, PyObject* /*args*/) {
    {
        std::lock_guard<std::mutex> lk(g_init_mu);
        if (!g_activity_active) {
            PyErr_SetString(PyExc_RuntimeError, "CUPTI activity collection is not active");
            return nullptr;
        }
        Py_BEGIN_ALLOW_THREADS
        g_api.actFlushAll(1);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_MEMCPY);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_MEMSET);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_RUNTIME);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_DRIVER);
        g_api.actDisable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
        Py_END_ALLOW_THREADS
        g_activity_active = false;
    }

    std::vector<KernelRec> kernels;
    std::vector<MemcpyRec> memcpys;
    std::vector<MemsetRec> memsets;
    std::unordered_map<uint32_t, uint64_t> ext_corr;
    std::unordered_map<uint64_t, uint64_t> clone_map;
    uint64_t dropped_records = 0;
    uint64_t parse_errors = 0;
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

    PyObject* py_kernels = PyList_New(kernels.size());
    PyObject* py_memcpys = PyList_New(memcpys.size());
    PyObject* py_memsets = PyList_New(memsets.size());
    PyObject* py_ext = PyDict_New();
    PyObject* py_clones = PyDict_New();
    PyObject* py_dropped = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(dropped_records));
    PyObject* py_parse_err = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(parse_errors));
    PyObject* out = PyDict_New();
    if (!py_kernels || !py_memcpys || !py_memsets || !py_ext || !py_clones || !py_dropped || !py_parse_err || !out) {
        Py_XDECREF(py_kernels);
        Py_XDECREF(py_memcpys);
        Py_XDECREF(py_memsets);
        Py_XDECREF(py_ext);
        Py_XDECREF(py_clones);
        Py_XDECREF(py_dropped);
        Py_XDECREF(py_parse_err);
        Py_XDECREF(out);
        return nullptr;
    }

    bool ok = true;
    for (size_t i = 0; i < kernels.size(); ++i) {
        const auto& k = kernels[i];
        PyObject* tup = Py_BuildValue(
            "(sIIKKIIKiiiiiiHii)",
            k.name.c_str(),
            k.device,
            k.stream,
            static_cast<unsigned long long>(k.start),
            static_cast<unsigned long long>(k.end),
            k.corr_id,
            k.graph_id,
            static_cast<unsigned long long>(k.graph_node_id),
            k.gx, k.gy, k.gz,
            k.bx, k.by, k.bz,
            k.regs,
            k.static_smem,
            k.dyn_smem);
        if (!tup) {
            ok = false;
            break;
        }
        PyList_SET_ITEM(py_kernels, i, tup);
    }

    for (size_t i = 0; ok && i < memcpys.size(); ++i) {
        const auto& m = memcpys[i];
        PyObject* tup = Py_BuildValue(
            "(BKIIKKIIK)",
            static_cast<unsigned int>(m.copy_kind),
            static_cast<unsigned long long>(m.bytes),
            m.device,
            m.stream,
            static_cast<unsigned long long>(m.start),
            static_cast<unsigned long long>(m.end),
            m.corr_id,
            m.graph_id,
            static_cast<unsigned long long>(m.graph_node_id));
        if (!tup) {
            ok = false;
            break;
        }
        PyList_SET_ITEM(py_memcpys, i, tup);
    }

    for (size_t i = 0; ok && i < memsets.size(); ++i) {
        const auto& ms = memsets[i];
        PyObject* tup = Py_BuildValue(
            "(KIIKKIIK)",
            static_cast<unsigned long long>(ms.bytes),
            ms.device,
            ms.stream,
            static_cast<unsigned long long>(ms.start),
            static_cast<unsigned long long>(ms.end),
            ms.corr_id,
            ms.graph_id,
            static_cast<unsigned long long>(ms.graph_node_id));
        if (!tup) {
            ok = false;
            break;
        }
        PyList_SET_ITEM(py_memsets, i, tup);
    }

    for (const auto& kv : ext_corr) {
        if (!ok) break;
        PyObject* k = PyLong_FromUnsignedLong(kv.first);
        PyObject* v = PyLong_FromUnsignedLongLong(kv.second);
        if (!k || !v || PyDict_SetItem(py_ext, k, v) != 0) {
            Py_XDECREF(k);
            Py_XDECREF(v);
            ok = false;
            break;
        }
        Py_DECREF(k);
        Py_DECREF(v);
    }

    for (const auto& kv : clone_map) {
        if (!ok) break;
        PyObject* k = PyLong_FromUnsignedLongLong(kv.first);
        PyObject* v = PyLong_FromUnsignedLongLong(kv.second);
        if (!k || !v || PyDict_SetItem(py_clones, k, v) != 0) {
            Py_XDECREF(k);
            Py_XDECREF(v);
            ok = false;
            break;
        }
        Py_DECREF(k);
        Py_DECREF(v);
    }

    if (ok) {
        ok = PyDict_SetItemString(out, "kernels", py_kernels) == 0 &&
             PyDict_SetItemString(out, "memcpys", py_memcpys) == 0 &&
             PyDict_SetItemString(out, "memsets", py_memsets) == 0 &&
             PyDict_SetItemString(out, "external_corrs", py_ext) == 0 &&
             PyDict_SetItemString(out, "clone_map", py_clones) == 0 &&
             PyDict_SetItemString(out, "dropped_records", py_dropped) == 0 &&
             PyDict_SetItemString(out, "parse_errors", py_parse_err) == 0;
    }
    Py_DECREF(py_kernels);
    Py_DECREF(py_memcpys);
    Py_DECREF(py_memsets);
    Py_DECREF(py_ext);
    Py_DECREF(py_clones);
    Py_DECREF(py_dropped);
    Py_DECREF(py_parse_err);
    if (!ok) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

static PyObject* py_capture_snapshot(PyObject* /*self*/, PyObject* args) {
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "K", &stream_ptr)) {
        return nullptr;
    }
    if (!g_api_loaded) {
        PyErr_SetString(PyExc_RuntimeError, "CUPTI not initialized");
        return nullptr;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long seq = 0;
    cudaGraph_t graph = nullptr;
    cudaError_t ce = g_api.streamGetCaptureInfo_v2(
        reinterpret_cast<cudaStream_t>(stream_ptr), &status, &seq, &graph, nullptr, nullptr);
    if (ce != cudaSuccess || status != cudaStreamCaptureStatusActive || !graph) {
        PyErr_SetString(PyExc_RuntimeError, "Graph capture is not active on this stream");
        return nullptr;
    }
    uint32_t graph_id = 0;
    CUptiResult st = g_api.getGraphId(reinterpret_cast<CUgraph>(graph), &graph_id);
    if (st != CUPTI_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, ("cuptiGetGraphId failed: " + cupti_err_str(st)).c_str());
        return nullptr;
    }
    size_t count = 0;
    ce = g_api.graphGetNodes(graph, nullptr, &count);
    if (ce != cudaSuccess) {
        PyErr_SetString(PyExc_RuntimeError, "cudaGraphGetNodes(count) failed");
        return nullptr;
    }
    PyObject* py_nodes = PyList_New(count);
    if (!py_nodes) {
        return nullptr;
    }
    if (count > 0) {
        std::vector<cudaGraphNode_t> handles(count);
        ce = g_api.graphGetNodes(graph, handles.data(), &count);
        if (ce != cudaSuccess) {
            Py_DECREF(py_nodes);
            PyErr_SetString(PyExc_RuntimeError, "cudaGraphGetNodes failed");
            return nullptr;
        }
        for (size_t i = 0; i < count; ++i) {
            uint64_t nid = 0;
            st = g_api.getGraphNodeId(reinterpret_cast<CUgraphNode>(handles[i]), &nid);
            if (st != CUPTI_SUCCESS) {
                Py_DECREF(py_nodes);
                PyErr_SetString(PyExc_RuntimeError, ("cuptiGetGraphNodeId failed: " + cupti_err_str(st)).c_str());
                return nullptr;
            }
            cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
            int type_code = (g_api.graphNodeGetType(handles[i], &ntype) == cudaSuccess)
                ? static_cast<int>(ntype)
                : -1;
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
    if (!g_api_loaded) {
        PyErr_SetString(PyExc_RuntimeError, "CUPTI not initialized");
        return nullptr;
    }
    uint64_t ts = 0;
    CUptiResult st = g_api.getTimestamp(&ts);
    if (st != CUPTI_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, ("cuptiGetTimestamp failed: " + cupti_err_str(st)).c_str());
        return nullptr;
    }
    return PyLong_FromUnsignedLongLong(ts);
}

static PyMethodDef kMethods[] = {
    {"init", py_init, METH_VARARGS, "Load CUPTI/CUDART and subscribe graph node clone tracker."},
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


def discover_cupti_and_cudart() -> tuple[str, str, str, str]:
    """Locate (cupti_lib, cupti_include, cudart_lib, cuda_include) on this host."""
    maps = Path("/proc/self/maps").read_text()
    loaded_cupti = None
    loaded_cudart = None
    for line in maps.splitlines():
        parts = line.split()
        if not parts or not parts[-1].startswith("/"):
            continue
        p = parts[-1]
        name = Path(p).name
        if loaded_cupti is None and name.startswith("libcupti.so"):
            loaded_cupti = str(Path(p).resolve())
        if loaded_cudart is None and name.startswith("libcudart.so"):
            loaded_cudart = str(Path(p).resolve())

    cupti_inc = None
    cupti_lib = loaded_cupti
    # Prefer nvidia.cuda_cupti wheel installed in the active Python env.
    try:
        import nvidia.cuda_cupti as ncc

        pkg_root = Path(next(iter(ncc.__path__)))
        if (pkg_root / "include" / "cupti.h").is_file():
            cupti_inc = str(pkg_root / "include")
        if cupti_lib is None:
            for cand in (
                pkg_root / "lib" / "libcupti.so.12",
                pkg_root / "lib" / "libcupti.so",
            ):
                if cand.is_file():
                    cupti_lib = str(cand.resolve())
                    break
    except Exception:
        pass

    cuda_inc = None
    cudart_lib = loaded_cudart
    try:
        import nvidia.cuda_runtime as ncr

        pkg_root = Path(next(iter(ncr.__path__)))
        if (pkg_root / "include" / "cuda_runtime_api.h").is_file() and (
            pkg_root / "include" / "crt" / "host_defines.h"
        ).is_file():
            cuda_inc = str(pkg_root / "include")
        if cudart_lib is None:
            for cand in (
                pkg_root / "lib" / "libcudart.so.12",
                pkg_root / "lib" / "libcudart.so",
            ):
                if cand.is_file():
                    cudart_lib = str(cand.resolve())
                    break
    except Exception:
        pass

    for root in (
        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")),
        Path("/usr/local/cuda-12.8"),
        Path("/usr/local/cuda-12.4"),
        Path("/usr/local/cuda"),
    ):
        if cupti_inc is None and (root / "extras/CUPTI/include/cupti.h").is_file():
            cupti_inc = str(root / "extras/CUPTI/include")
        if cupti_lib is None:
            for cand in (
                root / "extras/CUPTI/lib64/libcupti.so.12",
                root / "extras/CUPTI/lib64/libcupti.so",
            ):
                if cand.is_file():
                    cupti_lib = str(cand.resolve())
                    break
        if cuda_inc is None and (root / "include/cuda_runtime_api.h").is_file():
            cuda_inc = str(root / "include")
        if cudart_lib is None:
            for cand in (root / "lib64/libcudart.so.12", root / "lib64/libcudart.so"):
                if cand.is_file():
                    cudart_lib = str(cand.resolve())
                    break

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
    py_inc = None
    for cand in (
        sysconfig.get_paths()["include"],
        str(
            Path(sys.base_prefix)
            / "include"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
        ),
        *(p for p in os.environ.get("CPATH", "").split(":") if p),
        "/usr/local/conda/include/python3.11",
    ):
        if cand and (Path(cand) / "Python.h").is_file():
            py_inc = cand
            break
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
        pid = os.getpid()
        tid = threading.get_ident()
        src_path = cache_root / f"_tokenspeed_cupti_ext_{key}.{pid}.{tid}.tmp.cpp"
        tmp_so = cache_root / f"_tokenspeed_cupti_ext_{key}.{pid}.{tid}.tmp.so"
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
            if e > hi:
                hi = e
        else:
            total += hi - lo
            lo, hi = s, e
    total += hi - lo
    return ordered[0][0], max(e for _, e in ordered), total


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
        elem = torch.empty((), dtype=dt).element_size()
        nbytes = snap["count"] * elem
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
    ):
        self.session, self.costs, self.hardware = session, costs, hardware
        self.capture_id, self.graph_key, self.nodes = capture_id, graph_key, nodes
        self.max_metadata_bytes, self.max_scopes = max_metadata_bytes, max_scopes
        self.metadata, self.modules = metadata, modules
        self.storage = torch.zeros(
            max_metadata_bytes, dtype=torch.uint8, device=torch.cuda.current_device()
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
        self._observer_depth += 1
        before = self.nodes.snapshot() if self._observer_depth == 1 else None
        try:
            yield
        finally:
            try:
                if self._observer_depth == 1 and before is not None:
                    self.observer_nodes.update(
                        self._diff(
                            before, "Observer scope changed capture graph identity"
                        )[1]
                    )
            finally:
                self._observer_depth -= 1

    def __enter__(self) -> GraphCapture:
        self._capture_token = _current_graph_capture.set(self)
        try:
            with ExitStack() as ctxs:
                for entry in self.modules:
                    if len(entry) == 4:
                        mod, lid, name, model_name = entry
                    else:
                        mod, lid, name = entry
                        model_name = None
                    ctxs.enter_context(
                        self.session.watch_module(
                            mod, layer_id=lid, name=name, model_name=model_name
                        )
                    )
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
            "integer_snapshots": [asdict(i) for i in self.snapshots],
            "integer_metadata_bytes": self.used,
            "unavailable_integer_metadata": self.unavailable,
            "static_metadata": self.metadata,
        }

    def snapshot_integer_selection(self, producer, target, inputs, name) -> None:
        from tokenspeed_kernel.op_profile import _snapshot_selection

        with self.observer_scope():
            _snapshot_selection(self, producer, target, inputs, name)

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        target[name] = None
        start = (self.used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        reason = (
            "cpu_integer_argument_not_dynamic_capture_bound"
            if source.device.type != "cuda"
            else (
                "integer_argument_on_other_device"
                if source.device.index != torch.cuda.current_device()
                else (
                    "capture_metadata_byte_capacity"
                    if end > self.max_metadata_bytes
                    else None
                )
            )
        )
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

    def resolve_pending(self) -> None:
        for stream in self._streams:
            stream.synchronize()
        for target, name, host, nbytes in self._pending:
            target[name] = tuple(host.tolist())
            self._cupti._release_pinned_bytes(nbytes)
        self._pending.clear()
        self._pending_bytes = 0
        self._streams.clear()

    def discard(self) -> None:
        for _, _, _, nbytes in self._pending:
            self._cupti._release_pinned_bytes(nbytes)
        self._pending.clear()
        self._pending_bytes = 0
        self._streams.clear()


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
        self._replays: list[dict[str, Any]] = []
        self._eager_scopes: list[dict[str, Any]] = []
        self._eager_scope_stack: list[int] = []
        self._observer_ext_ids: set[int] = set()
        self._eager_sessions: list[dict[str, Any]] = []
        self._pending_eager: list[tuple[ProfileSession, _CuptiEagerObserver]] = []
        self._metadata_lock = threading.Lock()
        self._outstanding_replays: dict[str, dict[str, Any]] = {}
        self._inflight_decodes: dict[str, threading.Event] = {}
        self._outstanding_pinned_bytes = 0
        self._outstanding_replay_slots = 0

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
                copy_event = replay.get("copy_event")
                pinned_bytes = replay.get("pinned_bytes", 0)
                replay["host_buf"] = None
                replay["copy_event"] = None
                if host_buf is None:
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
            cap = replay.get("capture_report") or {}
            replay["decoded_snaps"] = _decode_snapshot_values(
                host_buf, cap.get("integer_snapshots", [])
            )
            return True
        finally:
            with self._metadata_lock:
                self._outstanding_pinned_bytes = max(
                    0, self._outstanding_pinned_bytes - pinned_bytes
                )
                self._outstanding_replay_slots = max(
                    0, self._outstanding_replay_slots - 1
                )
                if self._inflight_decodes.get(step_id) is done_event:
                    self._inflight_decodes.pop(step_id, None)
            done_event.set()

    def _drain_completed_replays(self) -> None:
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
        if self._active:
            return
        self._wait_inflight_decodes()
        self._replays.clear()
        self._eager_scopes.clear()
        self._eager_scope_stack.clear()
        self._observer_ext_ids.clear()
        self._eager_sessions.clear()
        for _, observer in self._pending_eager:
            observer.discard()
        self._pending_eager.clear()
        with self._metadata_lock:
            self._outstanding_replays.clear()
            self._outstanding_pinned_bytes = 0
            self._outstanding_replay_slots = 0
        self._ext.start_activity()
        self._active = True

    def abort(self) -> None:
        """Idempotently disable CUPTI activity collection and release retained buffers."""
        if self._active:
            try:
                self._ext.stop_and_flush()
            finally:
                self._active = False
        self._wait_inflight_decodes()
        for _, observer in self._pending_eager:
            observer.discard()
        self._pending_eager.clear()
        self._replays.clear()
        self._eager_scopes.clear()
        self._eager_scope_stack.clear()
        self._observer_ext_ids.clear()
        self._eager_sessions.clear()
        with self._metadata_lock:
            self._outstanding_replays.clear()
            self._outstanding_pinned_bytes = 0
            self._outstanding_replay_slots = 0

    @contextmanager
    def replay_scope(
        self,
        *,
        step_id: str,
        iter_id: int,
        capture: Any,
        geometry: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        """Wrap one ``graph.replay()`` call with a unique CUPTI external correlation ID."""
        if not self._active or capture is None:
            yield
            return
        ext_id = self._next_ext_id
        self._next_ext_id += 1
        cpu_start_ns = self._ext.get_timestamp()
        self._ext.push_external_id(ext_id)
        try:
            yield
        finally:
            self._ext.pop_external_id()
        cpu_end_ns = self._ext.get_timestamp()
        host_buf = None
        copy_event = None
        pinned_bytes = 0
        metadata_overflow = False
        if capture.used > 0:
            self._drain_completed_replays()
            if self._reserve_pinned_bytes(capture.used, replay_slot=True):
                pinned_bytes = capture.used
                try:
                    with self.observer_scope():
                        host_buf = torch.empty(
                            capture.used, dtype=torch.uint8, pin_memory=True
                        )
                        host_buf.copy_(
                            capture.storage[: capture.used], non_blocking=True
                        )
                        if capture.storage.is_cuda:
                            stream = torch.cuda.current_stream(capture.storage.device)
                            capture.storage.record_stream(stream)
                            copy_event = torch.cuda.Event()
                            copy_event.record(stream)
                except BaseException:
                    self._release_pinned_bytes(pinned_bytes, replay_slot=True)
                    raise
            else:
                metadata_overflow = True
        replay = {
            "ext_id": ext_id,
            "step_id": step_id,
            "iter_id": iter_id,
            "capture_report": capture.report,
            "geometry": dict(geometry or {}),
            "host_buf": host_buf,
            "copy_event": copy_event,
            "decoded_snaps": None,
            "pinned_bytes": pinned_bytes,
            "metadata_overflow": metadata_overflow,
            "cpu_start_ns": cpu_start_ns,
            "cpu_end_ns": cpu_end_ns,
        }
        self._replays.append(replay)
        if host_buf is not None:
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
        self._eager_scope_stack.append(ext_id)
        cpu_start_ns = self._ext.get_timestamp()
        self._ext.push_external_id(ext_id)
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

    def register_eager_report(self, report: dict[str, Any]) -> None:
        self._eager_sessions.append(report)

    def stop_and_export(
        self,
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Flush CUPTI activity, compute MFU/MBU for all replays/eager scopes, and export Perfetto JSON."""
        try:
            return self._stop_and_export_impl(
                trace_path=trace_path, summary_path=summary_path
            )
        finally:
            if self._active:
                try:
                    self._ext.stop_and_flush()
                except Exception:
                    pass
                finally:
                    self._active = False
            self._wait_inflight_decodes()
            for _, observer in self._pending_eager:
                observer.discard()
            self._pending_eager.clear()
            self._replays.clear()
            self._eager_scopes.clear()
            self._eager_scope_stack.clear()
            self._observer_ext_ids.clear()
            self._eager_sessions.clear()
            with self._metadata_lock:
                self._outstanding_replays.clear()
                self._outstanding_pinned_bytes = 0
                self._outstanding_replay_slots = 0

    def _stop_and_export_impl(
        self,
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
    ) -> dict[str, Any]:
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
        ext_corr: dict[int, int] = raw["external_corrs"]
        clone_map: dict[int, int] = raw["clone_map"]
        dropped_records = int(raw.get("dropped_records", 0))
        parse_errors = int(raw.get("parse_errors", 0))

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
            id(ev) for ev in all_gpu_events if ev["ext_id"] in self._observer_ext_ids
        }

        # Base timestamp (in ns) for clean readable Perfetto timelines starting near 0.
        all_ts = [e["start_ns"] for e in all_gpu_events] + [
            r["cpu_start_ns"] for r in self._replays
        ]
        t0_ns = min(all_ts) if all_ts else 0

        def _emit_scope_rows(
            rows: list[dict[str, Any]],
            scope_spans: dict[str, tuple[int, int, int]],
            *,
            mode: str,
            step_id: str | None = None,
        ) -> None:
            for row in rows:
                if step_id is not None:
                    row["step_id"] = step_id
                row["execution_mode"] = mode
                lbl = row["trace_label"]
                if lbl in scope_spans:
                    row["gpu_active_ns"] = scope_spans[lbl][2]
                all_rows.append(row)
                if lbl not in scope_spans:
                    continue
                s_ns, e_ns, _ = scope_spans[lbl]
                kind = row["kind"]
                tid = (
                    "Model"
                    if kind == "layer" and row["layer_id"] is None
                    else ("Layer" if kind == "layer" else "Op")
                )
                extra = {"execution_mode": mode}
                if step_id is not None:
                    extra["step_id"] = step_id
                tokenspeed_events.append(
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "name": row["nvtx_label"],
                        "pid": f"Rank {self.rank} TokenSpeed",
                        "tid": tid,
                        "ts": (s_ns - t0_ns) / 1000.0,
                        "dur": max(0.001, (e_ns - s_ns) / 1000.0),
                        "args": {**_torch_trace_args(row), **extra},
                    }
                )

        # 1. Attribute every CUDA Graph replay step using exact graphNodeId matching.
        for replay in self._replays:
            cap = replay["capture_report"]
            if cap is None:
                continue
            step_iter = replay["iter_id"]
            ext_id = replay["ext_id"]
            replay_evs = by_ext.get(ext_id, [])

            replay_cpu_events.append(
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": f"cudaGraphLaunch | {replay['step_id']}",
                    "pid": f"Rank {self.rank} CPU",
                    "tid": "Graph Replay",
                    "ts": (replay["cpu_start_ns"] - t0_ns) / 1000.0,
                    "dur": max(
                        0.0, (replay["cpu_end_ns"] - replay["cpu_start_ns"]) / 1000.0
                    ),
                    "args": {
                        "step_id": replay["step_id"],
                        "iter_id": step_iter,
                        "gpu_events": len(replay_evs),
                        **replay["geometry"],
                    },
                }
            )

            # Build per-replay concrete report with this step's live integer snapshots.
            snap_vals = replay.get("decoded_snaps") or {}
            replay_geom = replay.get("geometry") or {}
            padded_batch = replay_geom.get("padded_batch_size")
            if type(padded_batch) is not int:
                padded_batch = (cap.get("graph_capture") or {}).get("batch_size")
            if type(padded_batch) is not int:
                padded_batch = (cap.get("static_metadata") or {}).get("logical_batch")
            live_batch = replay_geom.get("batch_size")
            padded_replay = (
                (
                    type(padded_batch) is int
                    and type(live_batch) is int
                    and live_batch != padded_batch
                )
                or bool(replay_geom.get("query_shard"))
                or bool(replay_geom.get("query_sharded"))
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
                    op_copy["scalar_args"] = sa
                tv = dict(op.get("tensor_values") or {})
                for name in list(tv.keys()):
                    key = (op["trace_label"], name)
                    if key in snap_vals:
                        tv[name] = list(snap_vals[key])
                for (lbl, name), vals in snap_vals.items():
                    if lbl == op["trace_label"]:
                        tv[name] = list(vals)
                if replay.get("metadata_overflow"):
                    for snap in cap.get("integer_snapshots", ()):
                        if snap["trace_label"] == op["trace_label"]:
                            tv[snap["name"]] = None
                op_copy["tensor_values"] = tv
                step_ops.append(op_copy)
            step_layers = [{**ly, "iter_id": step_iter} for ly in cap["layers"]]
            step_report = {
                **cap,
                "ops": step_ops,
                "layers": step_layers,
            }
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

            # Identify dependency-only nodes (EMPTY=5, WAIT_EVENT=6, EVENT_RECORD=7).
            dependency_nodes = {
                item["graph_node_id"]
                for item in cap.get("graph_node_types", ())
                if item.get("unavailable_reason") is None
                and item.get("cuda_graph_node_type") in {5, 6, 7}
            }
            graph_scopes_raw = cap.get("graph_scopes", ())
            scope_nodes = {
                s["trace_label"]: set(s.get("graph_node_ids", ())) - observer_nodes
                for s in graph_scopes_raw
            }
            # Build exact parent -> descendant op map from recorded graph_scopes.
            gs_by_id = {s["scope_id"]: s for s in graph_scopes_raw if "scope_id" in s}
            gs_children: dict[int, list[int]] = defaultdict(list)
            for s in graph_scopes_raw:
                pid = s.get("parent_scope_id")
                if pid is not None and "scope_id" in s:
                    gs_children[pid].append(s["scope_id"])
            op_labels = {op["trace_label"] for op in step_ops}

            def _graph_descendant_ops(sid: int) -> list[str]:
                found: list[str] = []
                for cid in gs_children.get(sid, ()):
                    child = gs_by_id[cid]
                    clbl = child["trace_label"]
                    if clbl in op_labels:
                        found.append(clbl)
                    found.extend(_graph_descendant_ops(cid))
                return found

            graph_descendants = {
                s["trace_label"]: _graph_descendant_ops(s["scope_id"])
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
                ivs = [(e["start_ns"], e["end_ns"]) for e in evs_for_scope]
                merged = _merged_span(ivs)
                if merged is not None and not missing:
                    s_ns, e_ns, active_ns = merged
                    scope_spans[lbl] = (s_ns, e_ns, active_ns)
                    obs_overhead = subtract_observer_overhead_ns(
                        ivs, replay_obs_ivs, s_ns, e_ns
                    )
                    dur_ns = (
                        max(1.0, (e_ns - s_ns) - obs_overhead)
                        if (e_ns - s_ns) > 0
                        else 0.0
                    )
                    pdl_wait = sum(pdl_by_event[id(e)][0] for e in evs_for_scope)
                    excl_ns = (
                        sum(pdl_by_event[id(e)][1] for e in evs_for_scope)
                        if pdl_wait > 0
                        else None
                    )
                    concurrent_ns = compute_concurrent_overlap_ns(evs_for_scope)
                    timings.append(
                        ScopeTiming(
                            lbl,
                            s_ns,
                            e_ns,
                            dur_ns,
                            pdl_wait_ns=pdl_wait,
                            exclusive_gpu_duration_ns=excl_ns,
                            concurrent_overlap_ns=concurrent_ns,
                            observer_overhead_ns=obs_overhead,
                            gpu_events=tuple(evs_for_scope),
                        )
                    )
                elif missing:
                    timings.append(
                        ScopeTiming(
                            lbl,
                            0,
                            0,
                            0,
                            unavailable_reason=(
                                f"missing GPU activity for {len(missing)}/{len(required)} captured graphNodeIds"
                            ),
                        )
                    )
                else:
                    timings.append(
                        ScopeTiming(
                            lbl,
                            0,
                            0,
                            0,
                            unavailable_reason="no GPU activity matched captured graphNodeIds",
                        )
                    )

            rows = analyze_utilization(
                step_report, timings, self.hardware, descendant_ops=graph_descendants
            )
            _emit_scope_rows(
                rows, scope_spans, mode="cuda_graph_replay", step_id=replay["step_id"]
            )

        # 2. Attribute any eager sessions recorded under the same CUPTI window.
        if self._eager_sessions and self._eager_scopes:
            children_map: dict[int, list[int]] = defaultdict(list)
            ext_to_label: dict[int, str] = {}
            label_to_ext: dict[str, int] = {}
            for sc in self._eager_scopes:
                label_to_ext[sc["trace_label"]] = sc["ext_id"]
                ext_to_label[sc["ext_id"]] = sc["trace_label"]
                if sc["parent_ext_id"] is not None:
                    children_map[sc["parent_ext_id"]].append(sc["ext_id"])

            eager_non_obs_evs = [
                ev
                for eid, evs in by_ext.items()
                if eid not in self._observer_ext_ids and eid in ext_to_label
                for ev in evs
            ]
            eager_pdl = compute_pdl_event_attribution(eager_non_obs_evs)
            eager_obs_ivs = [
                (ev["start_ns"], ev["end_ns"])
                for eid in self._observer_ext_ids
                for ev in by_ext.get(eid, ())
            ]

            def _subtree_events(root_ext: int) -> list[dict[str, Any]]:
                if root_ext in self._observer_ext_ids:
                    return []
                out_evs = list(by_ext.get(root_ext, ()))
                for ch in children_map.get(root_ext, ()):
                    out_evs.extend(_subtree_events(ch))
                return out_evs

            for erep in self._eager_sessions:
                e_op_labels = {op["trace_label"] for op in erep["ops"]}

                def _eager_descendant_ops(root_ext: int) -> list[str]:
                    found: list[str] = []
                    for ch in children_map.get(root_ext, ()):
                        clbl = ext_to_label.get(ch)
                        if clbl in e_op_labels:
                            found.append(clbl)
                        found.extend(_eager_descendant_ops(ch))
                    return found

                eager_descendants = {
                    ly["trace_label"]: _eager_descendant_ops(
                        label_to_ext[ly["trace_label"]]
                    )
                    for ly in erep["layers"]
                    if ly["trace_label"] in label_to_ext
                }
                timings = []
                scope_spans = {}
                cupti_loss_reason = (
                    f"CUPTI activity incomplete (dropped_records={dropped_records}, parse_errors={parse_errors})"
                    if (dropped_records > 0 or parse_errors > 0)
                    else None
                )
                for rec in erep["ops"] + erep["layers"]:
                    lbl = rec["trace_label"]
                    eid = label_to_ext.get(lbl)
                    evs_for_scope = _subtree_events(eid) if eid is not None else []
                    if lbl in e_op_labels:
                        covered_event_ids.update(id(e) for e in evs_for_scope)
                    ivs = [(e["start_ns"], e["end_ns"]) for e in evs_for_scope]
                    merged = _merged_span(ivs)
                    if cupti_loss_reason is not None:
                        s_ns, e_ns = (
                            (merged[0], merged[1]) if merged is not None else (0, 0)
                        )
                        timings.append(
                            ScopeTiming(
                                lbl,
                                s_ns,
                                e_ns,
                                0,
                                unavailable_reason=cupti_loss_reason,
                            )
                        )
                    elif merged is not None:
                        s_ns, e_ns, active_ns = merged
                        scope_spans[lbl] = (s_ns, e_ns, active_ns)
                        obs_overhead = subtract_observer_overhead_ns(
                            ivs, eager_obs_ivs, s_ns, e_ns
                        )
                        dur_ns = (
                            max(1.0, (e_ns - s_ns) - obs_overhead)
                            if (e_ns - s_ns) > 0
                            else 0.0
                        )
                        pdl_wait = sum(
                            eager_pdl.get(id(e), (0.0, 0.0))[0] for e in evs_for_scope
                        )
                        excl_ns = (
                            sum(
                                eager_pdl.get(
                                    id(e), (0.0, float(e["end_ns"] - e["start_ns"]))
                                )[1]
                                for e in evs_for_scope
                            )
                            if pdl_wait > 0
                            else None
                        )
                        concurrent_ns = compute_concurrent_overlap_ns(evs_for_scope)
                        timings.append(
                            ScopeTiming(
                                lbl,
                                s_ns,
                                e_ns,
                                dur_ns,
                                pdl_wait_ns=pdl_wait,
                                exclusive_gpu_duration_ns=excl_ns,
                                concurrent_overlap_ns=concurrent_ns,
                                observer_overhead_ns=obs_overhead,
                                gpu_events=tuple(evs_for_scope),
                            )
                        )
                    else:
                        timings.append(
                            ScopeTiming(
                                lbl,
                                0,
                                0,
                                0,
                                unavailable_reason="no GPU activity matched eager scope",
                            )
                        )
                rows = analyze_utilization(
                    erep, timings, self.hardware, descendant_ops=eager_descendants
                )
                _emit_scope_rows(rows, scope_spans, mode="eager")

        # 3. Build Perfetto Chrome trace JSON and coverage/observer accounting.
        trace_events: list[dict[str, Any]] = []
        observer_overhead_count = 0
        observer_overhead_ns_total = 0
        uncovered_kernels: list[dict[str, Any]] = []
        for ev in all_gpu_events:
            is_obs = id(ev) in observer_event_ids
            ev_args = dict(ev["args"])
            ev_cat = ev["cat"]
            if is_obs:
                observer_overhead_count += 1
                observer_overhead_ns_total += max(0, ev["end_ns"] - ev["start_ns"])
                ev_args["original_cat"] = ev_cat
                ev_args["classification"] = "observer_overhead"
                ev_args["observer_overhead"] = True
                ev_cat = "observer_overhead"
            elif id(ev) not in covered_event_ids and ev["cat"] == "kernel":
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
                {
                    "ph": "X",
                    "cat": ev_cat,
                    "name": ev["name"],
                    "pid": f"Rank {self.rank} GPU {ev['device']}",
                    "tid": f"stream {ev['stream']}",
                    "ts": (ev["start_ns"] - t0_ns) / 1000.0,
                    "dur": max(0.001, (ev["end_ns"] - ev["start_ns"]) / 1000.0),
                    "args": ev_args,
                }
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
        payload = json.dumps(trace_obj, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        metadata_overflow_replays = sum(
            1 for r in self._replays if r.get("metadata_overflow")
        )
        summary = {
            "schema": "tokenspeed.cupti_utilization/v1",
            "run_id": self.run_id,
            "rank": self.rank,
            "hardware": asdict(self.hardware),
            "trace": str(out_trace),
            "replays": len(self._replays),
            "metadata_overflow_replays": metadata_overflow_replays,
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
        created: list[Path] = []
        try:
            with out_trace.open("xb") as raw_fp:
                created.append(out_trace)
                if out_trace.suffix == ".gz":
                    with gzip.GzipFile(fileobj=raw_fp, mode="wb") as gz:
                        gz.write(payload)
                else:
                    raw_fp.write(payload)
            if summary_path is not None:
                out_sum = Path(summary_path)
                out_sum.parent.mkdir(parents=True, exist_ok=True)
                with out_sum.open("x", encoding="utf-8") as sum_fp:
                    created.append(out_sum)
                    sum_fp.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        except BaseException:
            for p in created:
                p.unlink(missing_ok=True)
            raise
        self._replays.clear()
        return summary
