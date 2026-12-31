// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/device_affinity.h"

#include <pthread.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

#include "futuretensor/gpu/cuda.h"

namespace futuretensor {

namespace {

std::optional<cpu_set_t> DeviceLocalCpus(int device) {
  char bus_id[32] = {};
  // Runtimes that do not report a PCI bus id leave the caller's affinity as it is.
  if (cuda::GetApi().device_get_pci_bus_id(bus_id, sizeof(bus_id), device) != cuda::kSuccess) {
    return std::nullopt;
  }
  std::string pci_address{bus_id};
  std::ranges::transform(pci_address, pci_address.begin(),
                         [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
  std::ifstream cpu_list{"/sys/bus/pci/devices/" + pci_address + "/local_cpulist"};
  return ParseCpuList(cpu_list);
}

}  // namespace

std::optional<cpu_set_t> ParseCpuList(std::istream& cpu_list) {
  cpu_set_t cpus;
  CPU_ZERO(&cpus);
  int first = 0;
  while (cpu_list >> first) {
    int last = first;
    if (cpu_list.peek() == '-') {
      cpu_list.ignore();
      cpu_list >> last;
    }
    for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
      CPU_SET(cpu, &cpus);
    }
    cpu_list.ignore();
  }
  return CPU_COUNT(&cpus) != 0 ? std::optional{cpus} : std::nullopt;
}

std::optional<cpu_set_t> NarrowAffinity(const cpu_set_t& local, const cpu_set_t& allowed) {
  cpu_set_t narrowed;
  CPU_AND(&narrowed, &local, &allowed);
  return CPU_COUNT(&narrowed) != 0 ? std::optional{narrowed} : std::nullopt;
}

ScopedDeviceAffinity::ScopedDeviceAffinity(int device) {
  const auto local = DeviceLocalCpus(device);
  if (!local || pthread_getaffinity_np(pthread_self(), sizeof(previous_affinity_), &previous_affinity_) != 0) {
    return;
  }
  if (const auto narrowed = NarrowAffinity(*local, previous_affinity_)) {
    narrowed_ = pthread_setaffinity_np(pthread_self(), sizeof(*narrowed), &*narrowed) == 0;
  }
}

ScopedDeviceAffinity::~ScopedDeviceAffinity() {
  if (narrowed_) {
    pthread_setaffinity_np(pthread_self(), sizeof(previous_affinity_), &previous_affinity_);
  }
}

}  // namespace futuretensor
