// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/device_affinity.h"

#include <sstream>

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("DeviceAffinityTest.KeepsOnlyAllowedCpusInTheDeviceList") {
  std::istringstream list{"0-3,6,8-11\n"};
  const auto local = ParseCpuList(list);
  CATCH_REQUIRE(local.has_value());

  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  CPU_SET(4, &allowed);
  CATCH_CHECK_FALSE(NarrowAffinity(*local, allowed).has_value());

  CPU_SET(3, &allowed);
  CPU_SET(6, &allowed);
  CPU_SET(9, &allowed);
  const auto narrowed = NarrowAffinity(*local, allowed);
  CATCH_REQUIRE(narrowed.has_value());
  CATCH_CHECK(CPU_COUNT(&*narrowed) == 3);
  CATCH_CHECK(CPU_ISSET(3, &*narrowed));
  CATCH_CHECK(CPU_ISSET(6, &*narrowed));
  CATCH_CHECK(CPU_ISSET(9, &*narrowed));
}

CATCH_TEST_CASE("DeviceAffinityTest.EmptyCpuListLeavesAffinityAlone") {
  std::istringstream list;
  CATCH_CHECK_FALSE(ParseCpuList(list).has_value());
}

}  // namespace futuretensor::test
