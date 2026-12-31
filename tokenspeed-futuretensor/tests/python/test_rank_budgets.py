"""Resource sharing across ranks, hosts and cgroups."""

from dataclasses import replace
import math

import pytest

from futuretensor._runtime import budget_plan as resources
from futuretensor._runtime import cgroup_limits as cgroup
from futuretensor._runtime.budget_plan import RankReport
from futuretensor._runtime.budget_plan import ResourceBudget
from futuretensor._runtime.budget_plan import Scope

HOST, OTHER_HOST, MASK, OTHER_MASK, CGROUP, OTHER_CGROUP = range(1, 7)


def reporting(*scopes, host=HOST, cpus=16, memory=1000, **changes):
    """The report of a rank that is in the host and the other given scopes."""
    return replace(RankReport((Scope(host, cpus, memory), *scopes), 1000, 1.0), **changes)


ALONE = reporting()


@pytest.mark.parametrize("ranks, shares", [
    ([reporting(Scope(MASK, cpus=6), memory=800),
      reporting(Scope(MASK, cpus=6), memory=601)], [(3, 400), (3, 300)]),
    ([reporting(Scope(CGROUP, cpus=5, memory=700))] * 2, [(2, 350)] * 2),
    ([
        reporting(Scope(MASK, cpus=6), Scope(CGROUP, cpus=5, memory=400)),
        reporting(Scope(OTHER_MASK, cpus=6), Scope(OTHER_CGROUP, cpus=4, memory=700))
    ], [(5, 400), (4, 500)]),
    ([reporting(Scope(MASK, cpus=7), memory=901),
      reporting(Scope(OTHER_MASK, cpus=3), host=OTHER_HOST, memory=400)], [(7, 901), (3, 400)]),
    ([reporting(Scope(MASK, cpus=1), memory=1)] * 2, [(1, 0)] * 2),
    ([reporting(Scope(MASK, cpus=0), memory=0)], [(1, 0)]),
    ([ALONE, ALONE, ALONE, reporting(host=OTHER_HOST)], [(5, 333)] * 3 + [(16, 1000)]),
])
def test_each_limit_is_divided_among_the_ranks_that_share_it(ranks, shares):
    assert resources.divide_scopes(ranks) == shares


@pytest.fixture(name="negotiate")
def negotiate_fixture(monkeypatch):
    """Negotiates as the first of the given ranks, with a group that reports the rest."""

    def negotiate(*ranks):
        monkeypatch.setattr(resources, "inspect_rank", lambda device, **reported: ranks[0])
        monkeypatch.setattr(resources.dist, "all_reduce", lambda *args, **kwargs: None)
        monkeypatch.setattr(resources, "collect_records", lambda record, group, device: [rank.pack() for rank in ranks])
        return resources.settle_resources(object(), device="cpu", memory_fraction=1.0)

    return negotiate


@pytest.mark.parametrize("ranks, budget", [
    ([reporting(Scope(MASK, cpus=4)), reporting(memory=400)], ResourceBudget(4, 200, 1000, 2)),
    ([reporting(memory_fraction=0.5),
      reporting(memory=20, gpu_available=400, memory_fraction=0.5)], ResourceBudget(8, 5, 200, 2)),
    ([ALONE, ALONE, ALONE, reporting(host=OTHER_HOST)], ResourceBudget(5, 333, 1000, 3)),
    ([reporting(in_memory_files=True)] * 2, ResourceBudget(8, 500, 1000, 2, in_memory_files=True)),
    ([reporting(in_memory_files=True), ALONE], ResourceBudget(8, 500, 1000, 2, in_memory_files=False)),
])
def test_group_budget_is_the_smallest_share(negotiate, ranks, budget):
    assert negotiate(*ranks) == budget


@pytest.mark.parametrize("other_rank, error, reason", [
    (reporting(memory_fraction=0.5), ValueError, "free_memory_fraction must be identical on every rank"),
    *((reporting(memory_fraction=fraction), ValueError, r"free_memory_fraction must be in \(0, 1\] on every rank")
      for fraction in (0.0, -0.1, 1.1, math.nan, math.inf)),
    (reporting(gpu_available=-1), RuntimeError, "Fail to query device memory on at least one rank"),
    (reporting(open_failed=True), RuntimeError, "Fail to open on rank=1, see the error of that rank"),
])
def test_what_another_rank_reports_can_fail_the_open(negotiate, other_rank, error, reason):
    with pytest.raises(error, match=reason):
        negotiate(ALONE, other_rank)


def test_report_survives_the_exchange():
    for report in (reporting(Scope(-(1 << 63), cpus=3),
                             Scope(CGROUP, memory=0),
                             Scope(OTHER_CGROUP, cpus=2),
                             memory=1 << 40,
                             memory_fraction=0.1,
                             in_memory_files=True), reporting(open_failed=True, gpu_available=-1)):
        padded = report.pack() + b"\0" * 24
        assert RankReport.unpack(padded) == report


@pytest.mark.parametrize("cgroup_limits, share", [
    ((((3, 44),), ((400, 45),)), (3, 400)),
    ((((16, 44),), ((900, 44),)), (8, 500)),
    (((), ()), (8, 500)),
    ((((3, 44),), ()), (3, 500)),
    (ValueError("no v2"), (8, 500)),
    (OSError("no access"), (8, 500)),
])
def test_rank_reports_the_machine_and_its_cgroup(monkeypatch, cgroup_limits, share):

    def query_limits():
        if isinstance(cgroup_limits, Exception):
            raise cgroup_limits
        return cgroup_limits

    asked = []
    monkeypatch.setattr(cgroup, "query_limits", query_limits)
    monkeypatch.setattr(resources, "current_boot_uuid", lambda: "host")
    monkeypatch.setattr(resources, "_available_host_memory", lambda: 500)
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setattr(resources.torch.cuda, "mem_get_info", lambda device: asked.append(device) or (1000, 2000))
    report = resources.inspect_rank("cuda:1", memory_fraction=0.25)
    assert asked == ["cuda:1"]
    assert (report.gpu_available, report.memory_fraction) == (1000, 0.25)
    assert resources.divide_scopes([report]) == [share]


def test_the_same_cgroup_inode_on_two_hosts_is_two_scopes(monkeypatch):
    reports = []
    monkeypatch.setattr(cgroup, "query_limits", lambda: (((3, 44),), ((400, 44),)))
    monkeypatch.setattr(resources.torch.cuda, "mem_get_info", lambda device: (1000, 2000))
    for host in ("a", "a", "b"):
        monkeypatch.setattr(resources, "current_boot_uuid", lambda host=host: host)
        reports.append(resources.inspect_rank("cuda:0", memory_fraction=0.5))
    keys = [{scope.key for scope in report.scopes} for report in reports]
    assert keys[0] == keys[1] and keys[0].isdisjoint(keys[2]) and len(keys[0]) == 4
