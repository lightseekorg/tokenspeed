// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "futuretensor/loader/data_type.h"
#include "futuretensor/python/bindings.h"

namespace nb = nanobind;

namespace futuretensor {

namespace {

std::span<const std::uint8_t> Bytes(const nb::bytes& bytes) {
  return {reinterpret_cast<const std::uint8_t*>(bytes.c_str()), bytes.size()};  // NOLINT
}

nb::bytes ToBytes(const std::vector<std::uint8_t>& bytes) {
  return nb::bytes{reinterpret_cast<const char*>(bytes.data()), bytes.size()};  // NOLINT
}

std::unique_ptr<TensorIndex> MakeTensorIndex(
    std::vector<std::string> paths, const std::vector<std::tuple<std::string, std::int64_t, std::int64_t>>& row_ranges,
    std::size_t row_range_part_size, const std::vector<std::string>& supported_data_types) {
  std::vector<RowRange> rows;
  std::ranges::transform(row_ranges, std::back_inserter(rows),
                         [](const auto& row) { return std::make_from_tuple<RowRange>(row); });
  const DataTypeSet supported = Unwrap(Core([&] { return SupportedDataTypes(supported_data_types); }));
  Result<TensorIndex> index = [&] {
    const nb::gil_scoped_release release;
    return Core([&] { return ReadTensorIndex(std::move(paths), rows, row_range_part_size, supported); });
  }();
  return std::make_unique<TensorIndex>(Unwrap(std::move(index)));
}

std::unique_ptr<IndexedLoadPlan> MakeIndexedLoadPlan(const TensorIndex& index, const nb::bytes& selections,
                                                     int world_size) {
  if (world_size <= 0 || selections.size() != static_cast<std::size_t>(world_size) * index.parts.size()) {
    Raise(InvalidArgument("Invalid selections size={}, expected {} bytes per rank with world_size={}",
                          selections.size(), index.parts.size(), world_size));
  }
  return std::make_unique<IndexedLoadPlan>(&index,
                                           Core([&] { return MakeLoadPlan(index, Bytes(selections), world_size); }));
}

}  // namespace

// Byte offsets cover only the requested rows. Strides are in elements.
nb::list PartsOfEntry(const IndexedLoadPlan& plan, std::size_t entry_index) {
  if (entry_index >= plan.plan.entries.size()) {
    Raise(InvalidArgument("Invalid entry_index={}, must be below {}", entry_index, plan.plan.entries.size()));
  }
  nb::list parts;
  for (std::size_t part_index = plan.plan.first_parts[entry_index]; part_index < plan.plan.first_parts[entry_index + 1];
       ++part_index) {
    const std::size_t tensor_index = plan.index->parts[part_index].tensor_index;
    const IndexedTensor& tensor = plan.index->tensors[tensor_index];
    const PartView view = ViewOfPart(*plan.index, plan.plan.entries[entry_index], part_index);
    nb::object shape = nb::steal(PyTuple_New(static_cast<Py_ssize_t>(tensor.shape.size())));
    nb::object strides = nb::steal(PyTuple_New(static_cast<Py_ssize_t>(tensor.shape.size())));
    std::size_t stride = 1;
    for (std::size_t dimension = tensor.shape.size(); dimension-- > 0;) {
      const std::size_t extent = dimension == 0 && tensor.taken_rows ? view.row_count : tensor.shape[dimension];
      PyTuple_SetItem(shape.ptr(), static_cast<Py_ssize_t>(dimension), PyLong_FromSize_t(extent));
      PyTuple_SetItem(strides.ptr(), static_cast<Py_ssize_t>(dimension), PyLong_FromSize_t(stride));
      // Match PyTorch strides for empty dimensions.
      stride *= std::max<std::size_t>(extent, 1);
    }
    parts.append(
        nb::make_tuple(tensor_index, view.first_row, view.begin, view.end, std::move(shape), std::move(strides)));
  }
  return parts;
}

void RegisterIndexedLoadPlan(nb::module_& module) {
  nb::class_<TensorIndex>(module, "TensorIndex")
      .def(nb::new_(&MakeTensorIndex), nb::arg("paths"), nb::arg("row_ranges"), nb::arg("row_range_part_size"),
           nb::arg("supported_data_types"))
      .def("names",
           [](const TensorIndex& index) {
             nb::list names;
             for (const IndexedTensor& tensor : index.tensors) {
               names.append(nb::str(tensor.name.data(), tensor.name.size()));
             }
             return names;
           })
      .def("data_types",
           [](const TensorIndex& index) {
             std::vector<nb::str> type_names;
             for (std::size_t type = 0; type < kDataTypeCount; ++type) {
               const std::string_view name = DataTypeName(static_cast<DataType>(type));
               type_names.emplace_back(name.data(), name.size());
             }
             nb::list data_types;
             for (const IndexedTensor& tensor : index.tensors) {
               data_types.append(type_names[std::to_underlying(tensor.data_type)]);
             }
             return data_types;
           })
      .def("shape",
           [](const TensorIndex& index, std::size_t tensor_index) { return index.tensors.at(tensor_index).shape; })
      .def_prop_ro("fingerprint",
                   [](const TensorIndex& index) {
                     const auto& words = index.fingerprint.Words();
                     return nb::make_tuple(static_cast<std::int64_t>(words[0]), static_cast<std::int64_t>(words[1]));
                   })
      .def(
          "select",
          [](const TensorIndex& index, const std::optional<nb::bytes>& matching) {
            if (matching && matching->size() != index.tensors.size()) {
              Raise(InvalidArgument("Invalid matching size={}, expected={}", matching->size(), index.tensors.size()));
            }
            return ToBytes(Core(
                [&] { return SelectParts(index, matching ? Bytes(*matching) : std::span<const std::uint8_t>{}); }));
          },
          nb::arg("matching").none())
      .def("selected_size", [](const TensorIndex& index, const nb::bytes& selection) {
        if (selection.size() != index.parts.size()) {
          Raise(InvalidArgument("Invalid selection size={}, expected={}", selection.size(), index.parts.size()));
        }
        return Core([&] { return SelectedSize(index, Bytes(selection)); });
      });

  nb::class_<IndexedLoadPlan>(module, "LoadPlan")
      .def(nb::new_(&MakeIndexedLoadPlan), nb::keep_alive<0, 1>(), nb::arg("index"), nb::arg("selections"),
           nb::arg("world_size"))
      .def_prop_ro("needs_transfers", [](const IndexedLoadPlan& plan) { return NeedsTransfers(plan.plan.entries); })
      .def("coalesce_entries",
           [](IndexedLoadPlan& plan, std::size_t max_entry_size) {
             if (plan.plan.entries.size() != plan.index->parts.size()) {
               Raise(FailedPrecondition("Plan is already coalesced"));
             }
             plan.plan = Core([&] { return CoalesceEntries(*plan.index, plan.plan, max_entry_size); });
           })
      .def(
          "targeted_sizes", [](const IndexedLoadPlan& plan) { return plan.plan.TargetedSizes(); },
          "Bytes of each entry some rank takes that has any")
      .def(
          "largest_span",
          [](const IndexedLoadPlan& plan, std::size_t page_size) {
            return Core([&] { return plan.plan.LargestSpan(page_size); });
          },
          "The most bytes from the beginning of the first page of an entry some rank takes to its end")
      .def("staging_bytes_up_to",
           [](const IndexedLoadPlan& plan, std::size_t limit) {
             return Core([&] { return plan.plan.StagingBytesUpTo(limit); });
           })
      .def_prop_ro("largest_targeted_size",
                   [](const IndexedLoadPlan& plan) { return Core([&] { return plan.plan.LargestTargetedSize(); }); });
}

}  // namespace futuretensor
