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

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "scheduler_test.h"

namespace scheduler_test {

// Some fixtures need the parameter in a base-class initializer. The invoker
// owns the value for the entire test and selects it before construction.
template <class T>
struct Parameter {
    using ParamType = T;
    inline static thread_local const T* current = nullptr;
    static const T& GetParam() { return *current; }
};

template <class Test>
struct Invoke final : Catch::ITestInvoker {
    using Value = typename Test::ParamType;
    explicit Invoke(Value param) : value(std::move(param)) {}
    void invoke() const override {
        Test::current = &value;
        Test instance;
        instance.run();
    }
    Value value;
};

// Every value gets its own filterable, shardable Catch2 test, including the
// named seed ranges. A GENERATE loop would run all ranges on a single worker.
template <class Test, class Values>
bool Register(const char* name, Catch::SourceLineInfo line, const Values& values) {
    for (const auto& [suffix, param] : values) {
        const std::string full_name = std::string(name) + "/" + suffix;
        Catch::AutoReg registration(Catch::Detail::make_unique<Invoke<Test>>(param), line, {}, {full_name});
    }
    return true;
}

template <class T, class Range, class Name>
auto NamedCases(const Range& inputs, Name name) {
    std::vector<std::pair<std::string, T>> cases;
    for (const auto& input : inputs) cases.emplace_back(name(input), input);
    return cases;
}

template <class T, class Range>
auto NumberedCases(const Range& inputs) {
    std::size_t i = 0;
    return NamedCases<T>(inputs, [&](const auto&) { return std::to_string(i++); });
}

}  // namespace scheduler_test

#define PARAMETERIZED_TEST_CASE(Suite, Name, Prefix)                                                                  \
    namespace {                                                                                                       \
    struct Suite##_##Name : scheduler_test::Prepared<Suite> {                                                         \
        void run();                                                                                                   \
    };                                                                                                                \
    const bool registered_##Suite##_##Name =                                                                          \
        scheduler_test::Register<Suite##_##Name>(Prefix "/" #Suite "." #Name, {__FILE__, __LINE__}, k##Suite##Cases); \
    }                                                                                                                 \
    void Suite##_##Name::run()
