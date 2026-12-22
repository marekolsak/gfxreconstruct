// SPDX-License-Identifier: MIT
#include <catch2/catch.hpp>
#include "util/argument_parser.h"

TEST_CASE("Repeated arguments preserve command line order and the last-value API", "[argument_parser]")
{
    const char*                    args[] = { "tool", "--counter", "Wave Cycles", "-c", "Waves", "capture.gfxr" };
    gfxrecon::util::ArgumentParser parser(6, args, "", "-c|--counter,--other");
    CHECK_FALSE(parser.IsInvalid());
    CHECK(parser.GetArgumentValues("--counter") == std::vector<std::string>{ "Wave Cycles", "Waves" });
    CHECK(parser.GetArgumentValue("-c") == "Waves");
    CHECK(parser.GetArgumentValues("--other").empty());
    CHECK(parser.GetArgumentValues("--unknown").empty());
    CHECK(parser.GetPositionalArguments() == std::vector<std::string>{ "capture.gfxr" });
    parser.SetArgumentValue("--counter", "Busy");
    CHECK(parser.GetArgumentValues("-c") == std::vector<std::string>{ "Wave Cycles", "Busy" });
}

TEST_CASE("Interleaved options accept inline and separate values", "[argument_parser]")
{
    const char*                    args[] = { "tool",
                                              "--add-perf-counter-ratio=wave_cycles/waves",
                                              "--add-perf-counter",
                                              "Waves",
                                              "--add-perf-counter-ratio",
                                              "A:Delta/B:Delta",
                                              "capture.gfxr" };
    gfxrecon::util::ArgumentParser parser(7, args, "", "--add-perf-counter-ratio,--add-perf-counter");
    CHECK_FALSE(parser.IsInvalid());
    std::vector<std::string> options;
    parser.ForEachArgument([&](const auto& name, const auto& value) { options.push_back(name + "=" + value); });
    CHECK(options == std::vector<std::string>{ "--add-perf-counter-ratio=wave_cycles/waves",
                                               "--add-perf-counter=Waves",
                                               "--add-perf-counter-ratio=A:Delta/B:Delta" });
    CHECK(parser.GetPositionalArguments() == std::vector<std::string>{ "capture.gfxr" });
}
