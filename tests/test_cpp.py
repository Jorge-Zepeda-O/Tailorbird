"""M3: a C++ node end to end on scripted answers, then really configured, built and tested.

The project, the plan and the answers are made up and written by hand: no model wrote any of the
code that is compiled here.

Tailorbird only creates files, so the project's own build has to find a new one by itself. Its
CMakeLists.txt therefore globs with CONFIGURE_DEPENDS, and is never edited here.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ("cmake", "ctest", "g++")
MISSING = [tool for tool in TOOLS if shutil.which(tool) is None]

PLAN = """
[plan]
schema = 3
title = "Lap timer"

[[node]]
id = "A0"
title = "Clock"
status = "done"
files = ["include/lap/clock.hpp", "src/clock.cpp"]

[[node]]
id = "A1"
title = "Lap counter"
deps = ["A0"]
files = ["include/lap/counter.hpp", "src/counter.cpp", "tests/test_counter.cpp"]
verify = "cmake --build build && ctest --test-dir build"
notes = "Remember the tick of the last lap, and give the ticks since then."
"""

CONFIG = """
monthly_limit_usd = "1.00"
max_timeout_s = 120
[coder]
model = "made-up-model"
max_tokens = 4000
thinking_budget = 0
timeout_s = 90
[summary]
model = "made-up-model"
max_tokens = 800
thinking_budget = 0
timeout_s = 60
[prices.made-up-model]
input_usd_per_mtok = "0.10"
output_usd_per_mtok = "0.50"
max_input_tokens = 100000
as_of = "20261103"
source = "a made-up price list"
"""

CMAKE = """cmake_minimum_required(VERSION 3.16)
project(lap CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_COMPILER g++)
enable_testing()
file(GLOB LAP_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
add_library(lap STATIC ${LAP_SOURCES})
target_include_directories(lap PUBLIC "${CMAKE_SOURCE_DIR}/include")
file(GLOB LAP_TESTS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/test_*.cpp")
foreach(path ${LAP_TESTS})
    get_filename_component(name ${path} NAME_WE)
    add_executable(${name} ${path})
    target_link_libraries(${name} lap)
    add_test(NAME ${name} COMMAND ${name})
endforeach()
"""

CLOCK_HPP = """#pragma once

namespace lap {

/// Counts ticks. Made up.
class Clock {
public:
    void advance(int ticks);
    int now() const { return now_; }

private:
    int now_ = 0;
};

}  // namespace lap
"""
CLOCK_CPP = '#include "lap/clock.hpp"\n\nvoid lap::Clock::advance(int ticks) { now_ += ticks; }\n'
TEST_CLOCK = ('#include "lap/clock.hpp"\n\n'
              "int main() {\n    lap::Clock clock;\n    clock.advance(2);\n    return clock.now() == 2 ? 0 : 1;\n}\n")

COUNTER_HPP = """#pragma once
#include "lap/clock.hpp"

namespace lap {

class Counter {
public:
    explicit Counter(const Clock& clock);
    int lap();

private:
    const Clock& clock_;
    int last_;
};

}  // namespace lap
"""
COUNTER_CPP = """#include "lap/counter.hpp"

namespace lap {

Counter::Counter(const Clock& clock) : clock_(clock), last_(clock.now()) {}

int Counter::lap() {
    const int now = clock_.now();
    const int ticks = now - last_;
    last_ = now;
    return ticks;
}

}  // namespace lap
"""
TEST_COUNTER = """#include "lap/counter.hpp"

int main() {
    lap::Clock clock;
    clock.advance(3);
    lap::Counter counter(clock);
    clock.advance(5);
    if (counter.lap() != 5) return 1;
    clock.advance(2);
    return counter.lap() == 2 ? 0 : 2;
}
"""


def _answer(counter_cpp: str = COUNTER_CPP) -> str:
    files = {"include/lap/counter.hpp": COUNTER_HPP, "src/counter.cpp": counter_cpp,
             "tests/test_counter.cpp": TEST_COUNTER}
    return "".join(f"=== FILE: {path} ===\n{text}=== END FILE ===\n" for path, text in files.items())


class CppNode(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.source = self.home / "source"
        self.out = self.home / "out"
        for rel, text in {"source/CMakeLists.txt": CMAKE, "source/include/lap/clock.hpp": CLOCK_HPP,
                          "source/src/clock.cpp": CLOCK_CPP, "source/tests/test_clock.cpp": TEST_CLOCK,
                          "plan.toml": PLAN, "config.toml": CONFIG, "patterns.txt": "plum ?tree\n"}.items():
            path = self.home / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def _tailorbird(self, *mode: str) -> subprocess.CompletedProcess:
        # AMBIENT: the inherited environment and home folder. Defence: a fresh process with an empty home,
        # and nothing passed on but the path the tools are found on.
        user_home = self.home / "user_home"
        user_home.mkdir(exist_ok=True)
        return subprocess.run(
            [sys.executable, "-m", "tailorbird", "run", str(self.home / "plan.toml"), "A1", "--out", str(self.out),
             "--config", str(self.home / "config.toml"), "--patterns", str(self.home / "patterns.txt"),
             "--source", str(self.source), *mode],
            cwd=ROOT, env={"PATH": os.environ["PATH"], "HOME": str(user_home)},
            capture_output=True, text=True, timeout=60)

    def _draft(self, answer: str) -> Path:
        """Run the node on a scripted answer; the folder the drafted files landed in."""
        answers = self.home / "answers.json"
        answers.write_text(json.dumps([answer, "The counter is drafted."]), encoding="utf-8")
        done = self._tailorbird("--fake", str(answers))
        self.assertEqual(done.returncode, 0, done.stderr)
        (header,) = self.out.rglob("counter.hpp")
        return header.parents[2]

    def _tool(self, *argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(argv, cwd=self.source, capture_output=True, text=True, timeout=120)

    def _build(self) -> subprocess.CompletedProcess:
        return self._tool("cmake", "--build", "build")

    # -- the prompt carries the header whole, and no source body -- #
    def test_prompt(self) -> None:
        done = self._tailorbird("--dry-run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(CLOCK_HPP, done.stdout)
        self.assertNotIn("now_ += ticks", done.stdout)

    # -- a listed word in a header's comment stops the run before any call, and is not repeated -- #
    def test_listed_word_in_a_header_comment(self) -> None:
        header = self.source / "include/lap/clock.hpp"
        header.write_text(CLOCK_HPP.replace("Made up.", "From Plumtree."), encoding="utf-8")
        done = self._tailorbird("--dry-run")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("boundary", done.stderr)
        self.assertNotIn("plumtree", (done.stdout + done.stderr).lower())

    # -- drafted files dropped into an already built project are found, built and tested -- #
    @unittest.skipIf(MISSING, f"not found on this machine: {', '.join(MISSING)}")
    def test_draft_builds_and_passes(self) -> None:
        self.assertEqual(self._tool("cmake", "-S", ".", "-B", "build").returncode, 0)
        self.assertEqual(self._build().returncode, 0)
        shutil.copytree(self._draft(_answer()), self.source, dirs_exist_ok=True)
        built = self._build()
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        tested = self._tool("ctest", "--test-dir", "build")
        self.assertEqual(tested.returncode, 0, tested.stdout)
        # The count matters: ctest is content with a test it never found.
        self.assertIn("100% tests passed, 0 tests failed out of 2", tested.stdout)
        self.assertEqual((self.source / "CMakeLists.txt").read_text(encoding="utf-8"), CMAKE)

    # -- a draft that got the interface wrong does not build, for that reason -- #
    @unittest.skipIf(MISSING, f"not found on this machine: {', '.join(MISSING)}")
    def test_wrong_signature_fails_to_build(self) -> None:
        wrong = COUNTER_CPP.replace("clock_.now()", "clock_.now(1)")
        self.assertNotEqual(wrong, COUNTER_CPP)
        shutil.copytree(self._draft(_answer(wrong)), self.source, dirs_exist_ok=True)
        self.assertEqual(self._tool("cmake", "-S", ".", "-B", "build").returncode, 0)
        built = self._build()
        self.assertNotEqual(built.returncode, 0)
        self.assertRegex(built.stdout + built.stderr, r"counter\.cpp:\d+:\d+: error: .*now")


if __name__ == "__main__":
    unittest.main()
