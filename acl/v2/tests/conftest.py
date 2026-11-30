"""Lets `pytest acl/v2/tests -q` run the test files. They are scripts (checks at module level, some end in sys.exit), so importing them, as pytest does by
default, stops pytest or finds no test. Here each script is one test: run by itself from the repository root, on the CPU, and it passes if its exit code is 0."""
import os, pathlib, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]


class Script(pytest.File):
    def collect(self):
        yield Run.from_parent(self, name="script")


class Failed(Exception):
    pass


class Run(pytest.Item):
    def runtest(self):
        r = subprocess.run([sys.executable, str(self.path)], cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
        if r.returncode:
            raise Failed(f"exit code {r.returncode}\n" + (r.stdout + r.stderr)[-3000:])

    def repr_failure(self, excinfo, style=None):
        return str(excinfo.value) if isinstance(excinfo.value, Failed) else super().repr_failure(excinfo)

    def reportinfo(self):
        return self.path, 0, self.path.name


def pytest_pycollect_makemodule(module_path, parent):
    return Script.from_parent(parent, path=module_path)
