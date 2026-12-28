"""Run with -I in a compat venv with pytest, matplotlib, scipy, cvxpy, ecos, pyyaml, pandas and tabulate."""

import argparse
from collections import Counter
import csv
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import yaml

PURE = set(
    """
test_joint_acceleration test_joint_velocity test_robust_can_linear test_second_order
test_find_gridpoints test_poly_interpolator test_simple_path test_spline_interpolator
test_const_accel test_spline test_desired_duration_algorithm
""".split()
)
PARITY = {
    "test_retime_basic": "qpoases, hotqpoases, seidel",
    "test_correct_velocity": "hotqpoases, seidel",
    "test_retime_wconic_constraints": "ecos",
    "test_robustness_main": "hotqpoases, seidel in YAML",
}
EXCLUDED = {
    "test_zero_motions": "upstream mark.skip for zero motion",
    "test_basic_conic_can_linear": "upstream mark.skip for unreliable conic comparisons",
    "test_basic_can_linear": "external solver wrapper comparisons",
    "test_ecos_wrapper": "external ECOS and qpOASES wrappers",
    "tune_path": "IPython magic requires notebook execution",
}


def exclusion(file):
    if file.stem in EXCLUDED:
        return EXCLUDED[file.stem]
    if "cpp" in file.parts or file.stem == "test_with_pinocchio":
        return "C++ toppra_int bindings absent"
    if "seidel" in file.parts:
        return "Cython Seidel ABI absent"
    if "rave" in file.stem or file.parent.name == "examples-old":
        return "OpenRAVE absent"
    raise ValueError(f"Unclassified upstream file {file}")


def run(root, *args):
    return subprocess.run(
        [sys.executable, "-I", *args], cwd=root, env=dict(os.environ, MPLBACKEND="Agg")
    ).returncode


def tests(root, file):
    name = file.stem
    note = ""
    select = []
    if name in PARITY:
        note = "ChronoPath parity copy, original requires " + PARITY[name]
        if name == "test_robustness_main":
            suite = file.with_name("problem_suite_1.yaml")
            problems = yaml.safe_load(suite.read_text())
            for problem in problems.values():
                problem["solver_wrapper"] = ["chronopath"]
            suite.write_text(yaml.safe_dump(problems))
            note += f", {sum(len(p['nb_gridpoints']) * len(p['desired_duration']) for p in problems.values())} grid/duration cases"
        else:
            source = file.read_text()
            if name == "test_retime_basic":
                select = ["-k", "not test_toppra_linear_compare"]
                note += (
                    ", 6 cross-solver comparisons deselected (three pairs, two paths)"
                )
            source, count = re.subn(
                r'parametrize\("solver_wrapper", \[.*?\]\)',
                'parametrize("solver_wrapper", ["chronopath"])',
                source,
            )
            if not count:
                raise ValueError(file)
            file.write_text(source)
    xml = root / f"{name}.xml"
    status = run(
        root,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "--tb=short",
        file,
        f"--rootdir={root}",
        "--robust_regex=.*",
        *select,
        f"--junitxml={xml}",
    )
    if name == "test_robustness_main" and not status:
        with file.with_suffix(".py.result").open() as stream:
            actual = Counter(
                (row["name"], int(row["nb_gridpoints"]), float(row["desired_duration"]))
                for row in csv.DictReader(stream)
                if row["status"] == "SUCCESS" and row["solver_wrapper"] == "chronopath"
            )
        expected = Counter(
            (key, size, target)
            for key, problem in problems.items()
            for size in problem["nb_gridpoints"]
            for target in problem["desired_duration"]
        )
        if actual != expected:
            status = 1
            note += ", missing or duplicate robustness results"
    counts = Counter()
    if xml.exists():
        for case in ElementTree.parse(xml).iter("testcase"):
            if case.find("skipped") is not None:
                if name != "test_spline_interpolator" or "rave" not in case.get("name"):
                    status = 1
                counts["skipped"] += 1
                note = case.find("skipped").get("message")
            elif case.find("failure") is not None or case.find("error") is not None:
                counts["failed"] += 1
            else:
                counts["passed"] += 1
    if (status or not counts["passed"]) and not counts["failed"]:
        counts["failed"] += 1
        note += f" pytest exit {status}, incomplete run"
    return counts, note


def example(root, file):
    note = ""
    args = []
    if file.stem in {
        "plot_robust_kinematics",
        "plot_scalar_example",
        "plot_straight_line",
    }:
        robust = file.stem == "plot_robust_kinematics"
        solver = "ecos" if robust else "seidel"
        script = """import runpy, sys
from toppra.exceptions import SolverNotFound
solver = sys.argv.pop(1)
try:
    runpy.run_path(sys.argv.pop(), run_name="__main__")
except SolverNotFound as exc:
    assert solver in str(exc)
else:
    raise AssertionError("external solver silently accepted")
"""
        if run(root, "-c", script, solver, file):
            return Counter(failed=1), f"expected SolverNotFound for {solver}"
        note = f"original raised SolverNotFound for {solver}"
        if robust:
            args = ["-so", "chronopath"]
            note += ", rerun with -so chronopath"
        else:
            file.write_text(
                file.read_text().replace(
                    "solver_wrapper='seidel'", "solver_wrapper='chronopath'"
                )
            )
            note += ", ChronoPath parity copy"
    return Counter(["failed" if run(root, file, *args) else "passed"]), note


def main():
    import toppra

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path, default=Path("upstream"))
    args = parser.parse_args()
    if (
        sys.prefix == sys.base_prefix
        or not sys.flags.isolated
        or not getattr(toppra, "__chronopath_compat__", False)
    ):
        parser.error("use a compat-only virtual environment with python -I")
    try:
        metadata.distribution("toppra")
    except metadata.PackageNotFoundError:
        pass
    else:
        parser.error("remove upstream toppra from this environment")
    rows = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("tests", "examples", "examples-old"):
            shutil.copytree(args.checkout / folder, root / folder)
        files = sorted((root / "tests").rglob("test_*.py"))
        examples = sorted(root.glob("examples*/*.py"))
        if len(files) != 28 or len(examples) != 9:
            parser.error("expected the v0.6.2 inventory")
        for file in files + examples:
            if file.stem in PURE | PARITY.keys():
                counts, note = tests(root, file)
            elif file.parent.name == "examples":
                counts, note = example(root, file)
            else:
                counts, note = Counter(), exclusion(file)
            status = "failed" if counts["failed"] else "passed" if counts else "skipped"
            rows.append(
                dict(
                    file=str(file.relative_to(root)),
                    status=status,
                    passed=counts["passed"],
                    failed=counts["failed"],
                    skipped=counts["skipped"],
                    reason=note,
                )
            )
    summary = {
        kind: dict(Counter(row["status"] for row in group))
        for kind, group in (("tests", rows[:28]), ("examples", rows[28:]))
    }
    table = [
        "File | File status | Cases passed | Failed | Skipped | Notes",
        "---|---|---:|---:|---:|---",
    ]
    table.extend(" | ".join(map(str, row.values())) for row in rows)
    table.extend(
        [
            "",
            "Case counts cover executed files only. Excluded files are counted at file level.",
            "",
        ]
    )
    table.extend(f"{kind} files {counts}" for kind, counts in summary.items())
    args.output.with_suffix(".json").write_text(
        json.dumps(dict(summary=summary, files=rows), indent=2) + "\n"
    )
    args.output.with_suffix(".md").write_text("\n".join(table) + "\n")
    return int(any(row["failed"] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
