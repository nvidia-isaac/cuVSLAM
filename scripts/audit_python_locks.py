#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA software released under the NVIDIA Community License is intended to be used to enable
# the further development of AI and robotics technologies. Such software has been designed, tested,
# and optimized for use with NVIDIA hardware, and this License grants permission to use the software
# solely with such hardware.
# Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
# modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
# outputs generated using the software or derivative works thereof. Any code contributions that you
# share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
# in future releases without notice or attribution.
# By using, reproducing, modifying, distributing, performing, or displaying any portion or element
# of the software or derivative works thereof, you agree to be bound by this License.

"""Audit every package pinned in the repository's uv.lock files against PyPI's vulnerability data.

Fails when a locked package has a vulnerability with a fixed release: relocking, or raising the minimum version in
pyproject.toml, resolves it. Also fails when a lock is out of date or invalid, and when pip-audit cannot look up a
package. Vulnerabilities without a fixed release are listed but do not fail, since nothing in this repository can
resolve them until upstream releases one. Needs uv and pip-audit on PATH, and network access.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _locked_projects() -> list[Path]:
    files = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "*uv.lock"], check=True, text=True, capture_output=True
    ).stdout.split()
    return sorted((REPO / name).parent for name in files)


class AuditError(Exception):
    """A lock that could not be audited; the message says why and how to fix it."""


def _audit(project: Path) -> list[dict]:
    """The vulnerabilities pip-audit reports for the packages pinned in project/uv.lock."""
    where = project.relative_to(REPO)
    export = subprocess.run(
        ["uv", "export", "--locked", "--all-extras", "--no-emit-project", "--format", "requirements-txt",
         "--project", str(project)],
        text=True, capture_output=True,
    )
    if export.returncode != 0:
        raise AuditError(f"uv cannot export it, the lock is out of date or invalid:\n{export.stderr.strip()}\n"
                         f"Fix: run `uv lock` in {where}.")
    requirements = export.stdout
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        file.write(requirements)
        file.flush()
        # pip-audit exits 1 when it finds vulnerabilities, so the JSON report decides, not the exit code.
        result = subprocess.run(
            ["pip-audit", "--no-deps", "--disable-pip", "--progress-spinner", "off", "--format", "json",
             "--requirement", file.name],
            text=True, capture_output=True,
        )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise AuditError(f"pip-audit failed:\n{result.stderr.strip()}") from None
    skipped = [f"{dep['name']} {dep.get('version', '')}: {dep['skip_reason']}"
               for dep in report["dependencies"] if dep.get("skip_reason")]
    if skipped:
        raise AuditError("pip-audit could not look up " + "; ".join(skipped))
    return [
        {"package": dep["name"], "version": dep["version"], **vuln}
        for dep in report["dependencies"]
        for vuln in dep.get("vulns", [])
    ]


def main() -> int:
    missing = [tool for tool in ("uv", "pip-audit") if shutil.which(tool) is None]
    if missing:
        raise SystemExit(f"{' and '.join(missing)} not found on PATH. Fix: `pip install uv pip-audit`.")
    failed = False
    for project in _locked_projects():
        where = project.relative_to(REPO)
        try:
            vulns = _audit(project)
        except AuditError as error:
            failed = True
            print(f"{where}/uv.lock: {error}")
            continue
        packages: dict[tuple[str, str], dict[str, set[str]]] = {}
        for vuln in vulns:
            package = packages.setdefault((vuln["package"], vuln["version"]), {"fixed": set(), "unfixed": set(),
                                                                              "fix_versions": set()})
            package["fixed" if vuln["fix_versions"] else "unfixed"].add(vuln["id"])
            package["fix_versions"].update(vuln["fix_versions"])
        if not packages:
            print(f"{where}/uv.lock: no known vulnerabilities")
        for (name, version), found in sorted(packages.items()):
            if found["fixed"]:
                failed = True
                print(f"{where}/uv.lock: {name} {version} has {len(found['fixed'])} vulnerabilities fixed in "
                      f"{', '.join(sorted(found['fix_versions']))} ({', '.join(sorted(found['fixed']))}). Fix: run "
                      f"`uv lock --upgrade-package {name}` in {where}, or raise its minimum in pyproject.toml.")
            if found["unfixed"]:
                print(f"{where}/uv.lock: {name} {version} has {len(found['unfixed'])} vulnerabilities without a fixed "
                      f"release ({', '.join(sorted(found['unfixed']))}); not failing.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
