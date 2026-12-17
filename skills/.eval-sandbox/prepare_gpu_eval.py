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

"""Stage any cuVSLAM skill with shared GPU templates and optional EuRoC input.

Usage: python3 prepare_gpu_eval.py --skill cuvslam-onboard|cuvslam-trajectory|cuvslam-troubleshoot
    --repo PATH --output NEW_PATH --runtime-python /opt/cuvslam-runtime/bin/python
    --claude-template DEPLOYED_TEMPLATE [--codex-template DEPLOYED_TEMPLATE]
    [--dataset EUROC_PATH --frames 200 --start-frame 0] [--wheel PATH]
Arguments: input paths are read-only; output must not exist. Template arguments name
    templates already registered by the platform operator; this tool does not register them.
Output: a standalone skill snapshot, shared GPU config, product helpers and runtime manifest;
    optional real stereo fixtures and an image build context when --wheel is supplied.
Exit codes: 0 success, 1 input/filesystem failure, 2 invalid CLI arguments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import shlex

SKILLS_ROOT = Path(__file__).resolve().parent.parent
SKILL_NAMES = ("cuvslam-onboard", "cuvslam-trajectory", "cuvslam-troubleshoot")


def camera_rows(path: Path) -> tuple[bytes, dict[int, bytes]]:
    lines = path.read_bytes().splitlines(keepends=True)
    header = b""
    rows = {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith(b"#"):
            header += line
            continue
        fields = next(csv.reader([line.decode("utf-8")]))
        timestamp = int(fields[0])
        if len(fields) != 2 or Path(fields[1]).name != fields[1] or fields[1] in (".", ".."):
            raise ValueError(f"invalid camera CSV row in {path}")
        if timestamp in rows:
            raise ValueError(f"duplicate camera timestamp in {path}: {timestamp}")
        rows[timestamp] = line
    return header, rows


def stage(dataset: Path | None, repo: Path, output: Path, *, skill: str,
          runtime_python: str, templates: dict[str, str], frames: int = 200, start_frame: int = 0,
          sequence_name: str = "EuRoC recording", wheel: Path | None = None) -> dict:
    repo, output = (p.expanduser().resolve() for p in (repo, output))
    if dataset is not None:
        dataset = dataset.expanduser().resolve()
        if (dataset / "mav0").is_dir():
            dataset /= "mav0"
    if skill not in SKILL_NAMES:
        raise ValueError(f"unsupported skill: {skill}")
    if frames < 2 or start_frame < 0:
        raise ValueError("frames must be at least 2 and start-frame must be nonnegative")
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if not (repo / "VERSION").is_file() or not (repo / "tools/python_tools").is_dir():
        raise ValueError("repo must contain VERSION and tools/python_tools")
    source_skill = SKILLS_ROOT / skill
    if (output.is_relative_to(SKILLS_ROOT) or output.is_relative_to(repo)
            or (dataset is not None and output.is_relative_to(dataset))):
        raise ValueError("stage outside the source skills, product checkout, and dataset")
    if (not templates or any(agent not in ("claude-code", "codex") or not name.strip()
                             for agent, name in templates.items()) or not runtime_python.startswith("/")):
        raise ValueError("registered per-agent templates and an absolute runtime Python path are required")
    if dataset is not None:
        streams = [camera_rows(dataset / cam / "data.csv") for cam in ("cam0", "cam1")]
        timestamps = sorted(set(streams[0][1]) & set(streams[1][1]))
        selected = timestamps[start_frame:start_frame + frames]
        if len(selected) != frames:
            raise ValueError(f"requested {frames} synchronized frames at offset {start_frame}; found {len(selected)}")
        # Validate the complete source selection before creating output.
        for cam, (_, rows) in zip(("cam0", "cam1"), streams):
            if not (dataset / cam / "sensor.yaml").is_file():
                raise ValueError(f"missing {cam}/sensor.yaml")
            for timestamp in selected:
                name = next(csv.reader([rows[timestamp].decode()]))[1]
                if not (dataset / cam / "data" / name).is_file():
                    raise ValueError(f"missing camera image: {cam}/{name}")
    if wheel is not None and (not wheel.is_file() or wheel.suffix != ".whl"):
        raise ValueError("wheel must be an existing released cuVSLAM .whl")

    shutil.copytree(source_skill, output, ignore=shutil.ignore_patterns(
        "evals", "tests", "__pycache__", "*.pyc", "BENCHMARK.md", "skill-card.md", "skill.oms.sig"))
    eval_dir = output / "evals"
    files = eval_dir / "files"
    files.mkdir(parents=True)
    if (source_skill / "evals/files").is_dir():
        shutil.copytree(source_skill / "evals/files", files, dirs_exist_ok=True)
    manifest = {}
    if dataset is not None:
        fixture = files / "euroc-gpu"
        for cam, (header, rows) in zip(("cam0", "cam1"), streams):
            dest = fixture / "mav0" / cam
            (dest / "data").mkdir(parents=True)
            (dest / "data.csv").write_bytes(header + b"".join(rows[t] for t in selected))
            for name in ("sensor.yaml", "sensor_recalibrated.yaml"):
                if (dataset / cam / name).is_file():
                    shutil.copyfile(dataset / cam / name, dest / name)
            for timestamp in selected:
                name = next(csv.reader([rows[timestamp].decode()]))[1]
                shutil.copyfile(dataset / cam / "data" / name, dest / "data" / name)
        hashes = {str(p.relative_to(fixture)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(fixture.rglob("*")) if p.is_file()}
        manifest = dict(sequence=sequence_name, frames=frames, mode="multicamera", start_frame=start_frame,
                        first_timestamp_ns=selected[0], last_timestamp_ns=selected[-1],
                        duration_seconds=(selected[-1] - selected[0]) / 1e9,
                        calibration="original EuRoC files; no synthetic poses or ground truth included", sha256=hashes)
        (fixture / "fixture-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Share product examples and Python tools, never the evaluated skill itself
    # in the baseline's product checkout. This is not a native build source tree.
    checkout = files / "cuvslam-repo"
    checkout.mkdir()
    (checkout / "tools").mkdir()
    shutil.copyfile(repo / "VERSION", checkout / "VERSION")
    shutil.copytree(repo / "examples", checkout / "examples",
                    ignore=shutil.ignore_patterns("dataset", "build", ".venv*", "__pycache__", "*.pyc", "SKILL.md"))
    shutil.copytree(repo / "tools/python_tools", checkout / "tools/python_tools",
                    ignore=shutil.ignore_patterns(".venv*", "build", "dist", "__pycache__", "*.pyc", "*.egg-info"))
    runtime = dict(python=runtime_python, product_version=(repo / "VERSION").read_text().strip())
    if wheel is not None:
        runtime["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        runtime["wheel_filename"] = wheel.name
        wheels = eval_dir / ".reference/image/wheels"
        wheels.mkdir(parents=True)
        shutil.copyfile(wheel, wheels / wheel.name)
        shutil.copyfile(Path(__file__).with_name("Dockerfile.cuvslam-gpu-image"), eval_dir / ".reference/image/Dockerfile")
    (files / "gpu-runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    cases = json.loads((source_skill / "evals/evals.json").read_text())
    if skill == "cuvslam-trajectory" and dataset is not None:
        gpu_cases = json.loads((SKILLS_ROOT / skill / "evals/.reference/euroc-gpu.json").read_text())
        cases["evals"].extend(gpu_cases["evals"])
    (eval_dir / "evals.json").write_text(json.dumps(cases, indent=2) + "\n")
    # JSON scalar syntax is valid YAML and safely quotes caller-supplied paths/names.
    setup = ["nvidia-smi -L", shlex.join([
        runtime_python, "-c",
        "import cuvslam, cuvslam_tools, numpy, PIL, yaml, scipy; print(cuvslam.get_version())",
    ])]
    config = ("schema_version: 1\nharbor:\n  task_source: evals_json\n  n_attempts: 1\n"
              "  n_concurrent: 1\n  max_agents: 1\n  timeout_multiplier: 6\n"
              "  sandbox:\n    templates:\n")
    config += "".join("      " + agent + ": " + json.dumps(name) + "\n"
                      for agent, name in sorted(templates.items()))
    config += "  pre_agent_setup:\n"
    config += "".join("    - " + json.dumps(command) + "\n" for command in setup)
    (eval_dir / "config.yml").write_text(config)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=SKILL_NAMES, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--runtime-python", required=True)
    parser.add_argument("--claude-template")
    parser.add_argument("--codex-template")
    parser.add_argument("--sequence-name", default="EuRoC recording")
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    try:
        templates = {agent: name for agent, name in (
            ("claude-code", args.claude_template), ("codex", args.codex_template)) if name}
        manifest = stage(args.dataset, args.repo, args.output, skill=args.skill, frames=args.frames,
                         start_frame=args.start_frame, runtime_python=args.runtime_python,
                         templates=templates, sequence_name=args.sequence_name, wheel=args.wheel)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GPU eval staging failed: {exc}\n")
    print(json.dumps({"output": str(args.output.resolve()), "skill": args.skill, "frames": manifest.get("frames"),
                      "duration_seconds": manifest.get("duration_seconds")}, indent=2))


if __name__ == "__main__":
    main()
