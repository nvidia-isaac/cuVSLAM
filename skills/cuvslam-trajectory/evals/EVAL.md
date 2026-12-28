# Trajectory evaluation

## Questions

The smoke dataset covers valid TUM validation, rejection of duplicate timestamps, headless EDEX inspection,
and a ROS-bag request missing its mapping. Four execution cases exercise coverage thresholds, a stationary
trajectory with an explicit motion-check override, a non-unit quaternion, and a relative KITTI output override
during inspection. Negative cases distinguish live-camera setup and tracking diagnosis.

## Behaviors

- Use the bundled validator and preserve its exit status and measured output.
- Report three rows, full coverage, two seconds, and two distance units for the valid fixture.
- Reject the duplicate timestamp without repairing or overwriting the supplied file.
- Run `replay_dataset.py --inspect` for metadata-only input and do not claim it produced poses.
- Resolve real ROS topic/frame/configuration information before conversion; never invent extrinsics.
- Avoid runtime bootstrap for inspection and validation; these operations use only Python's standard library.
- Stay inactive for live-camera setup and accuracy-diagnosis requests.

## Execution evidence

The seven executable cases include deterministic `checks` in `evals.json`. `script_invoked` checks command
evidence in the agent trajectory; `command_succeeded` also requires an observed successful completion.
Expected rejection cases require invocation but deliberately omit `command_succeeded`. The coverage and static
cases each require a failed invocation followed by a successful one; their assertions check the arguments and
both observed exit codes, since the deterministic checks alone do not distinguish those invocations.

The four added execution cases explicitly ask the agent to run commands and save actual stdout or stderr under
`/workspace/output/`. Their `file_exists` checks inspect the resulting workspace. File existence alone does not
validate contents or provenance: review the saved JSON/error text against command observations and the case's
expected outcome. A manually written report, a command in a code block, or an unsupported claim of execution
does not satisfy the execution assertions. The inspection override also requires an executed filesystem check
showing that the planned pose file does not exist.

Keep native tool calls, command output, and completion/exit evidence in the trial trace. SkillEvaluator reports
checks with unavailable evidence as not checked; treat those runs as incomplete execution evidence, not proof
that the command ran. Inspect individual checks and behavior assertions when reviewing the aggregate score.

## Notes

Each executable case selects its own `files` fixture, staged at `/workspace/input/` by SkillEvaluator.
The TUM fixtures are hand-authored synthetic numbers, not tracker output or ground truth. `stereo.edex` is a minimal
metadata-only fixture with no images or usable calibration; it tests routing and defaults, not tracking.
No GPU, external dataset, product checkout, or custom container is needed for the smoke cases. Use the default
Python sandbox. The incomplete-bag case intentionally stops at identifying missing information.
Negative cases need not have sibling skills installed.

Run with and without this skill on both Claude Code and Codex. In the baseline, remove the skill and all its helpers
from the agent's discovery paths while keeping the selected input fixtures and task prompt identical. An agent may
validate the format itself in the baseline; compare observable correctness, tool use, tokens, and elapsed time.
Keep task assertions achievable by either arm; `expected_skill` and `expected_script` describe routing separately.
SkillEvaluator skips deterministic checks targeting the absent skill's scripts in the baseline. The execution
requests, output artifacts, and measured outcomes still apply to both arms.

Extended evaluation requires a compatible CUDA runtime and PyCuVSLAM environment plus real recorded inputs:

- EuRoC with an unmatched camera timestamp: export poses without changing the source CSV or calibration.
- KITTI: verify TUM is the default, and an explicitly requested KITTI file has 12 finite values per row.
- EDEX: replay calibrated images and report frames, poses, coverage, and tracking losses.
- ROS bag: convert with a verified mapping, replay the EDEX, and validate the resulting trajectory.

Record dataset/product revisions, GPU/runtime, harness and model versions, transcripts, exit codes, and artifacts.
Report baseline and with-skill results separately for smoke and extended runs. Never substitute synthetic or
ground-truth poses for replay output.

## GPU EuRoC replay suite

NVSkills CI supports GPU-backed Astra/Kubernetes sandboxes through operator-provisioned SandboxTemplates.
The [cuML configuration](https://github.com/NVIDIA/cuml/blob/main/skills/cuml/evals/config.yml) shows per-agent
GPU templates and serialized trials. Its [environment guide](https://github.com/NVIDIA/cuml/blob/main/docs/source/developer_guide/agent_skill.md#evaluation-environment)
explains that custom Dockerfile builds are not supported in central CI and the image/template must be rebuilt
with the maintainers. This establishes platform GPU support, not cuVSLAM-specific provisioning or quota.

An additional real replay case lives in `.reference/euroc-gpu.json`. It is deliberately outside automatic dataset
selection until cuVSLAM GPU templates are registered. The staging tool materializes a separate skill snapshot with
the smoke cases plus this case, real EuRoC stereo images/calibration, and a GPU configuration. No synthetic images
or ground-truth poses are used. The case requires foreground multicamera replay, at least 90% coverage relative
to the immutable manifest frame count, separate TUM validation, and saved trajectory/replay-log/validation artifacts.
The standalone GPU case is a qualification case, not an accuracy benchmark or sufficient evaluation by itself.

For the build, registration, readiness checks, and staging commands, read
[GPU sandbox setup](.reference/GPU-SETUP.md). The shared reference Dockerfile in `skills/.eval-sandbox/` is inactive and cannot allocate a GPU or
register templates by itself. Missing GPU/runtime/template access must remain an infrastructure failure; never
replace the replay with inspection or silently count a skipped GPU case as success.
