# Shared cuVSLAM evaluation sandboxes

Use one cuVSLAM GPU runtime profile across `cuvslam-onboard`, `cuvslam-trajectory`, and `cuvslam-troubleshoot`.
It has two agent-specific templates, not one template per skill. Each trial still receives a fresh sandbox,
its selected skill (or no skill in the baseline), and its own cases/fixtures.

Proposed names below are **not registered templates**:

| Agent | Shared template name |
| --- | --- |
| Claude Code | `harbor-eval-cuvslam-gpu-claude-code` |
| Codex | `harbor-eval-cuvslam-gpu-codex` |

The shared image provides the released cuVSLAM wheel, matching CUDA libraries, Python replay dependencies,
product examples, and Python tools. It contains no evaluated skill, EuRoC data, or precomputed trajectories.
Its content does not depend on which skill is being evaluated. Separate case-specific fixtures from runtime
images so adding a dataset or skill case does not require registering another template.

## Supported workload boundaries

| Workload | Environment |
| --- | --- |
| Python example execution, trajectory replay, tracking diagnosis | Shared GPU runtime pair |
| TUM validation, metadata inspection, explanation-only cases | Existing CPU sandbox, or the shared runtime during a GPU suite |
| Installation or native source-build execution | Clean-install/build variant; a preinstalled target cannot establish installation success |
| ROS/Isaac ROS bag or node execution | Matching ROS/Isaac ROS variant |
| Live physical-camera execution | Explicit device access and a matching environment |

Sharing a template does not turn advice-only cases into execution tests. Onboarding and troubleshooting retain
their own existing cases; add explicit execution requests and checks for each new behavior to be evaluated.
The staged product snapshot includes examples and Python tools, not the complete native C++ build source tree.

## Stage any skill

Use a released wheel and its matching product checkout, Python ABI, architecture, and CUDA major. Ask the NVSkills
maintainers for confirmed template names, approved per-agent base images/digests, registry target, CI context and
namespace, and GPU quota. Nothing here deploys infrastructure or supplies operator/model credentials.

Stage a skill outside the checkout. The destination must not exist:

```bash
python3 skills/.eval-sandbox/prepare_gpu_eval.py \
  --skill cuvslam-onboard --repo /src/cuVSLAM \
  --runtime-python /opt/cuvslam-runtime/bin/python \
  --claude-template harbor-eval-cuvslam-gpu-claude-code \
  --codex-template harbor-eval-cuvslam-gpu-codex \
  --output /tmp/cuvslam-gpu-evals/cuvslam-onboard
```

Repeat with `--skill cuvslam-troubleshoot` and a different output path. Use the **same template names**.
The tool preserves the selected skill's cases and original fixtures, and generates the same template mapping,
GPU/import preflight, and serialized trial settings for all skills. A single agent template is also accepted.
The source smoke configurations remain unchanged until the GPU templates have been provisioned and qualified.

For trajectory replay, additionally supply a real EuRoC recording:

```bash
python3 skills/.eval-sandbox/prepare_gpu_eval.py \
  --skill cuvslam-trajectory --repo /src/cuVSLAM \
  --dataset /data/V1_02_medium --sequence-name V1_02_medium --frames 200 \
  --runtime-python /opt/cuvslam-runtime/bin/python \
  --claude-template harbor-eval-cuvslam-gpu-claude-code \
  --codex-template harbor-eval-cuvslam-gpu-codex \
  --output /tmp/cuvslam-gpu-evals/cuvslam-trajectory
```

This appends `trajectory-replay-euroc-gpu` to the trajectory cases. The tool copies actual synchronized stereo
images and original calibration, preserves selected CSV rows, and writes frame counts/timestamps/SHA-256 hashes
in `evals/files/euroc-gpu/fixture-manifest.json`. Ground-truth and IMU files are omitted for this multicamera case.
Use recordings from the [official EuRoC dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).
The source recording remains unchanged. Optional `--dataset` also makes these fixtures available when staging
other skills; select them in the relevant case's `files` list before relying on them in a new execution case.

## Build the shared images and register templates

1. Add `--wheel /releases/<matching-release>.whl` to **any** staging invocation to generate a build context.
   Building from onboard, trajectory, or troubleshoot produces the same runtime inputs for the same product
   checkout/wheel. Dataset fixtures are not copied into the image.
2. Build once for each approved agent base image. The inactive recipe expects Python 3.10+/venv, CUDA libraries
   matching the wheel, and permission to install under `/opt`. Adapt it with the base-image owner if needed:

   ```bash
   docker build \
     --build-arg BASE_IMAGE='<approved-agent-base>@sha256:<digest>' \
     -f /tmp/cuvslam-gpu-evals/cuvslam-onboard/evals/.reference/image/Dockerfile \
     -t '<approved-registry>/cuvslam-gpu-claude:<revision>' \
     /tmp/cuvslam-gpu-evals/cuvslam-onboard/evals
   ```

   Preserve the approved base image's entrypoint, user, authentication and security configuration. The recipe
   installs the runtime at `/opt/cuvslam-runtime`, the product snapshot at `/opt/cuVSLAM`, and records package
   versions in `/opt/cuvslam-runtime/runtime-packages.txt`. Retain the wheel hash and product revision with the image digest.
3. An authorized NVSkills maintainer pushes the images and clones the approved GPU template for each agent,
   setting the image digest and shared cuVSLAM name. Keep the existing GPU allocation (one `nvidia.com/gpu`),
   runtime class, namespace, device/network controls, and agent-specific harness setup. Export the actual CRD
   instead of inventing its schema:

   ```bash
   kubectl --context <context> -n <namespace> get sandboxtemplate <approved-gpu-template> -o yaml
   ```

   Remove generated metadata/status from the edited copy and follow the platform deployment/review workflow.
4. Confirm both template names are visible and schedulable in the actual CI context. Each skill's generated
   `evals/config.yml` should select these same two names. Do not deploy a new pair for each skill or dataset.

Central NVSkills CI does not build custom Dockerfiles; this recipe is deliberately outside `evals/environment/`.
Registration and registry push have not been verified from this workspace. Local Docker GPU qualification
has passed as described below; it does not establish Astra template deployment or agent evaluation results.

## Local Docker qualification

The shared recipe was built and exercised locally on December 3, 2026, using an existing Ubuntu 24.04 / Python
3.12 GPU base image, a released `cuvslam-17.0.0+cu13` wheel, and its matching product checkout. The container ran
as UID 1000 on one 24 GiB MIG slice of an RTX PRO 6000 Blackwell Server Edition GPU. No daemon configuration
changes were needed; the temporary container selected its GPU with Docker's `--gpus device=<MIG-UUID>` option.

The test replayed 200 real EuRoC V1_02_medium stereo pairs in multicamera mode: 200 poses, zero tracking losses,
and 100% coverage. Separate TUM validation passed, all 404 input image/CSV/calibration hashes stayed unchanged,
and representative valid/duplicate-time/quaternion/static validation checks returned their expected exit codes.
This establishes the image/replay path for that tested runtime, not EuRoC accuracy or compatibility with every
product release. The image build also exposed non-root permissions issues: the recipe now builds the Python
tools from a writable temporary copy and stores the package manifest inside the runtime environment.

This was deterministic workload qualification, not a SkillEvaluator agent comparison. No evaluator/model API
credentials were configured, so baseline/with-skill agent behavior and graded Tier 3 results remain untested.

## Qualify and run

Inside the actual registered sandbox, check:

```bash
nvidia-smi -L
/opt/cuvslam-runtime/bin/python -c \
  'import cuvslam, cuvslam_tools, numpy, PIL, yaml, scipy; print(cuvslam.get_version())'
```

Then upload the staged EuRoC fixture/product snapshot and trajectory skill to a qualification sandbox and run
real replay plus separate validation. Do not bake the evaluated skill into a template used by baseline trials:

```bash
/opt/cuvslam-runtime/bin/python <installed-skill>/scripts/replay_dataset.py \
  /workspace/input/euroc-gpu/mav0 --repo /workspace/input/cuvslam-repo \
  --mode multicamera --min-coverage 0.9 --output /workspace/euroc-preflight.txt
/opt/cuvslam-runtime/bin/python <installed-skill>/scripts/validate_tum.py \
  /workspace/euroc-preflight.txt --expected-rows 200 --min-coverage 0.9
```

Use the manifest's actual frame count if a different subset was staged. Retain exit codes, completion output,
and validation JSON. This qualifies runtime compatibility; the evaluated agent must still generate its own fresh
trajectory/replay-log/validation artifacts at the case's `/workspace/output/` paths.

With the internal evaluator supporting Astra `k8s-sandbox`, validate and run each staged skill:

```bash
for skill in cuvslam-onboard cuvslam-trajectory cuvslam-troubleshoot; do
  skillevaluator tier3 validate "/tmp/cuvslam-gpu-evals/$skill" --strict
  for agent in claude-code codex; do
    skillevaluator tier3 evaluate "/tmp/cuvslam-gpu-evals/$skill" \
      --agents "$agent" --env-mode k8s-sandbox --n-attempts 1
  done
done
```

The public evaluator's backend list can differ. These commands run one agent at a time.
The generated config serializes trials/agents; verify effective CI settings because older CI overrides ignored
requested concurrency. Model and cluster credentials stay operator-owned. Missing GPU/runtime prerequisites
are infrastructure failures, not passed execution. Regenerate reports/signatures only after actual agent trials.

## Platform references

- [cuML's shared GPU template configuration](https://github.com/NVIDIA/cuml/blob/main/skills/cuml/evals/config.yml)
- [cuML image/template provisioning guide](https://github.com/NVIDIA/cuml/blob/main/docs/source/developer_guide/agent_skill.md#evaluation-environment)
- [DALI shared image/template integration](https://github.com/NVIDIA/DALI/pull/6500)
