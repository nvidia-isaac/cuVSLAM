# Shared cuVSLAM GPU sandbox setup

Provisioning is shared by `cuvslam-onboard`, `cuvslam-trajectory`, and `cuvslam-troubleshoot`.
See the repository's [shared GPU setup guide](../../../.eval-sandbox/README.md) for image building,
per-agent template registration, staging any of the three skills, and runtime qualification.

The EuRoC replay case remains here in `euroc-gpu.json`. Add it to a staged trajectory evaluation with
`skills/.eval-sandbox/prepare_gpu_eval.py --skill cuvslam-trajectory --dataset <EuRoC recording>`
and the remaining arguments described in the shared guide. The shared image contains no dataset or evaluated
skills; the staging tool supplies case-specific fixtures independently to each trial.
