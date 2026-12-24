#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
source "$SCRIPT_DIR/datasets_config.sh"

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <dataset>" >&2
  echo "  Datasets: $(dataset_registry list | tr '\n' ' ')" >&2
  exit 1
fi

DATASET="$1"

export AWS_DEFAULT_REGION
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-false}"
DRY_RUN="${DRY_RUN:-false}"

dataset_registry validate --dataset "$DATASET"

if [ "$DRY_RUN" != "true" ] && ! command -v aws >/dev/null 2>&1; then
  echo "Error: aws CLI not found. This script runs inside the cuvslam-ci:local image." >&2
  exit 1
fi

download_args=()
[ "$FORCE_DOWNLOAD" = "true" ] && download_args+=(--force-download)

if [ -n "${PROVISION_WORK_DIR:-}" ]; then
  WORK_DIR="$PROVISION_WORK_DIR"
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cuvslam-provision.XXXXXX")"
  trap 'rm -rf "$WORK_DIR"' EXIT
fi

WORK_DIR="${WORK_DIR%/}"
case "$WORK_DIR" in
  *..*) echo "Error: PROVISION_WORK_DIR must not contain '..': '$WORK_DIR'" >&2; exit 1 ;;
  /*/*) : ;;
  *) echo "Error: PROVISION_WORK_DIR must be an absolute path with at least two components: '$WORK_DIR'" >&2; exit 1 ;;
esac
case "$WORK_DIR/" in
  /bin/*|/boot/*|/dev/*|/etc/*|/lib/*|/lib64/*|/proc/*|/root/*|/run/*|/sbin/*|/srv/*|/sys/*|/usr/*|/var/*|/home/*)
    echo "Error: refusing to use a system path as PROVISION_WORK_DIR: '$WORK_DIR'" >&2; exit 1 ;;
esac

raw_dir="$WORK_DIR/raw"
converted_dir="$WORK_DIR/converted"
tarball="$WORK_DIR/${DATASET}.tar"
root_file="$WORK_DIR/archive_root"
s3_tarball="$(s3_tarball_uri "$DATASET")"

if [ "$DRY_RUN" != "true" ]; then
  echo "=== Verifying AWS credentials for S3 upload ==="
  if [ -z "${AWS_ACCESS_KEY_ID:-}" ] || [ -z "${AWS_SECRET_ACCESS_KEY:-}" ]; then
    echo "Error: AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set for upload." >&2
    exit 1
  fi
  cred_rc=0
  caller_arn="$(aws sts get-caller-identity --query Arn --output text 2>&1)" || cred_rc=$?
  if [ "$cred_rc" -ne 0 ]; then
    echo "Error: AWS credential check failed (sts get-caller-identity, exit $cred_rc):" >&2
    echo "$caller_arn" >&2
    echo "Set secrets AWS_S3_ACCESS_KEY_ID and AWS_S3_SECRET_ACCESS_KEY to credentials authorized for $S3_DATASETS_BUCKET." >&2
    exit 1
  fi
  echo "AWS credentials OK ($caller_arn)"
fi

rm -rf "$raw_dir" "$converted_dir" "$tarball" "$root_file"
mkdir -p "$raw_dir" "$converted_dir"

# Converters, unlike the registry, need third-party packages; the tools package
# declares them and pins them in uv.lock. The checkout is mounted read-only, so
# copy before uv runs. The image's venv also holds tools of its own (tartanair,
# pre-commit), which --inexact keeps; the image has no uv, so install the CI pin.
echo "=== Installing cuvslam tools for conversion ==="
(
  install_src="$(mktemp -d)"
  trap 'rm -rf "$install_src"' EXIT
  cp -a "$CUVSLAM_REPO_ROOT/tools/python_tools/." "$install_src/"
  pip install --no-cache-dir "$(grep -m1 '^uv==' "$CUVSLAM_REPO_ROOT/scripts/requirements.txt")"
  UV_PROJECT_ENVIRONMENT="$(python3 -c 'import sys; print(sys.prefix)')" \
    uv sync -q --locked --inexact --no-editable --project "$install_src"
)

echo "=== Preparing $DATASET with $(dataset_registry prepare-module "$DATASET") ==="
# prepare() returns the directory to archive, so the tar root is always the
# dataset root and no per-dataset subdirectory mapping is needed here.
dataset_registry prepare "$DATASET" \
  --raw-dir "$raw_dir" \
  --output-dir "$converted_dir" \
  --root-file "$root_file" \
  "${download_args[@]}"

upload_src="$(cat "$root_file")"
case "$upload_src" in
  "$WORK_DIR"/*) : ;;
  *) echo "Error: $DATASET prepare() returned '$upload_src', outside the work dir." >&2; exit 1 ;;
esac
echo "Archive root: $upload_src"

file_count="$(find "$upload_src" -type f | wc -l)"
if [ "$file_count" -eq 0 ]; then
  echo "Error: $upload_src has no files; refusing to upload an empty tarball." >&2
  exit 1
fi

echo "=== Creating tarball from $upload_src ==="
echo "Archiving ${file_count} files"
# Exit 1 means a file changed while being archived, so the tarball is not a
# faithful copy of the tree. Conversion has finished by now and nothing else
# writes here, so a single race does not repeat: archive again rather than
# discard hours of conversion. Anything above 1 is a hard error that a retry
# cannot fix.
#
# The file-changed warning stays on. It was suppressed while two runs shared
# one $RUNNER_TEMP/provision-work, which per-run directories then fixed; since
# then it only hid which file tar was complaining about.
for attempt in 1 2; do
  sync
  tar_rc=0
  tar -C "$upload_src" -cf "$tarball" \
    --checkpoint=100000 \
    --checkpoint-action=echo='%T' \
    --totals \
    . || tar_rc=$?
  if [ "$tar_rc" -eq 0 ]; then
    break
  fi
  if [ "$tar_rc" -ne 1 ] || [ "$attempt" -eq 2 ]; then
    echo "Error: tar failed with exit code $tar_rc on attempt $attempt" >&2
    exit 1
  fi
  echo "Warning: tar reported a file changed while archiving; archiving again" >&2
  rm -f "$tarball"
done
ls -lh "$tarball"

if [ "$DRY_RUN" = "true" ]; then
  echo "DRY_RUN: skipping upload to $s3_tarball"
  exit 0
fi

echo "=== Uploading to $s3_tarball ==="
aws s3 cp "$tarball" "$s3_tarball" --no-progress
aws s3 ls "$s3_tarball" --summarize
echo "Provision complete: $s3_tarball"
