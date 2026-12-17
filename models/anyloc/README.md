# AnyLoc model

The AnyLoc place recognition backend (`libs/slam/vpr/vpr_anyloc.cpp`) describes a frame
with DINOv2's patch features, and runs the network as a TensorRT engine on the GPU. `build_anyloc_engine.sh` makes
that engine in two steps, from pinned inputs: the cuVSLAM build runs it, and the packages ship it to run on the machine
the engine is for.

## Building it

```bash
models/anyloc/build_anyloc_engine.sh <anyloc_engine_builder> test_data/sof/left.png <engine> [<work folder>]
```

downloads the pinned DINOv2 source and checkpoint, exports the model in a uv venv (step 1), and builds the engine with
`anyloc_engine_builder` (step 2), checked on the reference image. It needs curl and [uv](https://docs.astral.sh/uv/), which also installs a Python
3.11 or 3.12 into the work folder if the machine has none. Without a work folder only the engine is kept; a work folder keeps the downloads,
the venv, the ONNX model and its reference arrays, and a rerun downloads nothing. Runs that share a work folder take
turns. The script runs the Python of the venv it keeps there, so use a work folder only you can write to.

Unless configured with `-DCUVSLAM_BUILD_ANYLOC_ENGINE=OFF` (see Options), the default build target `anyloc_engine`
runs it with the build tree's `anyloc/` as the work folder, and writes
`bin/anyloc_vits14_l9_value_322_fp16_trt<TensorRT version>.engine`. It runs again only when the script, the export
code, `requirements.txt` or the builder change: about 30 seconds, plus about 300 MB of downloads the first time.

`cuvslam_tracker`, `cuvslam_vpr_reporter` and `cuvslam_vpr_vocabulary` take `CUVSLAM_ANYLOC_ENGINE` as their default
`--vpr_model_path`:

```bash
export CUVSLAM_ANYLOC_ENGINE=/path/to/anyloc.engine
cuvslam_tracker --edex <kitti>/00 --use_slam true --max_map_size 0 --loop_closure_mode vpr --use_vpr true ...
```

## What is pinned

- DINOv2's model code, at a fixed commit of facebookresearch/dinov2, and the ViT-S/14 checkpoint
  `dinov2_vits14_pretrain.pth`, both checked against their SHA256 in `build_anyloc_engine.sh`. Only DINOv2's Python
  model code is used.
- Every Python package the export runs on, dependencies included (`requirements.txt`). `uv pip sync` makes the venv
  match it exactly, so it never carries a package an older version of the file pulled in.
- `test_data/sof/left.png`, the reference image.

## Step 1: export only what AnyLoc reads

AnyLoc reads the *value* projection of one intermediate attention block of DINOv2, one row per 14x14 patch.
`anyloc_export/export_dinov2_onnx.py` exports `AnyLocValueFacet` from `anyloc_export/dinov2_value_facet.py`, a module
that holds only the weights those rows depend on:

| Tensor | Shape (ViT-S/14, block 9, 322x322) | Taken from |
|--------|------------------------------------|------------|
| patch kernel | [588, 384] | the patch embedding, as a matrix multiply rather than a convolution |
| patch bias and position | [529, 384] | its bias plus the position table, interpolated to 23x23 once, in PyTorch |
| CLS token and position | [1, 384] | the CLS token plus its position |
| blocks 0..8 | 9 x 1,775,232 | complete |
| block 9 `norm1` | 2 x [384] | |
| block 9 value projection | [384, 384] and [384] | the value rows of the fused `qkv` projection only |

That is 16,555,008 parameters, 66 MB as an fp32 ONNX file. The blocks after 9, the final norm, the mask token, the
37x37 position table and block 9's query, key, output projection and MLP are never copied into the module, so they
cannot reach the graph. The export refuses to write a file unless:

1. the module agrees with AnyLoc's own read-out (the full DINOv2 forward, with a hook on block 9) to 1e-4;
2. the graph holds exactly the parameter tensors above and only the ops the module uses, no `Conv` and no `Resize`;
3. onnx's reference evaluator, run on the file, agrees with PyTorch to 1e-4.

It also saves the reference image as the network input (`*_reference_input.npy`) and AnyLoc's fp32 descriptors of it
(`*_reference_output.npy`).

## Step 2: the TensorRT engine

`anyloc_engine_builder` (`build_engine.cpp`) builds the engine for the GPU it runs on:

- **FP16, with an FP32 head.** Everything after the last matrix multiply, the bias and L2 normalization of the value
  projection, stays in FP32. The layer norms are left alone on purpose: TensorRT computes them in FP32 inside
  already, and pinning them makes it run every transformer block it fuses around them in FP32, which doubled the
  size and the latency of the engine without changing its output.
- **No cuBLAS, cuBLASLt or cuDNN tactics**, so running the engine needs `libnvinfer` and the CUDA driver, nothing else.
  The ONNX parser, which does need cuBLAS and cuDNN, is only linked into the builder.
- **Checked before it is written.** The builder runs the engine on the reference input and requires the cosine
  similarity of every patch descriptor with the fp32 reference to be at least 0.999 on average and 0.99 for the worst
  patch. The engine is written under a temporary name and renamed once that passed.

On an RTX 4090 with TensorRT 8.6.1 that gives a 34.5 MB engine running in 0.48 ms per frame, with a cosine of 0.99993
on average and 0.99865 for the worst patch.

## An engine belongs to one GPU architecture and one TensorRT

A serialized engine only loads into the TensorRT version, and only runs on the GPU architecture, that built it, and
`VprAnyLoc` refuses any other with an error that says to rebuild it. The build makes the engine for its own GPU and
names it after its TensorRT version, so building with another TensorRT makes a new file instead of reusing one that no
longer loads.

To run AnyLoc on another machine, build the engine there. The packages ship `anyloc_engine_builder` and
`build_anyloc_engine.sh`, with the export code, `requirements.txt` and the reference image, but no model. In the C++
package:

```bash
share/cuvslam/anyloc/build_anyloc_engine.sh bin/anyloc_engine_builder share/cuvslam/anyloc/reference_image.png \
    anyloc.engine
```

The Python wheel runs its copy with `cuvslam.build_anyloc_engine("anyloc.engine")`, and depends on uv for it. The
builder needs TensorRT's ONNX
parser (`libnvonnxparsers10`). Without a work folder the script needs about 1 GB of temporary space, in `TMPDIR`.

Without network access, give the script a work folder that already holds the two downloads,
`dinov2-<commit>.tar.gz` and `dinov2_vits14_pretrain.pth`, and have uv install the Python packages from its cache
(`UV_OFFLINE=1`) or from a folder of wheels (`UV_FIND_LINKS`). The machine also needs a Python 3.11 or 3.12, installed,
in uv's Python folder or in the work folder's `python/`, since uv cannot download one offline.

## Options

| CMake variable | Default | Purpose |
|----------------|---------|---------|
| `CUVSLAM_BUILD_ANYLOC_ENGINE` | AUTO | builds `anyloc_engine_builder` and runs `build_anyloc_engine.sh`; needs network access and uv; `AUTO` follows `USE_TENSORRT` |
| `CUVSLAM_ANYLOC_LAYER` | 9 | DINOv2 block whose value facet AnyLoc reads |
| `CUVSLAM_ANYLOC_INPUT_SIZE` | 322 | square input size, a multiple of 14 |
| `TENSORRT_ROOT` | empty | TensorRT install prefix, when it is not next to CUDA or in the system paths |

Without network access, put the two downloads into the build tree's `anyloc/` first. A cross compiling build makes
only `anyloc_engine_builder`; build the engine on the target.

## Tests

- `anyloc_export_python_test` (CTest) runs `test/test_export_dinov2.py` in the script's venv, on a small random
  DINOv2: the module against the hook read-out, its tensors against the architecture, and the audit against graphs
  that carry a stray tensor, a convolution, or block 9's query and key rows.
- Every build with the engine runs `build_anyloc_engine.sh`, and the wheel check in CI
  (`scripts/verify_pycuvslam_wheel_in_docker.sh`) runs it through `cuvslam.build_anyloc_engine()` and loads the
  engine.
- `slam_test` runs the AnyLoc backend on stand-in engines it builds itself, and on this engine against the reference
  arrays.
