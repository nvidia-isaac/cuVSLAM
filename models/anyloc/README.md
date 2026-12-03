# AnyLoc model

The AnyLoc place recognition backend (`libs/slam/vpr/vpr_anyloc.cpp`) describes a frame
with DINOv2's patch features, and runs the network as a TensorRT engine on the GPU. This folder makes that engine as
part of the cuVSLAM build, in two steps, from pinned inputs.

## Building it

Unless configured with `-DCUVSLAM_BUILD_ANYLOC_ENGINE=OFF` (see Options), the default build target makes:

| Target | Makes, in the build tree | Takes |
|--------|--------------------------|-------|
| `anyloc_venv` | `anyloc/venv`, a Python venv from `requirements.txt` | about a minute, once |
| `anyloc_onnx` | `anyloc/anyloc_vits14_l9_value_322.onnx`, and the reference arrays both steps check against | seconds |
| `anyloc_engine` | `bin/anyloc_vits14_l9_value_322_fp16_trt<TensorRT version>.engine` | about 20 seconds |

`cuvslam_tracker`, `cuvslam_vpr_reporter` and `cuvslam_vpr_vocabulary` take `CUVSLAM_ANYLOC_ENGINE` as their default
`--vpr_model_path`:

```bash
export CUVSLAM_ANYLOC_ENGINE=/path/to/anyloc.engine
cuvslam_tracker --edex <kitti>/00 --use_slam true --max_map_size 0 --loop_closure_mode vpr --use_vpr true ...
```

## What is pinned

- DINOv2's model code, at a fixed commit of facebookresearch/dinov2 (`cmake/ext/dinov2.cmake`, fetched with
  `FetchContent` and checked against its SHA256). Only its Python model code is used.
- The ViT-S/14 checkpoint `dinov2_vits14_pretrain.pth`, downloaded at configure time and checked against its SHA256.
- Every Python package the export runs on, dependencies included (`requirements.txt`). The venv is created from
  scratch whenever that file changes, so it never carries a package an older version of the file pulled in.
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

To run AnyLoc on another machine, build the engine there. The packages ship no model: `build_anyloc_engine.py` runs
both steps on the host and keeps only the engine. It downloads the pinned DINOv2 source and checkpoint and checks
their SHA256, makes a temporary venv of `requirements.txt`, exports the model and its reference arrays in it, and has
`anyloc_engine_builder` build the engine and check it against those arrays. Then it deletes the downloads, the venv,
the model and the arrays. That takes:

- Python 3.10 to 3.12 with the venv module (`python3-venv` on Ubuntu): the one that runs the script, the newest
  `python3.1x` on `PATH`, or `--python`
- network access to github.com, dl.fbaipublicfiles.com, pypi.org and download.pytorch.org, about 300 MB
- about 1 GB of temporary space, in `TMPDIR`
- TensorRT's ONNX parser (`libnvonnxparsers10`), for the builder

The C++ package has the builder in `bin/` and the script, with the export code, `requirements.txt`, the pins
(`export_pins.json`) and the reference image, in `share/cuvslam/anyloc/`; the build stages that folder in
`anyloc/package`:

```bash
python3 share/cuvslam/anyloc/build_anyloc_engine.py --builder=bin/anyloc_engine_builder --engine=anyloc.engine
```

The Python wheel runs its copy with `cuvslam.build_anyloc_engine("anyloc.engine")`, which takes the same options as
keyword arguments.

Without network access, give the script local copies: `--checkpoint` for `dinov2_vits14_pretrain.pth`,
`--dinov2_source` for the pinned GitHub tarball or the tree extracted from it, and the Python packages through pip's
own settings, `PIP_NO_INDEX=1 PIP_FIND_LINKS=<folder>`. `pip download -r requirements.txt -d <folder>`, run with
the same Python version on a machine of the same architecture, fills that folder.

## Options

| CMake variable | Default | Purpose |
|----------------|---------|---------|
| `CUVSLAM_BUILD_ANYLOC_ENGINE` | AUTO | builds the model, the engine and `anyloc_engine_builder`; needs network access; `AUTO` follows `USE_TENSORRT` |
| `CUVSLAM_ANYLOC_LAYER` | 9 | DINOv2 block whose value facet AnyLoc reads |
| `CUVSLAM_ANYLOC_INPUT_SIZE` | 322 | square input size, a multiple of 14 |
| `CUVSLAM_ANYLOC_PYTHON` | empty | a Python that already has `requirements.txt` installed, instead of creating the venv; without it the venv is made from a Python 3.10 to 3.12 found on the system (`Python3_EXECUTABLE`) |
| `CUVSLAM_DINOV2_CHECKPOINT` | empty | a local copy of `dinov2_vits14_pretrain.pth`, instead of downloading it |
| `TENSORRT_ROOT` | empty | TensorRT install prefix, when it is not next to CUDA or in the system paths |

Without network access, point `FETCHCONTENT_SOURCE_DIR_DINOV2` at a copy of the DINOv2 source,
`CUVSLAM_DINOV2_CHECKPOINT` at the checkpoint and `CUVSLAM_ANYLOC_PYTHON` at a prepared interpreter. A cross
compiling build makes only the ONNX model; build the engine on the target.

## Tests

- `anyloc_export_python_test` (CTest) runs `test/test_export_dinov2.py` in the venv, on a small random
  DINOv2: the module against the hook read-out, its tensors against the architecture, and the audit against graphs
  that carry a stray tensor, a convolution, or block 9's query and key rows. It also runs
  `test/test_build_anyloc_engine.py`, which needs only the standard library: the script with its downloads and
  commands faked, for what it keeps, what it checks before downloading, and its local copies.
- The wheel check in CI (`scripts/verify_pycuvslam_wheel_in_docker.sh`) runs `cuvslam.build_anyloc_engine()` for
  real and loads the engine it builds.
- `slam_test` runs the AnyLoc backend on stand-in engines it builds itself, and on this engine against the reference
  arrays.
