# Video2White

[中文说明](README.zh-CN.md) · [Installation](docs/installation.md)

Video2White turns a single-shot RGB video into an editable, animated Blender blockout. The output is a `.blend` file with named objects, keyframes, and a camera, accompanied by a clay render synchronized to the input. Use it to adjust a trajectory, inspect an occlusion from another angle, or produce a structural reference for a downstream video model.

## Run

After installing the dependencies and downloading the two checkpoints, run the following command from the repository root. Start with a short clip containing one continuous shot. [Installation guide](docs/installation.md)

```bash
python video2white.py clip.mp4 --out runs/clip
```

| Output under `runs/clip/cases/clip/` | What to open it for |
| --- | --- |
| `white.blend` | Edit the camera or a named object's animation in Blender. |
| `white.mp4` | Watch the simplified scene at the source frame rate. |
| `comparison.mp4` | Compare the input and the clay render at the same time. |
| `inspection.jpg` | Inspect simplification and an alternate camera view at sampled times. |

The case directory also contains intermediate scenes, image sequences, prompts, and measurements. Use a fresh output directory when changing the video or generation settings; existing stage artifacts can be reused on a rerun. Allow disk space for the intermediate renders.

## How it works

1. **Build a scene program.** A vision-capable coding model examines eight time-ordered RGB observations. Given the CineRecon proxy prompt and the project's Blender interface, it creates the camera, geometry, animation, and sparse tracking prompts for the main subjects.
2. **Measure the video.** SAM 2 propagates the sparse prompts across sampled views. MonST3R produces relative depth observations. Blender renders instance masks from the draft, so the pipeline can compare the generated objects to their counterparts in the footage.
3. **Correct and select.** The fitter adjusts object placement and size, with a limited orientation correction for elongated tools. The pipeline compares candidate renders, revisits object identity across occlusions, and checks support surfaces and marked barriers.
4. **Simplify and export.** The simplification pass protects the principal assemblies and their animation while removing incidental geometry. The final scene is reopened for rendering and inspection.

The orchestration lives in [src/run.py](src/run.py). Geometry fitting and candidate selection live in [src/solve.py](src/solve.py), [src/verify_edit.py](src/verify_edit.py), and [src/choose.py](src/choose.py).

## Scope and limits

The general pipeline produces one moderately simplified scene per shot. Its coordinates have relative scale. Ambiguous object identities, changing visibility, and brief hand–object contacts can lead to incorrect motions. Barrier checks cover the obstacles identified in the generated scene. Inspect the synchronized preview before using the result for editing or conditioning.

The coding-model stages send sampled images and prompts through the configured Codex CLI. Generated Python runs in a local Blender process with the permissions of the user running it. Use an isolated environment with access limited to the necessary inputs and outputs. Fresh model calls can produce different scene programs.

## Credits and license

Video2White uses the CineRecon proxy prompt, MonST3R geometry estimates, and SAM 2 video tracking. The integration, candidate fitting and selection, and white-model export are provided here under the [MIT License](LICENSE). MonST3R's upstream code carries noncommercial terms. See [third-party notices and pinned revisions](THIRD_PARTY.md) before reusing the complete pipeline.
