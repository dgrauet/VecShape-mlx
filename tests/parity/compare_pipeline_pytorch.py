"""Pipeline parity gate: the reference pipeline against the MLX pipeline.

Both run on the same RGBA image and the same injected initial noise. The reference is the
upstream `VecShapePipeline`, unmodified, on the CPU in float32: torch.autocast is disabled,
the Linear weights its constructor rounds to float16 are widened back to float32 (values
unchanged), and flash_attn is the stand-in of _reference.py. Every denoiser forward, the image
tokens, the decoded shape features, the sampled volume and the mesh are recorded on both sides.

    python tests/parity/compare_pipeline_pytorch.py --reference-model <upstream layout dir> \
        --mlx-model <pack dir> --image cutout.png --out records/ [--steps N] [--mlx-dtype native]

The reference records are cached in --out and reused by later runs with the same settings.
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np


def noise(seed, shape):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def settings(args):
    return [str(args.image), args.steps, args.guidance_scale, args.num_latents, args.seed]


def run_reference(args, out):
    import torch
    from _reference import import_reference

    pipeline_module = import_reference("pipeline")
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    randn = torch.randn

    def injected(*shape, **options):
        # Only the pipeline's draw names a generator; model constructors call torch.randn too.
        if "generator" not in options:
            return randn(*shape, **options)
        return torch.from_numpy(noise(args.seed, tuple(shape[0])))

    torch.randn = injected
    pipeline_module.VecShapePipeline.to = lambda self, device: self
    pipeline = pipeline_module.VecShapePipeline.from_pretrained(args.reference_model, local_files_only=True)
    pipeline.dit.float()
    records = {"forward": 0}

    def record_forward(module, inputs, output):
        index = records["forward"]
        np.save(out / f"ref_in_{index:03d}.npy", inputs[0][:1].numpy())
        np.save(out / f"ref_out_{index:03d}.npy", output.numpy())
        if index == 0:
            np.save(out / "ref_cond.npy", inputs[2].numpy())
        records["forward"] += 1

    pipeline.dit.register_forward_hook(record_forward)
    pipeline.decoder.register_forward_hook(
        lambda module, inputs, output: np.save(out / "ref_features.npy", output.numpy())
    )
    sample = pipeline.grid.sample

    def record_volume(field, shape_features):
        volume = sample(field, shape_features)
        np.save(out / "ref_volume.npy", volume.numpy())
        return volume

    pipeline.grid.sample = record_volume
    start = time.time()
    mesh = pipeline(
        args.image, num_latents=args.num_latents, num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
        seed=args.seed,
    )
    np.savez(out / "ref_mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
    print(f"reference: {time.time() - start:.0f} s", flush=True)
    (out / "ref_settings.json").write_text(json.dumps(settings(args)))


def run_mlx(args, out, tag):
    import mlx.core as mx

    from vecshape import pipeline_mlx

    dtype = mx.float32 if args.mlx_dtype == "float32" else pipeline_mlx.AUTOCAST_DTYPE
    pipeline = pipeline_mlx.VecShapePipeline(args.mlx_model, revision=None, local_files_only=True, dtype=dtype)

    class Recorder:
        def __init__(self, model):
            self.model, self.latent_dim, self.calls = model, model.latent_dim, 0

        def __call__(self, x, time, condition):
            output = self.model(x, time, condition)
            np.save(out / f"{tag}_in_{self.calls:03d}.npy", np.array(x[:1].astype(mx.float32)))
            np.save(out / f"{tag}_out_{self.calls:03d}.npy", np.array(output.astype(mx.float32)))
            if self.calls == 0:
                np.save(out / f"{tag}_cond.npy", np.array(condition.astype(mx.float32)))
            self.calls += 1
            return output

    class Injected:
        def randn(self, shape, dtype):
            return mx.array(noise(args.seed, tuple(shape))).astype(dtype)

    pipeline.dit = Recorder(pipeline.dit)
    sample = pipeline.grid.sample

    def record_volume(field, shape_features):
        np.save(out / f"{tag}_features.npy", np.array(shape_features.astype(mx.float32)))
        volume = sample(field, shape_features)
        np.save(out / f"{tag}_volume.npy", volume.astype(np.float32))
        return volume

    pipeline.grid.sample = record_volume
    mx.reset_peak_memory()
    start = time.time()
    mesh = pipeline(
        args.image, num_latents=args.num_latents, num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
        generator=Injected(),
    )
    np.savez(out / f"{tag}_mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
    print(f"mlx ({args.mlx_dtype}): {time.time() - start:.0f} s, peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)


def run_teacher_forced(args, out, tag):
    """Each MLX unit on the input the reference recorded for it: no error carried between steps."""
    import mlx.core as mx

    from vecshape import pipeline_mlx

    dtype = mx.float32 if args.mlx_dtype == "float32" else pipeline_mlx.AUTOCAST_DTYPE
    pipeline = pipeline_mlx.VecShapePipeline(args.mlx_model, revision=None, local_files_only=True, dtype=dtype)
    cond = mx.array(np.load(out / "ref_cond.npy"))
    sigmas = np.linspace(0, 1, args.steps).astype(np.float32)
    timesteps = sigmas * np.float32(pipeline.sampling["training_timesteps"])
    print(f"=== teacher-forced: MLX ({tag}) on the reference's recorded inputs ===")
    print("  forward  output rel  output max abs")
    for index in args.teacher_forced:
        latents = mx.array(np.load(out / f"ref_in_{index:03d}.npy"))
        if index > 0:
            latents = latents.astype(dtype)
        model_input = mx.concatenate((latents, latents))
        timestep = mx.full((2,), float(timesteps[index]), dtype=latents.dtype) / pipeline.sampling["training_timesteps"]
        output = np.array(pipeline.dit(model_input, timestep, cond).astype(mx.float32))
        expected = np.load(out / f"ref_out_{index:03d}.npy")
        print(f"  {index:7d}  {relative(output, expected):.2e}    {np.abs(output - expected).max():.2e}", flush=True)
    # The last sigma step is zero, so the input of the last forward is the final latents.
    latents = mx.array(np.load(out / f"ref_in_{args.steps - 1:03d}.npy")).astype(dtype)
    features = pipeline.decoder((1.0 / pipeline.latent_scale) * latents + pipeline.latent_shift)
    expected = np.load(out / "ref_features.npy")
    print(f"shape features: rel {relative(np.array(features.astype(mx.float32)), expected):.2e}")
    del pipeline.dit
    mx.clear_cache()
    features = mx.array(expected).astype(features.dtype)
    sampled = pipeline.grid.sample(pipeline.decoder.field, features)
    volume = sampled.astype(np.float32)
    reference_volume = np.load(out / "ref_volume.npy")
    difference = np.abs(volume - reference_volume)
    print(
        f"volume {volume.shape}: rel {relative(volume, reference_volume):.2e}, max abs {difference.max():.2e}, "
        f"mean abs {difference.mean():.2e}, sign agreement {np.mean((volume > 0) == (reference_volume > 0)):.6f}"
    )
    mesh = pipeline.grid.extract(sampled).clean(None)
    np.savez(out / f"{tag}_forced_mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
    compare_meshes(np.load(out / f"{tag}_forced_mesh.npz"), np.load(out / "ref_mesh.npz"))


def compare_meshes(mesh, reference_mesh):
    from scipy.spatial import cKDTree

    vertices, faces = mesh["vertices"], mesh["faces"]
    print(
        f"mesh: vertices {len(reference_mesh['vertices'])} / {len(vertices)}, "
        f"faces {len(reference_mesh['faces'])} / {len(faces)}"
    )
    voxel = 2 * 1.01 / 513
    forward = cKDTree(reference_mesh["vertices"]).query(vertices)[0] / voxel
    backward = cKDTree(vertices).query(reference_mesh["vertices"])[0] / voxel
    print(
        f"nearest-vertex distance, in grid cells: mean {forward.mean():.4f} / {backward.mean():.4f}, "
        f"max {forward.max():.2f} / {backward.max():.2f}"
    )


def relative(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def report(out, tag):
    print(f"=== reference (float32, CPU) vs MLX ({tag}) ===")
    cond, reference_cond = np.load(out / f"{tag}_cond.npy"), np.load(out / "ref_cond.npy")
    print(f"image tokens: rel {relative(cond, reference_cond):.2e}, max abs {np.abs(cond - reference_cond).max():.2e}")
    print("  forward   input rel   output rel  output max abs")
    for path in sorted(out.glob("ref_out_*.npy")):
        index = path.stem[-3:]
        rows = []
        for kind in ("in", "out"):
            expected, actual = np.load(out / f"ref_{kind}_{index}.npy"), np.load(out / f"{tag}_{kind}_{index}.npy")
            rows += [relative(actual, expected), np.abs(actual - expected).max()]
        print(f"  {int(index):7d}   {rows[0]:.2e}    {rows[2]:.2e}    {rows[3]:.2e}")
    features, reference_features = np.load(out / f"{tag}_features.npy"), np.load(out / "ref_features.npy")
    print(f"shape features: rel {relative(features, reference_features):.2e}")
    volume, reference_volume = np.load(out / f"{tag}_volume.npy"), np.load(out / "ref_volume.npy")
    difference = np.abs(volume - reference_volume)
    print(
        f"volume {volume.shape}: rel {relative(volume, reference_volume):.2e}, max abs {difference.max():.2e}, "
        f"mean abs {difference.mean():.2e}, sign agreement {np.mean((volume > 0) == (reference_volume > 0)):.6f}"
    )
    compare_meshes(np.load(out / f"{tag}_mesh.npz"), np.load(out / "ref_mesh.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-model", required=True, help="Upstream-layout directory with FP32 checkpoints")
    parser.add_argument("--mlx-model", required=True, help="mlx-forge pack or upstream-layout directory")
    parser.add_argument("--image", required=True, type=Path, help="RGBA image (the segmenter is not part of the gate)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--num-latents", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mlx-dtype", choices=("float32", "native"), default="float32")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--teacher-forced", type=lambda text: [int(item) for item in text.split(",")], metavar="I,J,...",
        help="Instead of the pipeline run: these MLX forwards, the decoder and the grid on the reference's records",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"mlx_{args.mlx_dtype}"
    if args.teacher_forced is not None:
        return run_teacher_forced(args, args.out, tag)
    if not args.report_only:
        cached = args.out / "ref_settings.json"
        if not cached.exists() or json.loads(cached.read_text()) != settings(args):
            run_reference(args, args.out)
        run_mlx(args, args.out, tag)
    report(args.out, tag)


if __name__ == "__main__":
    main()
