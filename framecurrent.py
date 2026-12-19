"""Local image and video generation. See README.md for hardware requirements."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageOps

if __package__:
    from .tide import Tide
else:
    from tide import Tide

MODELS = {
    "tide": "Tide v1",
    "z": "Tongyi-MAI/Z-Image-Turbo",
    "wan5": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "wan14": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "animate": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
}

@dataclass(frozen=True)
class Job:
    mode: str
    prompt: str
    engine: str = "tide"
    seed: int = 7
    size: tuple[int, int] | None = None
    frames: int | None = None
    fps: int | None = None
    steps: int | None = None
    reference: str | None = None
    offload: bool = False
    offline: bool = False
    negative: str = ""
    followups: tuple[str, ...] = ()

    def plan(self):
        if self.mode not in ("image", "video") or self.engine not in MODELS:
            raise ValueError("Unknown mode or engine")
        image = self.mode == "image"
        if self.engine != "tide" and (self.engine == "z") != image:
            raise ValueError("Use z for stills and wan5, wan14 or animate for video")
        if not self.prompt.strip() or any(not p.strip() for p in self.followups):
            raise ValueError("Each prompt needs text")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Choose a 32-bit unsigned seed")
        if bool(self.reference) != (self.engine == "animate"):
            raise ValueError("Only animate takes a reference, and it requires one")
        if self.followups and self.engine != "animate":
            raise ValueError("Follow-up shots require animate")
        if self.engine == "tide" and (self.steps is not None or self.offload):
            raise ValueError("Tide uses a direct CPU decoder without steps or offload")
        if self.negative and self.engine in ("tide", "z"):
            raise ValueError("Negative prompts are available for Wan engines only")
        if image and (self.frames is not None or self.fps is not None):
            raise ValueError("Frames and fps apply only to video")
        w, h, n, fps, steps = {
            "tide": (960, 540, 96, 24, 0),
            "z": (1024, 1024, 1, 1, 9),
            "wan5": (1280, 704, 121, 24, 50),
            "wan14": (1280, 720, 81, 16, 40),
            "animate": (832, 480, 81, 16, 40)
        }[self.engine]
        if self.size is not None:
            w, h = self.size
        grid = {"tide": 2, "wan5": 32}.get(self.engine, 16)
        if any(type(x) is not int or not 64 <= x <= 4096 or x % grid for x in (w,h)):
            raise ValueError(f"Dimensions must be 64–4096 and multiples of {grid}")
        n = 1 if image else n if self.frames is None else self.frames
        fps = fps if self.fps is None else self.fps
        steps = steps if self.steps is None else self.steps
        if not image and not (2 <= n <= 600 and 1 <= fps <= 120):
            raise ValueError("Use 2–600 frames and 1–120 fps")
        if self.engine.startswith("wan") or self.engine == "animate":
            if n < 5 or n % 4 != 1:
                raise ValueError("Wan requires a frame count of 4k + 1, e.g. 49 or 81")
        if self.engine != "tide" and not 1 <= steps <= 200:
            raise ValueError("Steps must be between 1 and 200")
        return dict(width=w, height=h, frames=n, fps=None if image else fps, steps=steps)


def load_gpu(job):
    """Load exactly one checkpoint on demand. Never run remote Python code."""
    try:
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline, ZImagePipeline
    except ImportError as e:
        raise RuntimeError("Install PyTorch and gpu.txt before using this engine") from e
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU engines require CUDA with bfloat16 support. Try --engine tide.")
    model = MODELS[job.engine]
    cls = {"z": ZImagePipeline, "wan5": WanPipeline, "wan14": WanPipeline,
           "animate": WanImageToVideoPipeline}[job.engine]
    opts = dict(local_files_only=job.offline, use_safetensors=True)
    if job.engine != "z":
        opts["vae"] = AutoencoderKLWan.from_pretrained(model, subfolder="vae",
                                                       torch_dtype=torch.float32, **opts)
    pipe = cls.from_pretrained(model, torch_dtype=torch.bfloat16, **opts)
    if job.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    return pipe, torch


def samples(job, plan):
    """Yield PIL frames in order. Diffusion keeps one shot in memory at a time."""
    w, h, n = plan["width"], plan["height"], plan["frames"]
    if job.engine == "tide":
        model = Tide(job.prompt, job.seed)
        for i in range(n):
            yield model.frame(i/n, w, h)
        return

    anchor = None
    if job.reference:
        with Image.open(job.reference) as source:
            anchor = ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"),
                                  (w,h), method=Image.Resampling.LANCZOS)
    pipe, torch = load_gpu(job)
    for i, prompt in enumerate((job.prompt, *job.followups)):
        args = dict(prompt=prompt, width=w, height=h, num_inference_steps=plan["steps"],
                    generator=torch.Generator(device="cuda").manual_seed(job.seed+i),
                    output_type="pil")
        if job.engine == "z":
            yield pipe(**args, guidance_scale=0.0).images[0]
            return
        args.update(num_frames=n, negative_prompt=job.negative or None,
                    guidance_scale={"wan5":5.0, "wan14":4.0, "animate":3.5}[job.engine])
        if job.engine == "wan14":
            args["guidance_scale_2"] = 3.0
        if anchor is not None:
            args["image"] = anchor
        frames = pipe(**args).frames[0]
        if len(frames) != n:
            raise RuntimeError(f"Requested {n} frames, got {len(frames)}")
        # The first frame of a continuation repeats the previous shot's anchor.
        yield from frames[1 if i else 0:]
        anchor = frames[-1].copy()
        del frames


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as e:
            raise RuntimeError("Install FFmpeg with libx264 or imageio-ffmpeg") from e
    return exe


def encode(frames, path, plan):
    w, h = plan["width"], plan["height"]
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(plan["fps"]), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-y", str(path)]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            with proc.stdin:
                for frame in frames:
                    if frame.size != (w,h):
                        raise ValueError(f"Wrong frame size {frame.size}, expected {(w,h)}")
                    proc.stdin.write(frame.convert("RGB").tobytes())
                    count += 1
        except BrokenPipeError as e:
            raise RuntimeError("FFmpeg stopped. Check its error output and libx264 support.") from e
    if proc.returncode or not count:
        raise RuntimeError("MP4 encoding failed")
    return count


def generate(job: Job, output, *, overwrite=False):
    """Render to a new PNG or MP4 and return a JSON-serializable generation record."""
    plan = job.plan()
    path = Path(output)
    suffix = ".png" if job.mode == "image" else ".mp4"
    if path.suffix.lower() != suffix:
        raise ValueError(f"Output must end in {suffix}")
    meta = path.with_suffix(suffix+".json")
    if job.reference and Path(job.reference).resolve() == path.resolve():
        raise ValueError("Use a different output from the input")
    if not overwrite and (path.exists() or meta.exists()):
        raise FileExistsError("Output or metadata exists. Choose another name or use --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/("render"+suffix)
        frames = samples(job, plan)
        if job.mode == "image":
            next(frames).save(staged)
            frames.close()
            count = 1
        else:
            count = encode(frames, staged, plan)
        versions = {}
        for name in ("numpy", "pillow", "diffusers", "torch", "transformers"):
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                pass
        record = dict(job=asdict(job), model=MODELS[job.engine], settings=plan,
                      total_frames=count, elapsed_seconds=round(time.perf_counter()-start, 3),
                      packages=versions)
        sidecar = Path(tmp)/"settings.json"
        sidecar.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8")
        staged.replace(path)
        sidecar.replace(meta)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("image","video"))
    p.add_argument("prompt")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--engine", choices=MODELS, default="tide")
    p.add_argument("--reference", help="Local image for animate, center-cropped to fit")
    p.add_argument("--next", dest="followups", action="append", default=[], help="Continue animate with another prompt")
    p.add_argument("--size", metavar=("WIDTH","HEIGHT"), type=int, nargs=2)
    p.add_argument("--seed", type=int, default=7)
    for name in ("fps","frames","steps"):
        p.add_argument("--"+name, type=int)
    p.add_argument("--negative", default="")
    for name in ("offload","offline","overwrite"):
        p.add_argument("--"+name, action="store_true")
    values = vars(p.parse_args())
    output = values.pop("output")
    overwrite = values.pop("overwrite")
    try:
        info = generate(Job(**values), output, overwrite=overwrite)
    except (ValueError, OSError, RuntimeError) as e:
        p.exit(1, f"Generation failed: {e}\n")
    print(f"{info['model']} | {info['total_frames']} frame(s) | {info['elapsed_seconds']} s | {output}")


if __name__ == "__main__":
    main()
