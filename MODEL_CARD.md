# Tide v1 · Model card

Tide generates abstract, time-periodic 3D light ribbons. A single latent draw defines a complete loop. Sample that same draw at phase zero for a still image, or at evenly spaced phases for a video. It is intended for motion backdrops, cover artwork, generative design and studying small generative models.

## What the weights contain

The MIT-licensed [checkpoint](tide.npz) holds three float32 arrays called `silk`, `halo` and `orbit`. Each has shape (19, 12, 64, 6). The first entry is a mean trajectory. The next 18 entries are the leading principal directions of the corresponding training set, scaled by their sample standard deviations. There are 262,656 stored floating-point values in total. The model has no tokenizer or neural language encoder.

Each training example contains 12 phases of a loop. At each phase, 64 control points encode a 3D position and a 3D half-width vector. The two vectors define a ribbon in space. The procedural training generator in [tide.py](tide.py) creates 384 examples of each shape using seed 1701. Training uses no downloaded artwork, human subjects or proprietary footage.

For a shape, the model samples 18 independent standard normal coordinates, clipped to ±2, and adds their weighted principal directions to the class mean. A periodic cubic spline interpolates time. Another spline interpolates strand position. A deterministic renderer projects the resulting filaments with perspective, additive light accumulation and bloom. Shape selection, palette and reversal are keyword controls. The geometry and motion vary with the learned basis and sampled seed. Colour and rendering are hand-designed.

## Train and inspect

Run from a source checkout with NumPy and Pillow installed.

```bash
python tide.py --seed 1701 --out retrained.npz
python -m unittest -v
```

```python
from framecurrent import Tide
model = Tide("halo jade", seed=17, checkpoint="retrained.npz")
model.frame(0.35, 1024, 1024).save("study.png")
```

Omitting `--out` during training replaces the bundled checkpoint. The training script prints the fraction of variance captured on its synthetic training set. That figure describes compression of control trajectories, not visual quality. Numerical libraries can differ in eigensolver details. Keep the released weights and package versions for closest reproduction.

## Measured behaviour

On a CPU-only Linux environment using Python 3.12, NumPy 2.3.5 and Pillow 13.0.0, one run of `orbit iris` with seed 7 produced a four-second, 96-frame, 960 × 540 H.264 clip at 24 fps in about 21 seconds including encoding. A 1600 × 900 still using `silk lagoon` took about 0.7 seconds. These are single-run observations. Hardware, output dimensions and encoding matter.

Tests check exact loop closure at phases zero and one, changes during the loop, deterministic output for a fixed seed, retraining, file validation and MP4 decoding. The learned representation covers only these synthetic forms. It cannot synthesize realistic people, locations, dialogue, audio or arbitrary scenes. Thin filaments can alias, bright folds can clip, and some shapes extend outside the frame.

## Comparing general video generators

Use Wan outputs for general-scene comparisons. No comparative scores are claimed for this release. Open [compare.html](compare.html) locally, select two playable files from the same prompt, rate each criterion, then reveal their identities. The page randomizes left/right order and exports JSON locally. File selection by the same reviewer can still introduce bias. Have a different person prepare the files and remove identifying labels where permitted.

A useful first evaluation covers these prompt families.

| Scene | Prompt | Inspect |
| --- | --- | --- |
| Product | A brushed steel watch rotates one full turn on a velvet pedestal. A narrow reflection crosses the glass. | Dial geometry, reflections |
| Action | A red ball drops, bounces twice on a wooden floor and rolls left. Locked camera. | Contacts, bounce count, direction |
| Travel | A continuous forward tracking shot through a snowy cedar forest at sunrise. A distant green cabin appears. | Parallax, depth, scene stability |
| Hands | Close-up of a potter folding wet clay over itself on a spinning wheel. | Anatomy, contact, material response |
| Occlusion | A yellow tram passes behind a stone arch and emerges on the right. | Identity after occlusion, direction |
| Camera | A slow clockwise orbit around a stationary blue bicycle in a courtyard. | Spokes, camera path, background |

Generate three samples per prompt and model with comparable duration, framing and resolution. Keep failures and report their rate. Save the exact model versions, settings, elapsed time, compute cost and any prompt rewriting. Use at least three independent reviewers per pair and report wins, ties and losses by criterion. Compare each commercial model separately. Only use clips you are allowed to evaluate. No commercial account, API or competitor footage is included.
