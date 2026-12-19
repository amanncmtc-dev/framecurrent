"""Tide • a trainable generative model for looping light sculptures.

Train a class-conditional low-rank Gaussian on periodic 3D ribbon trajectories.
The decoder projects the sampled surface as additive, light-emitting filaments.
"""
import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter

WEIGHTS = Path(__file__).with_name("tide.npz")
SHAPES = ("silk", "halo", "orbit")
PALETTES = {
    "lagoon": ("05091b", "284bff", "19f0e7", "d9fcff"),
    "ember": ("11051b", "c50747", "ff5315", "ffe884"),
    "iris": ("080421", "5620ed", "fc269c", "ffe1bc"),
    "jade": ("031410", "027773", "58ef8c", "faff9a"),
    "opal": ("09092c", "545aff", "ff525c", "fff5d8"),
}
TAU = 2 * np.pi


def example(shape, rng):
    """Synthesize one training trajectory: [time, strand position, center + span]."""
    u = np.linspace(-np.pi, np.pi, 64)[None, :]
    t = (np.arange(12) * TAU / 12)[:, None]
    a, b, c, d, e, f = rng.uniform(-1, 1, 6)
    wave = np.sin((2 + a * .35) * u + t + b)
    twist = (1.55 + c * .38) * u + t + d * .7 + .6 * wave
    if shape == "silk":
        x = .45 * u + .04 * wave
        y = (.29 + a * .10) * np.sin(1.31 * u + b + .52 * np.sin(t)) + .09 * wave
        z = .28 * np.cos(u - t + b)
        width = .35 + .11 * np.cos(1.7 * u + t + f)
        dx = width * .36 * np.sin(twist + .4)
        dy = width * np.cos(twist)
        dz = width * np.sin(twist)
    elif shape in ("halo", "orbit"):
        # A rippling circle or a three-lobed torus knot.
        k = 1 if shape == "halo" else 2
        theta = k * u + .14 * np.sin(t + a) + c * .26
        ripple = 3 * u + t + b
        r = .63 + .06 * e + (.09 if k == 1 else .215) * np.cos(ripple)
        x = r * np.cos(theta)
        y = r * np.sin(theta) * (.88 + .1 * a)
        z = .28 * np.sin(ripple) + .09 * np.sin(u - t)
        angle = 3 * u - t + f + .44 * np.sin(2 * u + t + d)
        width = (.25 if k == 1 else .155) * (1 + .36 * np.cos(2 * u + t + b))
        dx = width * np.cos(angle) * np.cos(theta)
        dy = width * np.cos(angle) * np.sin(theta)
        dz = width * np.sin(angle)
    else:
        raise ValueError(shape)
    return np.stack((x, y, z, dx, dy, dz), axis=-1)


def train(path, count=384, rank=18, seed=1701):
    """Fit by dual PCA. Store principal directions scaled by sample standard deviation."""
    rng = np.random.default_rng(seed)
    params = {}
    for shape in SHAPES:
        data = np.stack([example(shape, rng) for _ in range(count)])
        mean = data.mean(0)
        centered = (data - mean).reshape(count, -1)
        values, vectors = np.linalg.eigh(centered @ centered.T)
        modes = vectors[:, -rank:].T @ centered / np.sqrt(count - 1)
        # Canonicalize eigenvector sign for more stable seeded retraining.
        sign = np.sign(modes[np.arange(rank), np.abs(modes).argmax(1)])
        modes *= sign[:, None]
        fraction = values[-rank:].sum() / values.sum()
        print(f"{shape}: {fraction:.3%} training variance retained")
        params[shape] = np.concatenate([mean[None], modes.reshape(rank, *mean.shape)]).astype("f4")
    np.savez_compressed(path, **params)


def interpolate(a, positions, periodic):
    """Catmull-Rom spline for smooth looping motion and continuous spatial curves."""
    n = len(a)
    i = np.floor(positions).astype(int)
    offsets = i[:, None] + np.arange(-1, 3)
    idx = offsets % n if periodic else offsets.clip(0, n - 1)
    p, q, r, s = (a[idx[:, j]] for j in range(4))
    w = (positions - i).astype("f4").reshape((-1,) + (1,) * (a.ndim - 1))
    return q + .5 * w * (r - p + w * (2*p - 5*q + 4*r - s + w * (3*(q-r) + s-p)))


class Tide:
    """Sample once. Render arbitrary timestamps in turns, where 1.0 equals 0.0."""
    def __init__(self, prompt, seed=7, checkpoint=WEIGHTS):
        tags = re.findall("[a-z]+", prompt.lower())
        self.shape = next((w for w in tags if w in SHAPES), None)
        if not self.shape:
            raise ValueError("Tide needs one of: silk, halo, orbit. Use the GPU backend for free text.")
        self.palette = next((w for w in tags if w in PALETTES), "lagoon")
        self.direction = -1 if "reverse" in tags else 1
        rng = np.random.default_rng(seed)
        with np.load(checkpoint, allow_pickle=False) as weights:
            basis = weights[self.shape]
        latent = rng.normal(size=len(basis)-1).clip(-2, 2).astype("f4")
        self.track = basis[0] + np.einsum("i,ijkl->jkl", latent, basis[1:])
        self.phase = rng.random()
        self.color = np.array([list(bytes.fromhex(c)) for c in PALETTES[self.palette]], "f4")

    def frame(self, turn, width, height):
        t = (self.direction * turn + self.phase) % 1
        cp = interpolate(self.track, np.array([t * len(self.track)]), True)[0]
        n = max(width, height) * (3 if self.shape == "silk" else 6)
        u = np.linspace(0, 1, n, dtype="f4")
        points = interpolate(cp, u * (len(cp)-1), False)
        # Filaments are virtual light sources. Depth affects projection and radiance.
        x, y, z, dx, dy, dz = points.T
        closed = self.shape != "silk"
        scale = min(width, height) * .48 if closed else max(width*.405, height*.38)
        angle = -.24 if width >= height else .97
        if closed:
            angle = .3 * np.sin(TAU * t)
        ca, sa = np.cos(angle).astype("f4"), np.sin(angle).astype("f4")
        strands = max(120, int(min(width, height) * .41))
        v = np.linspace(-1, 1, strands, dtype="f4")[:, None]
        power = .09 + .4 * np.cos(18*v)**8 + .60 * np.cos(78*v)**12 + 1.3 * np.abs(v)**24
        hue = np.clip(.48 + .34*v + .26*np.sin(TAU*(u-t)), 0, 1)
        palette = self.color[1:] / 255
        # Bound scratch memory by projecting strips of the surface.
        canvas = np.zeros((height * width, 3), dtype="f4")
        for start in range(0, strands, 48):
            sl = slice(start, start+48)
            a = v[sl]
            bend = .045 * (1-a*a) * np.sin(TAU*(u*3+t) + 4*a)
            xx, yy, zz = x + a*dx, y + a*dy + bend, z + a*dz
            camera = 1 / (1 - .33 * zz)
            px = width/2 + scale * camera * (xx*ca - yy*sa)
            py = height/2 + scale * camera * (xx*sa + yy*ca)
            ix, iy = np.floor(px).astype("i"), np.floor(py).astype("i")
            valid = (ix >= 0) & (ix < width-1) & (iy >= 0) & (iy < height-1)
            ix0, iy0 = ix[valid], iy[valid]
            fx, fy = px[valid]-ix0, py[valid]-iy0
            offset = iy0 * width + ix0
            lum = power[sl] * camera**3 * (1 + .37*np.sin(TAU*(3*u-t)+4*a))
            mix = hue[sl][valid, None]
            rgb = (1-mix)**2*palette[0] + 2*mix*(1-mix)*palette[1] + mix**2*palette[2]
            rgb = rgb**2.1 * lum[valid, None] * (.34 if closed else .52)
            for shift, weight in ((0,(1-fx)*(1-fy)), (1,fx*(1-fy)),
                                  (width,(1-fx)*fy), (width+1,fx*fy)):
                for channel in range(3):
                    canvas[:, channel] += np.bincount(offset+shift,
                        weights=rgb[:, channel]*weight, minlength=height*width)
        glow = 1 - np.exp(-canvas.reshape(height, width, 3))
        light = Image.fromarray(np.uint8(glow * 255))
        bloom = np.asarray(light.filter(ImageFilter.GaussianBlur(min(width,height)*.035)))
        pixels = self.color[0] + glow*212 + bloom*.53
        return Image.fromarray(np.uint8(pixels.clip(0, 255)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tide from synthetic motion data")
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    train(args.out, seed=args.seed)
