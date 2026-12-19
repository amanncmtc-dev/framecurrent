"""Run with python -m unittest -v. No GPU, network or pretrained downloads."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from PIL import Image

import framecurrent as fc
import tide


class TideTests(unittest.TestCase):
    def test_weights(self):
        with np.load(tide.WEIGHTS, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), set(tide.SHAPES))
            for basis in archive.values():
                self.assertEqual(basis.shape, (19,12,64,6))
                self.assertTrue(np.isfinite(basis).all())

    def test_retraining(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"new.npz"
            tide.train(path, count=32, rank=4)
            self.assertEqual(tide.Tide("orbit", checkpoint=path).track.shape,(12,64,6))

    def test_loop_closure_and_nonstatic_motion(self):
        for shape in tide.SHAPES:
            model = tide.Tide(shape)
            first, mid, last = [np.array(model.frame(t,160,96)) for t in (0,.5,1)]
            np.testing.assert_array_equal(first,last)
            self.assertGreater(np.abs(first.astype(float)-mid).mean(), 1)

    def test_seed(self):
        def render(seed):
            return np.array(tide.Tide("halo jade",seed).frame(0,96,128))
        np.testing.assert_array_equal(render(11),render(11))
        self.assertFalse(np.array_equal(render(12),render(11)))

    def test_unsupported_prompt(self):
        with self.assertRaises(ValueError):
            tide.Tide("a river through the mountains")

    def test_image_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"out.png"
            job = fc.Job("image","silk",size=(160,96))
            fc.generate(job,path)
            with Image.open(path) as im:
                self.assertEqual(im.size,(160,96))
            self.assertEqual(json.loads(Path(str(path)+".json").read_text())["model"], "Tide v1")
            with self.assertRaises(FileExistsError):
                fc.generate(job,path)

    def test_mp4_decodes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"clip.mp4"
            info = fc.generate(fc.Job("video","orbit",size=(160,96),frames=8,fps=8),out)
            self.assertEqual(info["total_frames"],8)
            raw = subprocess.check_output([fc.ffmpeg(),"-v","error","-i",str(out),
                                           "-f","rawvideo","-pix_fmt","rgb24","-"])
            self.assertEqual(len(raw),8*160*96*3)

    def test_failed_render_leaves_no_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                fc.generate(fc.Job("image","water"),Path(d)/"broken.png")
            self.assertFalse(list(Path(d).iterdir()))


class AdapterTests(unittest.TestCase):
    """Contract tests using in-memory pipeline doubles, not GPU inference."""
    def test_reject_invalid_jobs(self):
        for job in [fc.Job("image","dog","wan14"), fc.Job("video","dog","animate"),
                    fc.Job("video","dog","wan5",frames=52),fc.Job("video","x","wan5",size=(1280,720)),
                    fc.Job("video","dog","wan14",fps=0),fc.Job("image","halo",frames=5),
                    fc.Job("video","dog","z"),fc.Job("image","halo",size=(99,99)),
                    fc.Job("video","dog","wan14",followups=("more",))]:
            with self.subTest(job=job), self.assertRaises(ValueError):
                job.plan()

    @patch("framecurrent.load_gpu")
    def test_wan_text_video(self, load):
        pipe = MagicMock()
        load.return_value = pipe, MagicMock()
        pipe.return_value.frames = [[Image.new("RGB",(128,96))]*5]
        for engine in ("wan5","wan14"):
            job = fc.Job("video","snowfall",engine,frames=5,size=(128,96))
            self.assertEqual(len(list(fc.samples(job,job.plan()))),5)
            kwargs = pipe.call_args.kwargs
            self.assertEqual(kwargs["num_frames"],5)
            self.assertEqual("guidance_scale_2" in kwargs,engine=="wan14")
            self.assertNotIn("image",kwargs)

    @patch("framecurrent.load_gpu")
    def test_animate_continuation(self, load):
        pipe = MagicMock()
        load.return_value = pipe, MagicMock()
        def shot(**kwargs):
            self.assertEqual(kwargs["image"].size,(128,96))
            start = kwargs["image"].getpixel((0,0))[0]
            return SimpleNamespace(frames=[[Image.new("RGB",(128,96),(start+i,0,0)) for i in range(5)]])
        pipe.side_effect = shot
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d)/"anchor.png"
            Image.new("RGB",(64,64)).save(ref)
            job = fc.Job("video","start","animate",size=(128,96),frames=5,
                         reference=str(ref),followups=("continue",))
            frames = list(fc.samples(job, job.plan()))
            self.assertEqual([f.getpixel((0,0))[0] for f in frames],list(range(9)))

    @patch("framecurrent.load_gpu")
    def test_z_turbo(self, load):
        pipe = MagicMock()
        load.return_value = pipe, MagicMock()
        pipe.return_value.images = [Image.new("RGB",(128,128))]
        job = fc.Job("image","landscape","z",size=(128,128))
        self.assertEqual(next(fc.samples(job, job.plan())).size,(128,128))
        self.assertEqual(pipe.call_args.kwargs["guidance_scale"],0)
        self.assertEqual(pipe.call_args.kwargs["num_inference_steps"],9)


if __name__ == "__main__":
    unittest.main()
