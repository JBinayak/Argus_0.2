"""Guard interval edges, pixel preservation and performance-level split isolation."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import av
from PIL import Image
from pilot_adjudication import ROOT
from prepare_text_clean_pilot import ClipWriter, check_splits, contains_frame, load_inputs, mask_image


class PreparationTests(unittest.TestCase):
    def test_half_open_interval_at_native_frame_boundary(self):
        self.assertFalse(contains_frame(Fraction(1000,100),10.01,10.02))
        self.assertTrue(contains_frame(Fraction(1001,100),10.01,10.02))
        self.assertFalse(contains_frame(Fraction(1002,100),10.01,10.02))
        self.assertTrue(contains_frame(Fraction(1001,30000),.03,.04))

    def test_black_mask_preserves_every_other_pixel_and_does_not_mutate_source(self):
        image = Image.new('RGB',(10,8))
        image.putdata([(i+1,i+2,i+3) for i in range(80)])
        before = image.tobytes()
        masked = mask_image(image,[(2,1,5,4),(4,3,7,6)])
        self.assertEqual(image.tobytes(),before)
        for y in range(8):
            for x in range(10):
                inside = 2<=x<5 and 1<=y<4 or 4<=x<7 and 3<=y<6
                self.assertEqual(masked.getpixel((x,y)),(0,0,0) if inside else image.getpixel((x,y)))
        with self.assertRaisesRegex(ValueError,'outside'):
            mask_image(image,[(0,0,11,8)])

    def test_split_rejects_derivatives_from_training_performance(self):
        recipe, rows = load_inputs(check_sources=False)
        bad = copy.deepcopy(rows)
        bad[0]['split'] = 'validation_development'
        bad[0]['training_approved'] = False
        with self.assertRaisesRegex(ValueError,'crosses'):
            check_splits(bad,recipe['groups'])
        alias = copy.deepcopy(recipe['groups'])
        alias[-1]['original_sha256'] = alias[0]['original_sha256']
        with self.assertRaisesRegex(ValueError,'repeated'):
            check_splits(rows,alias)
        bad = copy.deepcopy(rows)
        next(r for r in bad if r['split']=='test_reserved')['training_approved'] = True
        with self.assertRaisesRegex(ValueError,'cannot be training'):
            check_splits(bad,recipe['groups'])

    def test_lossless_roundtrip_with_fractional_cadence_and_nonzero_source_clock(self):
        rate = Fraction(30000,1001)
        row = {'id':'probe','split':'train_development','mask_profile':'probe',
               'start_seconds':10.02,'end_seconds':11.21}
        profile = {'resolution':[128,96],'boxes':[[0,80,128,96]]}
        (ROOT/'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            output = Path(tmp)/'probe.mp4'
            writer = ClipWriter(row,profile,rate,(128,96),output,[])
            originals = []
            for i in range(40):
                image = Image.new('RGB',(128,96),(i+3,100+i,240-i))
                frame = av.VideoFrame.from_image(image)
                frame.pts, frame.time_base = 300000+i*1001, Fraction(1,30000)
                if contains_frame(frame.pts*frame.time_base,10.02,11.21):
                    writer.add(frame,i)
                    originals.append(image)
            metadata = writer.close()
            self.assertEqual(metadata['frame_count'],36)
            audit = json.loads(output.with_suffix('.frames.json').read_text())
            self.assertEqual([a['source_index'] for a in audit],list(range(1,37)))
            with av.open(str(output)) as container:
                self.assertEqual(len(container.streams),1)
                decoded = list(container.decode(video=0))
            self.assertEqual(len(decoded),36)
            for i,(frame,original) in enumerate(zip(decoded,originals)):
                self.assertEqual(frame.pts*frame.time_base,Fraction(i,rate))
                actual = frame.to_image()
                self.assertEqual(actual.crop((0,0,128,80)).tobytes(),original.crop((0,0,128,80)).tobytes())
                self.assertIsNone(actual.crop((0,80,128,96)).getbbox())


if __name__ == '__main__':
    unittest.main()
