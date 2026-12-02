"""Synthetic check: a 4 x 3 grid of walls must give the right number of fields and lines."""
import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boundary.config import Cfg
from boundary.raster import Scene
from boundary.vectorize import vectorize


def make_scene(H=600, W=800, gsd=0.125):
    tr = rasterio.Affine(gsd, 0, 500000, 0, -gsd, 9000000)
    return Scene(np.zeros((H, W, 3), np.uint8), np.ones((H, W), bool), tr,
                 rasterio.crs.CRS.from_epsg(21036), 8)


def test_grid():
    s = make_scene()
    prob = np.zeros(s.shape, np.float32)
    ys = [50, 200, 350, 500]           # 4 horizontal walls -> 3 rows of fields
    xs = [60, 240, 420, 600, 760]      # 5 vertical walls -> 4 columns
    for y in ys:
        prob[y - 3:y + 4, xs[0]:xs[-1] + 1] = 0.9
    for x in xs:
        prob[ys[0]:ys[-1] + 1, x - 3:x + 4] = 0.9
    prob[200 - 3:200 + 4, 300:306] = 0.0   # a 0.75 m gap: must still close the field
    v = Cfg(threshold=0.5, low_threshold=0.3, min_line_m=2.0, spur_m=0.8, simplify_m=0.1,
            close_gap_m=1.2, min_field_m2=4.0)
    walls, fields, mask = vectorize(prob, s, v, log=lambda m: None)
    assert len(fields) == 12, len(fields)
    a = fields.area.values
    assert np.allclose(np.median(a), (150 * 0.125) * (180 * 0.125), rtol=0.1), np.median(a)
    tot = walls.length.sum()
    expect = (4 * (700) + 5 * 450) * 0.125
    assert abs(tot - expect) / expect < 0.08, (tot, expect)


if __name__ == "__main__":
    test_grid()
    print("ok")
