"""
A typed flying height for raw frames whose EXIF has GPS but no height above
ground (Nathan, 2026-11-18: a Phase One P5-GS128 frame -- GPSAltitude 333 m
above the ellipsoid, no RelativeAltitude -- alone in its folder, so there was
no overlapping frame to measure its ground size from, and Find canopy could
not locate it).

The height sets the frame's ground size (GSD = height x sensor width /
(focal x width)), which is the scale the finder's 0.7-1.4 scale scan starts
from; it is stored per folder in the shared EXIF cache, never next to the
images.
"""
import os

import pytest

from .. import canopy_finder as CF
from .. import canopy_finder_meta as M

pytestmark = [pytest.mark.io]

META = {"lat": 9.156091578994097, "lon": -79.85073234099994, "alt_abs": 333.03, "alt_rel": None,
        "focal": 80.0, "focal35": 61.0, "fp_xres": 2898.550724637681, "fp_unit": 3.0, "track": 91.3,
        "yaw": None, "model": "P5-GS128", "w": None, "h": None}
W, H = 13468, 9564


@pytest.fixture
def phase_one(tmp_path, monkeypatch):
    frame = tmp_path / "flight" / "P0194857.jpg"
    frame.parent.mkdir()
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    old = M._SHARED_DIR
    M.set_shared_cache_dir(str(tmp_path / "cache"))
    monkeypatch.setattr(M, "get_meta", lambda p, full=True: dict(META))
    monkeypatch.setattr(M, "image_size", lambda p: (W, H))
    monkeypatch.setattr(CF, "calibrate_frame", lambda p, *a, **k: None)
    monkeypatch.setattr(CF, "_borrowed_calibration", lambda p, *a, **k: None)
    yield str(frame)
    M.set_shared_cache_dir(old)


def test_without_a_height_the_frame_is_not_located(phase_one):
    g = CF._base_frame(phase_one)
    assert g.kind == "pixel" and not g.located
    assert "no height above ground" in g.note


def test_a_typed_height_locates_it_at_the_camera_scale(phase_one, tmp_path):
    M.put_typed_height(os.path.dirname(phase_one), 190.0)
    assert M.typed_height(phase_one) == 190.0
    g = CF._base_frame(phase_one)
    assert g.kind == "exif" and g.located
    assert "flying height typed: 190 m" in g.note
    sw = M.sensor_width_mm(META, W)                      # 46.46 mm: 13468 px of 3.45 um
    want = 190.0 * sw / (80.0 * W)
    got = min(CF.gsd_m(g, W / 2.0, H / 2.0))
    assert got == pytest.approx(want, rel=0.01)
    lat, lon = CF.crown_latlon(g, [W / 2.0, H / 2.0])
    assert lat == pytest.approx(META["lat"], abs=1e-6) and lon == pytest.approx(META["lon"], abs=1e-6)
    # stored in the shared cache folder, not next to the images
    assert not [n for n in os.listdir(os.path.dirname(phase_one)) if n != "P0194857.jpg"]
    assert os.listdir(str(tmp_path / "cache"))
    # cleared with 0
    M.put_typed_height(os.path.dirname(phase_one), 0)
    assert M.typed_height(phase_one) is None


def test_a_ground_elevation_gives_each_frame_its_own_height(phase_one):
    """Nathan, 2026-11-20: frames flown at different GPS altitudes (333 m and
    348 m) each get their own height from one typed ground elevation."""
    M.put_ground_elevation(os.path.dirname(phase_one), 190.0)
    assert M.typed_height(phase_one) == pytest.approx(333.03 - 190.0)
    assert M.typed_setting(os.path.dirname(phase_one)) == ("ground", 190.0)
    g = CF._base_frame(phase_one)
    assert g.located and "ground elevation typed: 190 m (height 143 m)" in g.note
    sw = M.sensor_width_mm(META, W)
    assert min(CF.gsd_m(g, W / 2.0, H / 2.0)) == pytest.approx(143.03 * sw / (80.0 * W), rel=0.01)
    # a ground above the camera is no height
    M.put_ground_elevation(os.path.dirname(phase_one), 400.0)
    assert M.typed_height(phase_one) is None
    M.put_ground_elevation(os.path.dirname(phase_one), None)
    assert M.typed_height(phase_one) is None


def test_a_frame_with_its_own_height_ignores_the_typed_one(phase_one, monkeypatch):
    M.put_typed_height(os.path.dirname(phase_one), 500.0)
    monkeypatch.setattr(M, "get_meta", lambda p, full=True: dict(META, alt_rel=120.0))
    g = CF._base_frame(phase_one)
    assert "typed" not in (g.note or "")
    sw = M.sensor_width_mm(META, W)
    assert min(CF.gsd_m(g, W / 2.0, H / 2.0)) == pytest.approx(120.0 * sw / (80.0 * W), rel=0.01)
