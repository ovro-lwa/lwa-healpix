"""Tests for lwa_healpix.hips."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from conftest import _make_lwa_fits

from lwa_healpix.hips import (
    _car_header_for_nside,
    _percentile_pixel_cut,
    _properties_with_percentile_cuts,
    fits_to_hips,
    fits_to_hips_cube,
    healpix_to_hips,
    upgrade_hips,
    upgrade_hips3d,
)
from lwa_healpix.hips_moc import C_LIGHT_M_S, wavelength_range_from_freq


# ---------------------------------------------------------------------------
# _car_header_for_nside
# ---------------------------------------------------------------------------


class TestCarHeaderForNside:
    def test_pixel_scale_matches_nside(self):
        nside = 512
        header = _car_header_for_nside(nside)
        expected_scale = np.degrees(np.sqrt(4 * np.pi / (12 * nside**2)))
        assert abs(header["CDELT2"] - expected_scale) < 0.01 * expected_scale

    def test_galactic_ctypes(self):
        header = _car_header_for_nside(64, coord_frame="galactic")
        assert header["CTYPE1"] == "GLON-CAR"
        assert header["CTYPE2"] == "GLAT-CAR"

    def test_equatorial_ctypes(self):
        header = _car_header_for_nside(64, coord_frame="equatorial")
        assert header["CTYPE1"] == "RA---CAR"
        assert header["CTYPE2"] == "DEC--CAR"

    def test_full_sky_coverage(self):
        header = _car_header_for_nside(128)
        nx, ny = header["NAXIS1"], header["NAXIS2"]
        cdelt = abs(header["CDELT1"])
        assert nx * cdelt >= 359.9
        assert ny * cdelt >= 179.9


class TestPercentilePixelCuts:
    def test_excludes_nonfinite_and_masked_values(self):
        data = np.ma.array(
            [0.0, 1.0, 2.0, 3.0, np.nan, np.inf, 1000.0],
            mask=[False, False, False, False, False, False, True],
        )

        low, high = map(float, _percentile_pixel_cut(data, (25, 75)).split())

        assert low == 0.75
        assert high == 2.25

    def test_rejects_invalid_percentiles(self):
        with np.testing.assert_raises(ValueError):
            _percentile_pixel_cut(np.arange(10), (99, 1))

    def test_explicit_property_overrides_percentiles(self):
        properties = _properties_with_percentile_cuts(
            {"hips_pixel_cut": "-5 20"},
            np.arange(100),
            (1, 99),
        )

        assert properties["hips_pixel_cut"] == "-5 20"


# ---------------------------------------------------------------------------
# healpix_to_hips
# ---------------------------------------------------------------------------


class TestHealpixToHips:
    def test_output_directory_created(self, tmp_path):
        nside = 8
        npix = 12 * nside**2
        healpix_map = np.ones(npix, dtype=np.float32)

        out_dir = tmp_path / "hips_test"
        healpix_to_hips(healpix_map, output_directory=out_dir, threads=False)

        assert out_dir.is_dir()
        assert (out_dir / "properties").exists()
        assert (out_dir / "index.html").exists()
        props = (out_dir / "properties").read_text()
        assert "hips_pixel_cut" in props
        assert _bitpix_from_properties(props) == -32
        index_html = (out_dir / "index.html").read_text()
        assert "../static/aladin.js" in index_html
        assert "<script src=\"https://aladin.cds.unistra.fr" not in index_html

    def test_norder_directories_exist(self, tmp_path):
        nside = 8
        npix = 12 * nside**2
        healpix_map = np.ones(npix, dtype=np.float32)

        out_dir = tmp_path / "hips_norder"
        healpix_to_hips(healpix_map, output_directory=out_dir, threads=False)

        norder_dirs = sorted(out_dir.glob("Norder*"))
        assert len(norder_dirs) >= 1

    def test_equatorial_frame(self, tmp_path):
        nside = 8
        healpix_map = np.ones(12 * nside**2, dtype=np.float32)
        out_dir = tmp_path / "hips_equatorial"
        healpix_to_hips(
            healpix_map,
            coord_frame="equatorial",
            output_directory=out_dir,
            threads=False,
        )
        assert (out_dir / "properties").exists()
        assert (out_dir / "index.html").exists()

    def test_index_has_catalog_overlay(self, tmp_path):
        nside = 8
        out_dir = tmp_path / "hips_catalog"
        healpix_to_hips(
            np.ones(12 * nside**2, dtype=np.float32),
            output_directory=out_dir,
            threads=False,
        )
        index_html = (out_dir / "index.html").read_text()
        assert "../catalogs/catalogs.json" in index_html
        assert 'id="catalogSelect"' in index_html
        assert "<script src=\"https://aladin.cds.unistra.fr" not in index_html

    def test_compress_writes_int16_and_gzip_tiles(self, tmp_path):
        nside = 8
        rng = np.random.default_rng(0)
        healpix_map = rng.normal(size=12 * nside**2).astype(np.float32)
        healpix_map[:50] = np.nan

        float_dir = tmp_path / "hips_float"
        out_dir = tmp_path / "hips_int16"
        healpix_to_hips(healpix_map, output_directory=float_dir, threads=False)
        healpix_to_hips(
            healpix_map, output_directory=out_dir, threads=False, compress=True,
        )

        assert not (tmp_path / "_hips_staging").exists()
        props = (out_dir / "properties").read_text()
        assert _bitpix_from_properties(props) == 16
        assert "hips_pixel_cut" in props
        assert "../catalogs/catalogs.json" in (out_dir / "index.html").read_text()

        float_tiles = sorted(float_dir.glob("Norder*/Dir*/Npix*.fits"))
        tiles = sorted(out_dir.glob("Norder*/Dir*/Npix*.fits"))
        assert [t.relative_to(out_dir) for t in tiles] == [
            t.relative_to(float_dir) for t in float_tiles
        ]
        for tile, float_tile in zip(tiles, float_tiles):
            assert tile.with_name(tile.name + ".gz").is_file()
            with fits.open(tile) as hdul:
                assert hdul[0].header["BITPIX"] == 16
                bscale = hdul[0].header["BSCALE"]
                data = hdul[0].data
            expected = fits.getdata(float_tile)
            np.testing.assert_array_equal(np.isnan(data), np.isnan(expected))
            finite = np.isfinite(expected)
            np.testing.assert_allclose(
                data[finite], expected[finite], atol=0.5 * bscale * 1.001,
            )

    def test_compress_refuses_existing_output(self, tmp_path):
        nside = 8
        out_dir = tmp_path / "hips_exists"
        out_dir.mkdir()
        with pytest.raises(FileExistsError):
            healpix_to_hips(
                np.ones(12 * nside**2, dtype=np.float32),
                output_directory=out_dir,
                threads=False,
                compress=True,
            )
        assert not (tmp_path / "_hips_staging").exists()


# ---------------------------------------------------------------------------
# fits_to_hips
# ---------------------------------------------------------------------------


class TestFitsToHips:
    def test_output_from_array_header(self, tmp_path):
        header = fits.Header()
        header["NAXIS"] = 2
        header["NAXIS1"] = 64
        header["NAXIS2"] = 64
        header["CTYPE1"] = "RA---SIN"
        header["CRPIX1"] = 32.5
        header["CRVAL1"] = 180.0
        header["CDELT1"] = -0.5
        header["CUNIT1"] = "deg"
        header["CTYPE2"] = "DEC--SIN"
        header["CRPIX2"] = 32.5
        header["CRVAL2"] = 34.0
        header["CDELT2"] = 0.5
        header["CUNIT2"] = "deg"

        data = np.ones((64, 64), dtype=np.float32)

        out_dir = tmp_path / "hips_fits"
        fits_to_hips(
            (data, header),
            output_directory=out_dir,
            threads=False,
        )

        assert out_dir.is_dir()
        assert (out_dir / "properties").exists()
        assert (out_dir / "index.html").exists()
        props = (out_dir / "properties").read_text()
        assert "hips_pixel_cut" in props
        assert _bitpix_from_properties(props) == -32
        index_html = (out_dir / "index.html").read_text()
        assert "loadDefaultCuts" in index_html
        assert 'value="magma"' in index_html
        assert "../static/aladin.js" in index_html

    def test_output_from_fits_file(self, tmp_path):
        fpath = _make_lwa_fits(
            tmp_path / "img.fits", 30e6, nx=64, ny=64, pixel_scale=0.5,
        )
        hdu = fits.open(fpath)[0]
        data_2d = hdu.data[0, 0]
        header_2d = fits.Header()
        for key in ("NAXIS1", "NAXIS2", "CTYPE1", "CRPIX1", "CRVAL1",
                     "CDELT1", "CUNIT1", "CTYPE2", "CRPIX2", "CRVAL2",
                     "CDELT2", "CUNIT2"):
            if key in hdu.header:
                header_2d[key] = hdu.header[key]
        header_2d["NAXIS"] = 2

        out_dir = tmp_path / "hips_from_file"
        fits_to_hips(
            (data_2d, header_2d),
            output_directory=out_dir,
            threads=False,
        )

        assert out_dir.is_dir()
        norder_dirs = sorted(out_dir.glob("Norder*"))
        assert len(norder_dirs) >= 1


# ---------------------------------------------------------------------------
# fits_to_hips_cube (HiPS3D)
# ---------------------------------------------------------------------------


class TestFitsToHipsCube:
    def test_hips3d_output_layout(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5, fill_value=1.0),
            _make_lwa_fits(tmp_path / "b.fits", 40e6, nx=32, ny=32, pixel_scale=0.5, fill_value=2.0),
            _make_lwa_fits(tmp_path / "c.fits", 50e6, nx=32, ny=32, pixel_scale=0.5, fill_value=3.0),
        ]
        out_dir = tmp_path / "hips3d"
        fits_to_hips_cube(
            files,
            out_dir,
            tile_size=16,
            tile_depth=4,
            threads=False,
        )

        props_text = (out_dir / "properties").read_text()
        assert "dataproduct_type     = spectral-cube" in props_text
        assert "hips_order_freq" in props_text
        assert "hips_tile_depth      = 4" in props_text
        assert "hips_tile_width      = 16" in props_text
        assert "hips_initial_freq" in props_text
        assert "hips_version         = 1.4" in props_text
        assert "hips_builder         = astropy/reproject via lwa-healpix" in props_text
        assert "obs_description" in props_text
        assert "not built by Hipsgen" in props_text
        assert "obs_restfreq" in props_text
        assert "obs_regime           = Radio" in props_text
        assert "hips_pixel_cut       = 1 3" in props_text
        assert "em_min" in props_text
        assert "em_max" in props_text
        em_min = float(props_text.split("em_min")[1].split("\n")[0].split("=")[1])
        em_max = float(props_text.split("em_max")[1].split("\n")[0].split("=")[1])
        assert em_min < em_max
        assert em_min > 1.0  # tens of MHz band → metres scale

        norder3d = list(out_dir.glob("Norder*_*"))
        assert len(norder3d) >= 1
        assert list(out_dir.rglob("Npix*_*.*")) != []
        assert (out_dir / "Moc.fits").exists()
        assert (out_dir / "index.html").exists()
        index_html = (out_dir / "index.html").read_text()
        assert "HiPS3D" in index_html
        assert "setBaseImageLayer" in index_html
        assert "/static/aladin.js" in index_html
        assert "isSanePixelCut" in index_html

    def test_default_tile_dimensions(self):
        import inspect

        sig = inspect.signature(fits_to_hips_cube)
        assert sig.parameters["tile_size"].default == 256
        assert sig.parameters["tile_depth"].default == 16

    def test_user_properties_override_initial_freq(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5),
            _make_lwa_fits(tmp_path / "b.fits", 40e6, nx=32, ny=32, pixel_scale=0.5),
        ]
        out_dir = tmp_path / "hips3d_custom"
        fits_to_hips_cube(
            files,
            out_dir,
            tile_size=16,
            tile_depth=4,
            threads=False,
            properties={"hips_initial_freq": "99e6", "obs_title": "Test cube"},
        )
        props = (out_dir / "properties").read_text()
        assert "hips_initial_freq    = 99e6" in props
        assert "obs_title            = Test cube" in props

    def test_user_obs_description_not_overwritten(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5),
            _make_lwa_fits(tmp_path / "b.fits", 40e6, nx=32, ny=32, pixel_scale=0.5),
        ]
        out_dir = tmp_path / "hips3d_desc"
        fits_to_hips_cube(
            files,
            out_dir,
            tile_size=16,
            tile_depth=4,
            threads=False,
            properties={"obs_description": "Custom provenance note"},
        )
        props = (out_dir / "properties").read_text()
        assert "obs_description      = Custom provenance note" in props
        assert "not built by Hipsgen" not in props

    def test_upgrade_hips3d_patches_existing(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5),
            _make_lwa_fits(tmp_path / "b.fits", 50e6, nx=32, ny=32, pixel_scale=0.5),
        ]
        out_dir = tmp_path / "hips3d_old"
        fits_to_hips_cube(
            files, out_dir, tile_size=16, tile_depth=4, threads=False,
        )
        props_path = out_dir / "properties"
        old_props = props_path.read_text()
        old_props = old_props.replace(
            "dataproduct_type     = spectral-cube",
            "dataproduct_type     = image",
        )
        props_path.write_text(old_props)
        (out_dir / "index.html").write_text("<html>old 2d viewer</html>")

        upgrade_hips3d(
            out_dir, freq_min_hz=25e6, freq_max_hz=55e6, overwrite=True,
        )

        props = props_path.read_text()
        assert "dataproduct_type     = spectral-cube" in props
        assert "obs_restfreq" in props
        assert (out_dir / "Moc.fits").exists()
        assert "setBaseImageLayer" in (out_dir / "index.html").read_text()
        moc_mtime_after = (out_dir / "Moc.fits").stat().st_mtime

        upgrade_hips3d(
            out_dir, freq_min_hz=25e6, freq_max_hz=55e6, overwrite=True,
        )
        assert (out_dir / "Moc.fits").stat().st_mtime >= moc_mtime_after

        em_min, em_max = wavelength_range_from_freq(25e6, 55e6)
        assert f"em_min               = {em_min}" in props or "em_min" in props

    def test_upgrade_hips3d_no_overwrite_skips_existing_files(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5),
            _make_lwa_fits(tmp_path / "b.fits", 50e6, nx=32, ny=32, pixel_scale=0.5),
        ]
        out_dir = tmp_path / "hips3d_partial"
        fits_to_hips_cube(
            files, out_dir, tile_size=16, tile_depth=4, threads=False,
        )
        custom_index = "<html>custom viewer</html>"
        (out_dir / "index.html").write_text(custom_index)
        props_path = out_dir / "properties"
        props_before = props_path.read_text()
        props_path.write_text(
            props_before.replace(
                "obs_regime           = Radio",
                "obs_regime           = Custom",
            ),
        )
        moc_mtime = (out_dir / "Moc.fits").stat().st_mtime

        upgrade_hips3d(out_dir, freq_min_hz=25e6, freq_max_hz=55e6)

        assert (out_dir / "index.html").read_text() == custom_index
        assert (out_dir / "Moc.fits").stat().st_mtime == moc_mtime
        assert "obs_regime           = Custom" in props_path.read_text()

    def test_finalize_removes_nonsensical_hips_pixel_cut(self, tmp_path):
        files = [
            _make_lwa_fits(tmp_path / "a.fits", 30e6, nx=32, ny=32, pixel_scale=0.5),
            _make_lwa_fits(tmp_path / "b.fits", 50e6, nx=32, ny=32, pixel_scale=0.5),
        ]
        out_dir = tmp_path / "hips3d_cut"
        fits_to_hips_cube(
            files, out_dir, tile_size=16, tile_depth=4, threads=False,
        )
        props_path = out_dir / "properties"
        props_text = props_path.read_text()
        props_path.write_text(
            props_text + "hips_pixel_cut       = -9e+26 7e+26\n",
        )

        upgrade_hips3d(out_dir, freq_min_hz=25e6, freq_max_hz=55e6, overwrite=True)

        props = props_path.read_text()
        assert "hips_pixel_cut" not in props


def _bitpix_from_properties(props_text: str) -> int:
    for line in props_text.splitlines():
        if line.startswith("hips_pixel_bitpix"):
            return int(line.split("=", 1)[1].strip())
    raise AssertionError("hips_pixel_bitpix missing")


# ---------------------------------------------------------------------------
# upgrade_hips (2-D viewer / bitpix patch)
# ---------------------------------------------------------------------------


class TestUpgradeHips:
    def test_fixes_bitpix_and_cdn_index(self, tmp_path):
        nside = 8
        out_dir = tmp_path / "hips_upgrade"
        healpix_to_hips(
            np.ones(12 * nside**2, dtype=np.float32),
            output_directory=out_dir,
            threads=False,
        )

        props_path = out_dir / "properties"
        lines = []
        for line in props_path.read_text().splitlines():
            if line.startswith("hips_pixel_bitpix"):
                lines.append("hips_pixel_bitpix    = -64")
            else:
                lines.append(line)
        props_path.write_text("\n".join(lines) + "\n")
        (out_dir / "index.html").write_text(
            '<script src="https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js"></script>\n',
        )

        upgrade_hips(out_dir)

        props = props_path.read_text()
        assert _bitpix_from_properties(props) == -32
        index_html = (out_dir / "index.html").read_text()
        assert "../static/aladin.js" in index_html
        assert "<script src=\"https://aladin.cds.unistra.fr" not in index_html
