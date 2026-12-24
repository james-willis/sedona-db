# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Tile rows of a TIFF: tiles decoded by codecs hold what GDAL reads."""

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

# Three by two blocks of 64, the last of each cropped by the image's edge.
WIDTH, HEIGHT, BLOCK = 150, 100, 64


def write_tiled(path, dtype="uint8", bands=4, **options):
    pixels = np.random.default_rng(0).integers(0, 200, (bands, HEIGHT, WIDTH))
    pixels = pixels.astype(dtype)
    profile = {"tiled": True, "blockxsize": BLOCK, "blockysize": BLOCK, **options}
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=WIDTH,
        height=HEIGHT,
        count=bands,
        dtype=dtype,
        crs="EPSG:26915",
        transform=rasterio.transform.from_origin(1000, 9000, 2, 2),
        **profile,
    ) as dst:
        dst.write(pixels)
    return pixels


def tile_rows(con, path):
    """Each tile's codec names, and its pixels keyed by its corner."""
    con.read(path, options={"tile": True}).to_view("tiles", overwrite=True)
    table = con.sql(
        "SELECT RS_UpperLeftX(raster) AS x, RS_UpperLeftY(raster) AS y, "
        "raster AS stored, RS_EnsureLoaded(raster) AS loaded FROM tiles"
    ).to_arrow_table()
    rows = {}
    for row in table.to_pylist():
        corner = (int(9000 - row["y"]) // 2, int(row["x"] - 1000) // 2)
        codecs = [c["name"] for c in json.loads(row["stored"].bands[0].codecs)]
        bands = [band.to_numpy() for band in row["loaded"].bands]
        rows[corner] = (codecs, [b.shape for b in bands], np.stack(bands))
    return rows


@pytest.mark.parametrize(
    ("dtype", "options", "codecs"),
    [
        ("uint8", {}, ["bytes"]),
        ("uint8", {"compress": "deflate"}, ["bytes", "numcodecs.zlib"]),
        (
            "uint8",
            {"compress": "deflate", "predictor": 2},
            ["imagecodecs_delta", "bytes", "numcodecs.zlib"],
        ),
        ("uint16", {"compress": "zstd"}, ["bytes", "zstd"]),
        (
            "uint16",
            {"compress": "zstd", "predictor": 2, "endianness": "big"},
            ["imagecodecs_delta", "bytes", "zstd"],
        ),
        ("float32", {"compress": "deflate", "bigtiff": "yes"}, None),
        # No codec here for these: every tile stays with GDAL.
        ("uint8", {"compress": "lzw"}, ["sedona.gdal"]),
        ("float32", {"compress": "deflate", "predictor": 3}, ["sedona.gdal"]),
    ],
)
@pytest.mark.parametrize("interleave", ["pixel", "band"])
def test_tiles_hold_the_pixels_gdal_reads(
    con, tmp_path, dtype, options, codecs, interleave
):
    codecs = codecs or ["bytes", "numcodecs.zlib"]
    pixels = write_tiled(
        tmp_path / "t.tif", dtype=dtype, interleave=interleave, **options
    )
    native = codecs != ["sedona.gdal"]
    if native and interleave == "pixel":
        codecs = ["transpose", *codecs]

    rows = tile_rows(con, tmp_path / "t.tif")
    assert len(rows) == 6
    for (y, x), (actual_codecs, shapes, actual) in rows.items():
        height, width = min(BLOCK, HEIGHT - y), min(BLOCK, WIDTH - x)
        expected = pixels[:, y : y + height, x : x + width]
        whole = width == BLOCK and (height == BLOCK or interleave == "band")
        assert actual_codecs == (codecs if whole else ["sedona.gdal"])
        # One band per chunk: an interleaved tile is one chunk of all samples.
        if native and whole and interleave == "pixel":
            assert shapes == [(4, height, width)]
            actual = actual[0]
        else:
            assert shapes == [(height, width)] * 4
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.dtype(dtype)


def test_single_band_tiles_have_no_band_axis(con, tmp_path):
    pixels = write_tiled(tmp_path / "t.tif", bands=1, compress="deflate")
    codecs, shapes, actual = tile_rows(con, tmp_path / "t.tif")[(0, 0)]
    assert codecs == ["bytes", "numcodecs.zlib"]
    assert shapes == [(BLOCK, BLOCK)]
    np.testing.assert_array_equal(actual[0], pixels[0, :BLOCK, :BLOCK])


def test_tiles_left_out_of_a_sparse_file_are_nodata(con, tmp_path):
    with rasterio.open(
        tmp_path / "t.tif",
        "w",
        driver="GTiff",
        width=128,
        height=64,
        count=1,
        dtype="uint8",
        nodata=7,
        transform=rasterio.transform.from_origin(1000, 9000, 2, 2),
        tiled=True,
        blockxsize=64,
        blockysize=64,
        sparse_ok=True,
    ) as dst:
        window = rasterio.windows.Window(64, 0, 64, 64)
        dst.write(np.full((1, 64, 64), 3, "uint8"), window=window)
    rows = tile_rows(con, tmp_path / "t.tif")
    assert rows[(0, 0)][0] == rows[(0, 64)][0] == ["bytes"]
    assert (rows[(0, 0)][2] == 7).all()
    assert (rows[(0, 64)][2] == 3).all()


def test_functions_reading_pixels_through_gdal_load_tiles(con, tmp_path):
    pixels = write_tiled(tmp_path / "t.tif", compress="deflate", interleave="band")
    con.read(tmp_path / "t.tif", options={"tile": True}).to_view("t", overwrite=True)
    first = "FROM t WHERE RS_UpperLeftX(raster) = 1000 AND RS_UpperLeftY(raster) = 9000"
    tiff = con.sql(f"SELECT RS_AsGeoTiff(raster) {first}").item()
    with rasterio.MemoryFile(tiff) as file, file.open() as src:
        np.testing.assert_array_equal(src.read(), pixels[:, :BLOCK, :BLOCK])
    assert con.sql(f"SELECT RS_Polygonize(raster, 1) {first}").item()


def test_mixed_layouts_agree_through_a_view(con, tmp_path):
    """A table of tiles in each file's own layout, and a view giving every
    tile four `[y, x]` bands."""
    pixels = write_tiled(tmp_path / "a.tif", compress="deflate", interleave="pixel")
    write_tiled(tmp_path / "b.tif", compress="deflate", interleave="band")
    con.read(tmp_path, format="tif", options={"tile": True}).to_view(
        "t", overwrite=True
    )
    con.sql("SELECT RS_AsStruct(raster) AS s FROM t").to_view("stored", overwrite=True)
    # The filters alone do not keep RS_DimToBand from tiles with no band axis:
    # a predicate on the view may run it before them. A null tile is safe.
    interleaved = "array_length(s['bands'][1]['dim_names']) = 3"
    con.sql(
        f"SELECT RS_DimToBand(RS_FromStruct(CASE WHEN {interleaved} THEN s END), 'band') "
        f"AS rast FROM stored WHERE {interleaved} "
        f"UNION ALL SELECT RS_FromStruct(s) FROM stored WHERE NOT ({interleaved})"
    ).to_view("coherent", overwrite=True)
    table = con.sql(
        "SELECT RS_NumBands(rast) AS n, RS_Value(rast, 1, 1, 1) AS first, "
        "RS_Value(rast, 1, 1, 4) AS last FROM coherent "
        "WHERE RS_UpperLeftX(rast) = 1000 AND RS_UpperLeftY(rast) = 9000"
    ).to_pandas()
    assert table["n"].tolist() == [4, 4]
    assert table["first"].tolist() == [pixels[0, 0, 0]] * 2
    assert table["last"].tolist() == [pixels[3, 0, 0]] * 2
