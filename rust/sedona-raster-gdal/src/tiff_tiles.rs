// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! The tiles of a TIFF as chunk references: each tile's byte range, and the
//! Zarr v3 codecs that decode it.
//!
//! GDAL reports where the tiles are, but not everything about how they are
//! encoded: a big-endian file looks like a little-endian one. So the encoding
//! is read from the first image directory of the file itself ([`TiffImage`]),
//! and a file with anything this module does not know keeps its
//! `sedona.gdal` bands.

use datafusion_common::Result;
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use sedona_gdal::dataset::Dataset;
use sedona_raster::error::RasterResultExt;
use sedona_schema::raster::BandDataType;
use serde_json::{Value, json};

/// Bytes read from the start of a file, and of its first directory when that
/// is further in. A COG's first directory follows its header.
const PREFIX_BYTES: u64 = 16 * 1024;

/// How the first image of a TIFF is laid out and encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TiffImage {
    little_endian: bool,
    /// Offset of the directory, which GDAL reports for the image it opened.
    directory: u64,
    compression: u64,
    predictor: u64,
    fill_order: u64,
    planar_config: u64,
    samples_per_pixel: u64,
    tile_width: u64,
    tile_height: u64,
}

struct Header {
    little_endian: bool,
    big_tiff: bool,
    directory: u64,
}

fn uint(bytes: &[u8], at: usize, len: usize, little_endian: bool) -> Option<u64> {
    let bytes = bytes.get(at..at.checked_add(len)?)?;
    let fold = |value: u64, byte: &u8| (value << 8) | u64::from(*byte);
    Some(if little_endian {
        bytes.iter().rev().fold(0, fold)
    } else {
        bytes.iter().fold(0, fold)
    })
}

impl Header {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let little_endian = match bytes.get(..2)? {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let (big_tiff, directory) = match uint(bytes, 2, 2, little_endian)? {
            42 => (false, uint(bytes, 4, 4, little_endian)?),
            43 => (true, uint(bytes, 8, 8, little_endian)?),
            _ => return None,
        };
        Some(Self {
            little_endian,
            big_tiff,
            directory,
        })
    }
}

impl TiffImage {
    /// Read the first image's directory from the file at `path`. `None` when
    /// it is not a tiled TIFF.
    pub(crate) async fn read(store: &dyn ObjectStore, path: &Path) -> Result<Option<Self>> {
        let prefix = store.get_range(path, 0..PREFIX_BYTES).await?;
        let Some(header) = Header::parse(&prefix) else {
            return Ok(None);
        };
        if let Some(image) = usize::try_from(header.directory)
            .ok()
            .and_then(|at| prefix.get(at..))
            .and_then(|directory| Self::parse(&header, directory))
        {
            return Ok(image.is_tiled().then_some(image));
        }
        let Some(end) = header.directory.checked_add(PREFIX_BYTES) else {
            return Ok(None);
        };
        let directory = store.get_range(path, header.directory..end).await?;
        Ok(Self::parse(&header, &directory).filter(Self::is_tiled))
    }

    fn is_tiled(&self) -> bool {
        self.tile_width > 0 && self.tile_height > 0
    }

    /// The single-valued tags of the directory `bytes` start with. `None`
    /// when they end before it does.
    fn parse(header: &Header, bytes: &[u8]) -> Option<Self> {
        let le = header.little_endian;
        let (count_len, entry_len, count_at, value_at, value_len) = if header.big_tiff {
            (8, 20, 4, 12, 8)
        } else {
            (2, 12, 4, 8, 4)
        };
        let entries = usize::try_from(uint(bytes, 0, count_len, le)?).ok()?;
        let entries = bytes
            .get(count_len..)?
            .get(..entries.checked_mul(entry_len)?)?;

        let mut image = Self {
            little_endian: le,
            directory: header.directory,
            // The defaults of the TIFF specification.
            compression: 1,
            predictor: 1,
            fill_order: 1,
            planar_config: 1,
            samples_per_pixel: 1,
            tile_width: 0,
            tile_height: 0,
        };
        for entry in entries.chunks_exact(entry_len) {
            let tag = uint(entry, 0, 2, le)?;
            let target = match tag {
                259 => &mut image.compression,
                266 => &mut image.fill_order,
                277 => &mut image.samples_per_pixel,
                284 => &mut image.planar_config,
                317 => &mut image.predictor,
                322 => &mut image.tile_width,
                323 => &mut image.tile_height,
                _ => continue,
            };
            // SHORT, LONG or LONG8, one value held in the entry itself.
            let len = match uint(entry, 2, 2, le)? {
                3 => 2,
                4 => 4,
                16 => 8,
                _ => return None,
            };
            if uint(entry, count_at, value_len, le)? != 1 || len > value_len {
                return None;
            }
            *target = uint(entry, value_at, len, le)?;
        }
        Some(image)
    }

    /// The codecs of a tile holding `samples` interleaved samples of
    /// `data_type`, for a chunk of shape `[sample, y, x]`, or `[y, x]` when
    /// there is one. `None` when no standard codec decodes it.
    fn codecs(&self, data_type: BandDataType, samples: usize) -> Option<String> {
        if self.fill_order != 1 {
            return None;
        }
        // Libtiff applies a predictor only with these compressions, and
        // ignores the tag otherwise.
        let differenced = match (self.predictor, self.compression) {
            (1, _) | (_, 1) => false,
            (2, _) => true,
            _ => return None,
        };
        let compression = match self.compression {
            1 => None,
            // Deflate, and the code libtiff used for it before.
            8 | 32946 => Some(json!({"name": "numcodecs.zlib", "configuration": {"level": 6}})),
            50000 => {
                Some(json!({"name": "zstd", "configuration": {"level": 3, "checksum": false}}))
            }
            _ => return None,
        };
        let mut codecs: Vec<Value> = Vec::new();
        if samples > 1 {
            // Stored `[y, x, sample]`, decoded `[sample, y, x]`.
            codecs.push(json!({"name": "transpose", "configuration": {"order": [1, 2, 0]}}));
        }
        if differenced {
            // Each sample less the one a pixel to its left.
            let axis = if samples > 1 { -2 } else { -1 };
            codecs.push(json!({"name": "imagecodecs_delta", "configuration": {"axis": axis}}));
        }
        let endian = if self.little_endian || data_type.byte_size() == 1 {
            "little"
        } else {
            "big"
        };
        codecs.push(json!({"name": "bytes", "configuration": {"endian": endian}}));
        codecs.extend(compression);
        Some(Value::Array(codecs).to_string())
    }
}

/// Every tile of a TIFF as a chunk reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TiffTiles {
    /// The codecs of every tile.
    pub(crate) codecs: String,
    /// Samples in one tile: more than one for a pixel-interleaved image.
    pub(crate) samples: usize,
    /// Byte offset and size of each tile, `None` for one the writer left
    /// out: row-major, all of a band-separate image's first band first.
    pub(crate) ranges: Vec<Option<(i64, i64)>>,
}

impl TiffTiles {
    /// The tiles of `image`, the first image of the file GDAL opened as
    /// `dataset`. `None` when they cannot be read without GDAL, or when the
    /// dataset is not that image as it is stored.
    pub(crate) fn read(
        dataset: &Dataset,
        image: &TiffImage,
        data_types: &[BandDataType],
    ) -> Result<Option<Self>> {
        let bands = dataset.raster_count();
        let Some(&data_type) = data_types.first() else {
            return Ok(None);
        };
        if data_types.iter().any(|other| *other != data_type)
            || image.samples_per_pixel != bands as u64
        {
            return Ok(None);
        }
        let interleaved = match image.planar_config {
            1 => bands > 1,
            2 => false,
            _ => return Ok(None),
        };
        let samples = if interleaved { bands } else { 1 };
        let Some(codecs) = image.codecs(data_type, samples) else {
            return Ok(None);
        };

        let (width, height) = dataset.raster_size();
        let chunked_bands = if interleaved { 1 } else { bands };
        let mut ranges = Vec::new();
        for band_idx in 1..=chunked_bands {
            let band = dataset
                .rasterband(band_idx)
                .with_context(|| format!("Failed to get band {band_idx}"))?;
            let (block_width, block_height) = band.block_size();
            let directory = band.metadata_item("IFD_OFFSET", "TIFF");
            if (block_width as u64, block_height as u64) != (image.tile_width, image.tile_height)
                || directory.and_then(|offset| offset.parse().ok()) != Some(image.directory)
                // Samples packed into fewer bits than their type.
                || band.metadata_item("NBITS", "IMAGE_STRUCTURE").is_some()
            {
                return Ok(None);
            }
            for y in 0..height.div_ceil(block_height) {
                for x in 0..width.div_ceil(block_width) {
                    let item = |name: &str| {
                        band.metadata_item(&format!("{name}_{x}_{y}"), "TIFF")
                            .and_then(|value| value.parse::<i64>().ok())
                            .filter(|value| *value > 0)
                    };
                    ranges.push(item("BLOCK_OFFSET").zip(item("BLOCK_SIZE")));
                }
            }
        }
        Ok(Some(Self {
            codecs,
            samples,
            ranges,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of SHORT entries.
    fn directory(big_tiff: bool, little_endian: bool, tags: &[(u16, u16)]) -> Vec<u8> {
        let put = |out: &mut Vec<u8>, value: u64, len: usize| {
            let bytes = value.to_le_bytes();
            let bytes = &bytes[..len];
            if little_endian {
                out.extend(bytes);
            } else {
                out.extend(bytes.iter().rev());
            }
        };
        let mut out = Vec::new();
        put(&mut out, tags.len() as u64, if big_tiff { 8 } else { 2 });
        for (tag, value) in tags {
            put(&mut out, u64::from(*tag), 2);
            put(&mut out, 3, 2);
            put(&mut out, 1, if big_tiff { 8 } else { 4 });
            put(&mut out, u64::from(*value), 2);
            out.extend(vec![0; if big_tiff { 6 } else { 2 }]);
        }
        out
    }

    #[test]
    fn reads_tags_in_either_byte_order_and_tiff_version() {
        let tags = [(259, 8), (277, 4), (284, 2), (322, 512), (323, 256)];
        for big_tiff in [false, true] {
            for little_endian in [false, true] {
                let header = Header {
                    little_endian,
                    big_tiff,
                    directory: 8,
                };
                let bytes = directory(big_tiff, little_endian, &tags);
                let image = TiffImage::parse(&header, &bytes).unwrap();
                assert_eq!(
                    image,
                    TiffImage {
                        little_endian,
                        directory: 8,
                        compression: 8,
                        predictor: 1,
                        fill_order: 1,
                        planar_config: 2,
                        samples_per_pixel: 4,
                        tile_width: 512,
                        tile_height: 256,
                    }
                );
                // Cut short, it is read again rather than half read.
                assert_eq!(TiffImage::parse(&header, &bytes[..bytes.len() - 1]), None);
            }
        }
    }

    #[test]
    fn headers_name_the_byte_order_and_first_directory() {
        let header = Header::parse(b"MM\0\x2a\0\0\x01\0").unwrap();
        assert!(!header.little_endian && !header.big_tiff);
        assert_eq!(header.directory, 256);
        let header = Header::parse(b"II\x2b\0\x08\0\0\0\x10\0\0\0\0\0\0\0").unwrap();
        assert!(header.little_endian && header.big_tiff);
        assert_eq!(header.directory, 16);
        assert!(Header::parse(b"\x89PNG\r\n\x1a\n").is_none());
        assert!(Header::parse(b"II").is_none());
    }
}
