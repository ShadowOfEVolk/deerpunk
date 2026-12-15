//! `file://` — meshes (obj/fbx), images (png/jpg).

use std::path::PathBuf;

use crate::loader::{LoadedAsset, Loader};
use crate::resolve_content_path;
use crate::texture_image::{RgbaImage, TextureImage};

use super::audio_clip::AudioClip;
use super::fbx;
use super::obj;
use super::transform;

pub struct FileLoader {
    pub root: PathBuf,
}

impl Loader for FileLoader {
    fn id(&self) -> &'static str {
        "file"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["obj", "fbx", "png", "jpg", "jpeg", "ktx2", "ogg", "wav"]
    }

    fn load(&self, path: &str, query: &str) -> Result<LoadedAsset, String> {
        let fs_path = resolve_content_path(&self.root, path);

        if path.ends_with(".ogg") || path.ends_with(".wav") {
            let data = std::fs::read(&fs_path)
                .map_err(|e| format!("cannot read {}: {e}", fs_path.display()))?;
            let ext = if path.ends_with(".wav") { "wav" } else { "ogg" };
            return Ok(LoadedAsset {
                data: Box::new(AudioClip {
                    bytes: data.clone(),
                    extension: ext.to_string(),
                }),
                size: data.len() as u64,
                type_name: "audio",
            });
        }

        if path.ends_with(".ktx2") {
            let data = std::fs::read(&fs_path)
                .map_err(|e| format!("cannot read {}: {e}", fs_path.display()))?;
            let img = super::ktx2::parse(&data).map_err(|e| format!("decode {path}: {e}"))?;
            return Ok(LoadedAsset {
                data: Box::new(TextureImage::Compressed(img)),
                size: data.len() as u64,
                type_name: "texture",
            });
        }

        if path.ends_with(".png") || path.ends_with(".jpg") || path.ends_with(".jpeg") {
            let data = std::fs::read(&fs_path)
                .map_err(|e| format!("cannot read {}: {e}", fs_path.display()))?;
            let img = image::load_from_memory(&data)
                .map_err(|e| format!("decode image {path}: {e}"))?
                .into_rgba8();
            let (w, h) = img.dimensions();
            let rgba = RgbaImage {
                width: w,
                height: h,
                pixels: img.into_raw(),
                max_mips: None,
            };
            return Ok(LoadedAsset {
                data: Box::new(rgba),
                size: data.len() as u64,
                type_name: "rgba",
            });
        }

        let size = std::fs::metadata(&fs_path).map(|m| m.len()).unwrap_or(0);
        let mut mesh = if path.ends_with(".obj") {
            let data = std::fs::read_to_string(&fs_path)
                .map_err(|e| format!("cannot read {}: {e}", fs_path.display()))?;
            obj::parse_obj(&data)?
        } else if path.ends_with(".fbx") {
            let data = std::fs::read(&fs_path)
                .map_err(|e| format!("cannot read {}: {e}", fs_path.display()))?;
            fbx::parse_fbx(&data)?
        } else {
            return Err(format!("unrecognised file extension: {path}"));
        };
        let transform = transform::parse_mesh_transform(query);
        transform::apply_mesh_transform(&mut mesh, &transform);
        Ok(LoadedAsset {
            data: Box::new(mesh),
            size,
            type_name: "mesh",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loaders::ktx2::build_ktx2;
    use crate::texture_image::{CompressedFormat, CompressedImage};

    fn loader() -> FileLoader {
        FileLoader {
            root: std::env::temp_dir(),
        }
    }

    /// A standalone `.ktx2` material texture loads as compressed blocks,
    /// ready for the renderer's `TextureImage::Compressed` upload path.
    #[test]
    fn ktx2_loads_as_compressed_texture() {
        let dir =
            std::env::temp_dir().join(format!("deerpunk-fileloader-ktx2-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("textures")).expect("create fixture dir");
        let lengths: Vec<usize> = (0..3u32)
            .map(|level| CompressedImage::level_bytes(CompressedFormat::Astc4x4, 4, 4, level))
            .collect();
        let path = dir.join("textures/deerpunk_test_tex.ktx2");
        std::fs::write(&path, build_ktx2(158, 4, 4, &lengths, 0)).expect("write fixture");

        let rel = format!(
            "deerpunk-fileloader-ktx2-{}/textures/deerpunk_test_tex.ktx2",
            std::process::id()
        );
        let asset = loader().load(&rel, "").expect("load");
        assert_eq!(asset.type_name, "texture");
        let image = asset
            .data
            .downcast::<TextureImage>()
            .expect("TextureImage payload");
        match *image {
            TextureImage::Compressed(img) => {
                assert_eq!((img.width, img.height), (4, 4));
                assert_eq!(img.levels.len(), 3);
            }
            _ => panic!("expected compressed payload"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An external PNG map decodes as RGBA8 with its alpha channel intact
    /// (data-alpha maps keep the raw byte, not 255).
    #[test]
    fn png_keeps_data_alpha() {
        let dir =
            std::env::temp_dir().join(format!("deerpunk-fileloader-png-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("textures")).expect("create fixture dir");
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 128]));
        let path = dir.join("textures/deerpunk_test_alpha.png");
        img.save(&path).expect("write fixture");

        let rel = format!(
            "deerpunk-fileloader-png-{}/textures/deerpunk_test_alpha.png",
            std::process::id()
        );
        let asset = loader().load(&rel, "").expect("load");
        let rgba = asset.data.downcast::<RgbaImage>().expect("rgba payload");
        assert_eq!(rgba.pixels[3], 128, "alpha byte survives decode");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
