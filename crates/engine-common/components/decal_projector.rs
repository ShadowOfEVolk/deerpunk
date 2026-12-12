//! Проекционная декаль (настоящий DBuffer): бокс-проектор, принимаемый
//! `ProjectExtract`/`ProjectPass`/`ProjectReceive`. Поза —
//! [`super::TransformComponent`] энтити: локальная +X смотрит наружу из
//! поверхности, UV: Y — вправо, Z — вверх. Подвижные кисти (двери) двигают
//! декаль через `ChildOf` с локальной позой — преобразование без скачка.
//!
//! Владелец компонента — движок; гамелиб (darkdemo) только авторит
//! значения на клиенте по реплицированному описанию декали.
use crate::components::WorldTransformComponent;
use crate::material::MaterialHandle;


/// Проекционная декаль: бокс `size` (X — полная глубина наружу, Y —
/// ширина, Z — высота) в позе энтити.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DecalProjector {
    /// Материал декали (пиксели + параметры; сэмплит `_BaseMap`).
    pub material: MaterialHandle,
    /// Бокс проекта: X — FULL depth (наружу по +X), Y — width, Z — height.
    pub size: [f32; 3],
    /// Прозрачность декали (0..1).
    pub opacity: f32,
    /// Косинус-затухание у скользящих углов (fade near grazing).
    pub angle_fade: f32,
    /// Биты получателей (бит0 — статичный мир, бит1 — подвижные кисти;
    /// отображение бит — контракт `ProjectReceive`).
    pub layer_mask: u32,
    /// Порядок в сортировке декалей.
    pub sort_order: i32,
    pub _pad: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<DecalProjector>() == 44);

impl DecalProjector {
    pub fn new(
        material: MaterialHandle,
        size: [f32; 3],
        opacity: f32,
        angle_fade: f32,
        layer_mask: u32,
        sort_order: i32,
    ) -> Self {
        Self {
            material,
            size,
            opacity,
            angle_fade,
            layer_mask,
            sort_order,
            _pad: [0.0; 3],
        }
    }

    /// World transform matrix of the projector entity (rotation + translation
    /// + hierarchy scale — the entity's [`WorldTransformComponent`], which
    /// already includes the `ChildOf` chain). `size` is NOT baked in: the
    /// decal box is the unit cube `[-0.5, 0.5]³` scaled by `size` (X depth,
    /// Y width, Z height), local +X points out of the surface.
    pub fn world_matrix(&self, world: &WorldTransformComponent) -> glam::Mat4 {
        glam::Mat4::from_scale_rotation_translation(world.scale, world.rotation, world.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    #[test]
    fn world_matrix_axes_follow_rotation_and_size_stays_out() {
        let projector = DecalProjector::new(MaterialHandle(7), [4.0, 8.0, 16.0], 1.0, 0.25, 1, 0);
        let world = WorldTransformComponent {
            position: Vec3::new(10.0, 20.0, 30.0),
            rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            scale: Vec3::ONE,
        };
        let m = projector.world_matrix(&world);
        assert_eq!(m.w_axis.truncate(), world.position);
        let x = m.x_axis.truncate();
        assert!((x.length() - 1.0).abs() < 1e-4);
        assert!(x.z < -0.9, "+X rotates toward world -Z around +Y");
        // Projector size must NOT be baked into the matrix (the decal box is
        // the unit cube scaled by `size` downstream).
        assert!((m.y_axis.truncate().length() - 1.0).abs() < 1e-4);
        assert!((m.z_axis.truncate().length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn world_matrix_includes_hierarchy_scale() {
        let projector = DecalProjector::default();
        let world = WorldTransformComponent {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::splat(2.0),
        };
        let m = projector.world_matrix(&world);
        assert!((m.x_axis.truncate().length() - 2.0).abs() < 1e-4);
        assert!((m.y_axis.truncate().length() - 2.0).abs() < 1e-4);
        assert!((m.z_axis.truncate().length() - 2.0).abs() < 1e-4);
    }
}

impl Default for DecalProjector {
    fn default() -> Self {
        Self {
            material: MaterialHandle(0),
            size: [8.0, 32.0, 32.0],
            opacity: 1.0,
            angle_fade: 0.25,
            layer_mask: u32::MAX,
            sort_order: 0,
            _pad: [0.0; 3],
        }
    }
}
