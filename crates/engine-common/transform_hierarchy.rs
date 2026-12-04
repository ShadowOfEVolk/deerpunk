//! World pose from local transform + native flecs `(ChildOf, _)` parent chain.

use glam::{Quat, Vec3};

use crate::components::{TransformComponent, WorldTransformComponent};
use crate::world::{ComponentId, EntityId, QueryId, World};

/// Full parent chain: `world = parent_n ⊕ … ⊕ local` as (position, rotation,
/// scale) in the Z-up engine convention. A parent's scale scales its
/// children's offsets and accumulates into their scale; an entity's own
/// scale never scales its own translation.
pub fn world_pose(world: &World, entity: u64, local: &TransformComponent) -> (Vec3, Quat, Vec3) {
    let tid = world.component_init::<TransformComponent>();
    world_pose_with_ids(world, entity, local, tid)
}

/// Like [`world_pose`] but reuses the pre-resolved transform id (hot extract paths).
pub fn world_pose_with_ids(
    world: &World,
    entity: u64,
    local: &TransformComponent,
    transform_id: ComponentId,
) -> (Vec3, Quat, Vec3) {
    let mut pos = local.position;
    let mut rot = local.rotation;
    let mut scale = local.scale;
    let mut current = entity;
    while let Some(parent_ent) = world.get_parent(current) {
        let Some(parent_t) = world.get::<TransformComponent>(parent_ent, transform_id) else {
            break;
        };
        pos = parent_t.position + parent_t.rotation * (parent_t.scale * pos);
        rot = parent_t.rotation * rot;
        scale = parent_t.scale * scale;
        current = parent_ent;
    }
    (pos, rot, scale)
}

/// Debug dump (`cl_xf_audit`, first frame): one line per `PointLight` entity
/// — parent chain local positions/scales plus the stored world pose. Used to
/// hand-check loaded light nodes against the glTF file.
pub fn dump_light_chains(world: &World) -> Vec<String> {
    let transform_id = world.component_init::<TransformComponent>();
    let world_id = world.component_init::<WorldTransformComponent>();
    let light_id = world.component_init::<crate::components::PointLight>();
    let mut entities = Vec::new();
    world.for_each_with_component(light_id, |ent| entities.push(ent));
    entities.sort_unstable();
    let mut lines = Vec::new();
    for ent in entities {
        let mut chain = String::new();
        let mut current = ent;
        while let Some(parent) = world.get_parent(current) {
            match world.get::<TransformComponent>(parent, transform_id) {
                Some(t) => chain.push_str(&format!(
                    " <- {}[p({:.3},{:.3},{:.3}) r({:.4},{:.4},{:.4},{:.4}) s{:.3}]",
                    parent,
                    t.position.x,
                    t.position.y,
                    t.position.z,
                    t.rotation.x,
                    t.rotation.y,
                    t.rotation.z,
                    t.rotation.w,
                    t.scale.x
                )),
                None => chain.push_str(&format!(" <- {}[no-transform]", parent)),
            }
            current = parent;
        }
        let world_t = world.get::<WorldTransformComponent>(ent, world_id);
        let local = world.get::<TransformComponent>(ent, transform_id);
        lines.push(format!(
            "[xf_lights] entity {} local {:?} world {}{}",
            ent,
            local.map(|t| t.position),
            world_t
                .map(|w| format!(
                    "p({:.3},{:.3},{:.3})",
                    w.position.x, w.position.y, w.position.z
                ))
                .unwrap_or_else(|| "none".into()),
            chain,
        ));
    }
    lines
}

/// Rows visited because Flecs change detection flagged them (or their subtree
/// via a moved parent); `unchanged` counts the visited rows whose computed
/// world pose already matched [`WorldTransformComponent`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncWorldTransformStats {
    pub visited: u32,
    pub unchanged: u32,
}

/// One row whose stored [`WorldTransformComponent`] differs from the full
/// parent-chain product — output of [`audit_world_transforms`].
#[derive(Debug)]
pub struct TransformAuditRow {
    pub entity: EntityId,
    pub parent: Option<EntityId>,
    /// `(ChildOf, _)` chain depth of `entity`.
    pub depth: u32,
    pub stored: Option<WorldTransformComponent>,
    pub expected: WorldTransformComponent,
    /// Ancestors whose own stored pose is stale, nearest first. Empty when
    /// the row itself is the only stale entity (origin is a structural
    /// change, not an ancestor's pose).
    pub stale_ancestors: Vec<EntityId>,
    pub components: Vec<String>,
}

/// Recompute every transform entity's world pose the way the pre-change
/// full walk did and report rows whose stored [`WorldTransformComponent`]
/// differs. O(N + Σ depth); called only under the `cl_xf_audit` debug cvar.
/// The comparison is exact: the sync writes chain products computed from the
/// same inputs, so a difference means the stored pose was derived from a
/// different (older) chain.
pub fn audit_world_transforms(world: &World) -> Vec<TransformAuditRow> {
    let transform_id = world.component_init::<TransformComponent>();
    let world_id = world.component_init::<WorldTransformComponent>();
    let mut entities = Vec::new();
    world.for_each_with_component(transform_id, |ent| entities.push(ent));

    let mut rows = Vec::new();
    for ent in entities {
        let Some(local) = world.get::<TransformComponent>(ent, transform_id) else {
            continue;
        };
        let (pos, rot, scale) = world_pose_with_ids(world, ent, &local, transform_id);
        let expected = WorldTransformComponent {
            position: pos,
            rotation: rot,
            scale,
        };
        let stored = world.get::<WorldTransformComponent>(ent, world_id);
        if stored == Some(expected) {
            continue;
        }
        // Walk up and name stale ancestors: the topmost stale pose on the
        // chain is the likely origin of the row's wrong value.
        let mut stale_ancestors = Vec::new();
        let mut current = ent;
        while let Some(parent_ent) = world.get_parent(current) {
            if let Some(parent_local) = world.get::<TransformComponent>(parent_ent, transform_id) {
                let (p_pos, p_rot, p_scale) =
                    world_pose_with_ids(world, parent_ent, &parent_local, transform_id);
                let parent_expected = WorldTransformComponent {
                    position: p_pos,
                    rotation: p_rot,
                    scale: p_scale,
                };
                if world.get::<WorldTransformComponent>(parent_ent, world_id)
                    != Some(parent_expected)
                {
                    stale_ancestors.push(parent_ent);
                }
            }
            current = parent_ent;
        }
        let mut depth = 0u32;
        {
            let mut current = ent;
            while let Some(parent_ent) = world.get_parent(current) {
                depth += 1;
                current = parent_ent;
            }
        }
        rows.push(TransformAuditRow {
            entity: ent,
            parent: world.get_parent(ent),
            depth,
            stored,
            expected,
            stale_ancestors,
            components: world.inspect_entity_all_components(ent),
        });
    }
    rows
}

/// Add `entity`'s direct children to the re-evaluation set: the parent's world
/// pose changed, so the children's poses change with it. Pure ECS data (a
/// `(ChildOf, _)` index lookup), no host calls — safe ordering is guaranteed
/// by the cascade query visiting parents before children.
fn mark_subtree_dirty(
    world: &World,
    entity: EntityId,
    dirty_subtree: &mut std::collections::HashSet<EntityId>,
) {
    world.for_each_child(entity, |child| {
        dirty_subtree.insert(child);
    });
}

/// Propagate local [`TransformComponent`] (+ `(ChildOf, _)` parents) into
/// [`WorldTransformComponent`]. Call once per frame **before** render extract
/// (not the renderer's job to walk parents).
///
/// Both queries must be prepared with change detection and the parented query
/// must carry the `[none] ?TransformComponent(cascade ChildOf)` term, which
/// orders tables parents-first (see `RenderExtractor::new`). Work is then
/// O(changed entities × depth) instead of O(N + Σ depth): a table is walked
/// only when Flecs flagged it (a monitored component written, a row or table
/// added/removed since this query last iterated it) or when one of its rows
/// sits under a parent whose world pose changed this frame (the sync's own
/// dirty set — Flecs flags only `$this`-matched writes, so a parent's move is
/// invisible to the child's table). A static scene visits zero rows.
///
/// Structural changes are covered by two mechanisms: a row moving between
/// tables flags the destination table (Flecs bumps the table's structural
/// counter on every row add/remove), and the world's transform-invalidation
/// observers (`World::ensure_transform_invalidation_observers`, registered on
/// the first sync) record `(ChildOf, _)` and `TransformComponent` add/remove
/// events — drained at the top of this function. The observers exist for the
/// one case flags cannot express: a parent losing its `TransformComponent`
/// shortens the whole subtree's chain while nothing writes the children's
/// tables. A row whose transform was removed has its world mirror dropped
/// with it; a world pose without a transform is meaningless.
pub fn sync_world_transforms(
    world: &mut World,
    q_roots: QueryId,
    q_parented: QueryId,
) -> SyncWorldTransformStats {
    sync_world_transforms_with_mode(world, q_roots, q_parented, SyncMode::ChangeDetected)
}

/// Walk selection for [`sync_world_transforms_with_mode`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SyncMode {
    /// Normal: walk only tables Flecs flagged plus the dirty subtree.
    ChangeDetected,
    /// Debug (`cl_xf_fullwalk`): walk every matched table every frame — the
    /// pre-change full walk. Same formula and collect-then-apply; used to
    /// produce a pixel reference from the same binary.
    FullWalk,
}

/// See [`sync_world_transforms`]; `mode` selects the table filter.
pub fn sync_world_transforms_with_mode(
    world: &mut World,
    q_roots: QueryId,
    q_parented: QueryId,
    mode: SyncMode,
) -> SyncWorldTransformStats {
    let transform_id = world.component_init::<TransformComponent>();
    let world_id = world.component_init::<WorldTransformComponent>();

    let mut visited = 0u32;
    let mut unchanged = 0u32;
    // `set` of a component an entity lacks moves it to another table, and a
    // table that loses rows while one of its matches is being walked skips or
    // repeats rows and can crash the query iterator (`flecs_table_cache_next`).
    // A staged glTF load, which spawns hundreds of transforms per frame, hit
    // this every few runs. World poses derive from the local transforms
    // alone, so nothing in the walks reads what a `set` writes: collect, then
    // apply.
    let mut updates: Vec<(EntityId, WorldTransformComponent)> = Vec::new();
    // Entities under a parent whose world pose changed this frame. Their own
    // tables report no change (Flecs monitors `$this`-matched terms only), so
    // the parented walk must visit them even in unchanged tables; cascade
    // ordering guarantees every parent is visited before its children.
    let mut dirty_subtree: std::collections::HashSet<EntityId> = std::collections::HashSet::new();

    let full_walk = mode == SyncMode::FullWalk;

    // Structural changes recorded by the world's observers (`(ChildOf, _)`
    // add/remove, `TransformComponent` add/remove). Flecs table flags already
    // re-derive the row that moved; what flags cannot express is a parent
    // LOSING its transform — the whole subtree's chain shortens while
    // nothing writes the children's tables. Recompute every recorded row
    // (walking the subtree when a row's transform is gone), value-compare
    // like the walks below, and seed the dirty set from value-changed rows
    // so the parented walk visits the affected descendants in this pass.
    // The world mirror of a row whose transform is gone is dropped with it:
    // a world pose without a transform is meaningless.
    world.ensure_transform_invalidation_observers();
    let mut invalidations = world.take_transform_invalidations();
    let mut removals: Vec<EntityId> = Vec::new();
    if !invalidations.is_empty() {
        let mut drained = std::collections::HashSet::new();
        while let Some(ent) = invalidations.pop() {
            if !world.is_alive(ent) || !drained.insert(ent) {
                continue;
            }
            match world.get::<TransformComponent>(ent, transform_id) {
                Some(local) => {
                    let (pos, rot, scale) = world_pose_with_ids(world, ent, &local, transform_id);
                    let world_t = WorldTransformComponent {
                        position: pos,
                        rotation: rot,
                        scale,
                    };
                    if world.get::<WorldTransformComponent>(ent, world_id) != Some(world_t) {
                        updates.push((ent, world_t));
                        mark_subtree_dirty(world, ent, &mut dirty_subtree);
                    }
                }
                None => {
                    removals.push(ent);
                    // Descendants re-derive from the shortened chain.
                    world.for_each_child(ent, |child| invalidations.push(child));
                }
            }
        }
    }

    if let Some(batches) = world.query_batches(q_roots) {
        for batch in batches {
            if !batch.changed && !full_walk {
                continue;
            }
            let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
            let transforms = unsafe {
                std::slice::from_raw_parts(
                    batch.columns[0] as *const TransformComponent,
                    batch.count,
                )
            };
            for i in 0..batch.count {
                let ent = entities[i];
                let local = &transforms[i];
                let world_t = WorldTransformComponent::from_transform(local);
                visited += 1;
                if world.get::<WorldTransformComponent>(ent, world_id) == Some(world_t) {
                    unchanged += 1;
                    continue;
                }
                updates.push((ent, world_t));
                mark_subtree_dirty(world, ent, &mut dirty_subtree);
            }
        }
    }

    if let Some(batches) = world.query_batches(q_parented) {
        for batch in batches {
            let table_changed = batch.changed || full_walk;
            // Subtree-only frames (a parent moved, nothing else) still walk
            // the whole query; the per-row hash lookup is the price of Flecs'
            // per-table granularity. With an empty dirty set, unchanged
            // tables cost a pointer scan and nothing else.
            if !table_changed && dirty_subtree.is_empty() {
                continue;
            }
            let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
            let transforms = unsafe {
                std::slice::from_raw_parts(
                    batch.columns[0] as *const TransformComponent,
                    batch.count,
                )
            };
            for i in 0..batch.count {
                let ent = entities[i];
                if !table_changed && !dirty_subtree.contains(&ent) {
                    continue;
                }
                let local = &transforms[i];
                let (pos, rot, scale) = world_pose_with_ids(world, ent, local, transform_id);
                let world_t = WorldTransformComponent {
                    position: pos,
                    rotation: rot,
                    scale,
                };
                visited += 1;
                if world.get::<WorldTransformComponent>(ent, world_id) == Some(world_t) {
                    unchanged += 1;
                    continue;
                }
                updates.push((ent, world_t));
                mark_subtree_dirty(world, ent, &mut dirty_subtree);
            }
        }
    }
    for ent in removals {
        world.remove(ent, world_id);
    }
    for (ent, world_t) in updates {
        world.set(ent, world_id, world_t);
    }

    SyncWorldTransformStats { visited, unchanged }
}

/// World eye + orientation for any [`crate::components::CameraComponent`] entity (uses parent chain when linked).
pub fn camera_world_pose(world: &World, entity: u64, local: &TransformComponent) -> (Vec3, Quat) {
    if world.get_parent(entity).is_some() {
        let (pos, rot, _) = world_pose(world, entity, local);
        (pos, rot)
    } else {
        (local.position, local.rotation)
    }
}

/// True if `cam_ent` is `root` or a descendant via the native `(ChildOf, _)` chain.
pub fn entity_in_subtree(world: &World, root: u64, cam_ent: u64) -> bool {
    let mut e = cam_ent;
    loop {
        if e == root {
            return true;
        }
        let Some(parent) = world.get_parent(e) else {
            return false;
        };
        e = parent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::cam_pass;
    use crate::components::camera::{ColorLoad, DepthAttachment, DepthTargetId};
    use crate::components::CameraComponent;
    use crate::world::World;

    fn setup_pawn_view_stack() -> (World, u64, u64, u64) {
        let world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let cid = world.component_init::<CameraComponent>();

        let pawn = world.spawn();
        world.set(
            pawn,
            tid,
            TransformComponent {
                position: Vec3::new(100.0, 50.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );

        let view = world.spawn_child(pawn);
        world.set(
            view,
            tid,
            TransformComponent {
                position: Vec3::new(0.0, 0.0, 1.6),
                rotation: Quat::from_rotation_x(-0.2),
                scale: Vec3::ONE,
            },
        );
        world.set(view, cid, CameraComponent::default());

        let overlay = world.spawn_child(view);
        world.set(
            overlay,
            tid,
            TransformComponent {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        world.set(
            overlay,
            cid,
            CameraComponent {
                layer_mask: crate::components::render_layer::RENDER_LAYER_DEFAULT << 1,
                order: 1,
                pass_mask: cam_pass::DEFAULT_OVERLAY,
                color_load: ColorLoad::Load,
                depth: DepthAttachment::owned(DepthTargetId(1)),
                ..CameraComponent::default()
            },
        );

        (world, pawn, view, overlay)
    }

    #[test]
    fn camera_world_pose_uses_parent_chain() {
        let (world, _pawn, view, _overlay) = setup_pawn_view_stack();
        let tid = world.component_init::<TransformComponent>();
        let local = world.get::<TransformComponent>(view, tid).unwrap();
        let (pos, _rot) = camera_world_pose(&world, view, &local);
        assert!((pos.x - 100.0).abs() < 1e-4);
        assert!((pos.y - 50.0).abs() < 1e-4);
        assert!((pos.z - 1.6).abs() < 1e-4);
    }

    #[test]
    fn overlay_child_shares_view_eye_position() {
        let (world, _pawn, view, overlay) = setup_pawn_view_stack();
        let tid = world.component_init::<TransformComponent>();
        let view_local = world.get::<TransformComponent>(view, tid).unwrap();
        let overlay_local = world.get::<TransformComponent>(overlay, tid).unwrap();
        let (view_pos, _) = camera_world_pose(&world, view, &view_local);
        let (overlay_pos, _) = camera_world_pose(&world, overlay, &overlay_local);
        assert!((view_pos - overlay_pos).length() < 1e-4);
    }

    #[test]
    fn entity_in_subtree_matches_pawn_hierarchy() {
        let (world, pawn, view, overlay) = setup_pawn_view_stack();
        assert!(entity_in_subtree(&world, pawn, view));
        assert!(entity_in_subtree(&world, pawn, overlay));
        assert!(!entity_in_subtree(&world, view, pawn));
    }

    #[test]
    fn rootless_camera_uses_local_transform_only() {
        let world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let cam = world.spawn();
        world.set(
            cam,
            tid,
            TransformComponent {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        let local = world.get::<TransformComponent>(cam, tid).unwrap();
        let (pos, rot) = camera_world_pose(&world, cam, &local);
        assert_eq!(pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(rot, Quat::IDENTITY);
    }

    fn transform(position: Vec3, rotation: Quat, scale: Vec3) -> TransformComponent {
        TransformComponent {
            position,
            rotation,
            scale,
        }
    }

    /// A scaled, rotated parent scales and rotates its children: the glTF
    /// loader roots a centimetre scene under a 0.01 node.
    #[test]
    fn parent_scale_reaches_children() {
        let world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let root = world.spawn();
        world.set(
            root,
            tid,
            transform(
                Vec3::ZERO,
                Quat::from_rotation_x(std::f32::consts::PI),
                Vec3::splat(0.01),
            ),
        );
        let child = world.spawn_child(root);
        world.set(
            child,
            tid,
            transform(
                Vec3::new(150.0, 895.0, -374.0),
                Quat::IDENTITY,
                Vec3::splat(2.0),
            ),
        );
        let local = world.get::<TransformComponent>(child, tid).unwrap();

        let (pos, rot, scale) = world_pose(&world, child, &local);

        assert!((pos - Vec3::new(1.5, -8.95, 3.74)).length() < 1e-4, "{pos}");
        assert!(rot.abs_diff_eq(Quat::from_rotation_x(std::f32::consts::PI), 1e-5));
        assert!((scale - Vec3::splat(0.02)).length() < 1e-6, "{scale}");
    }

    /// Two levels compose parent scale into offsets and scale; an entity's
    /// own scale never scales its own translation.
    #[test]
    fn two_levels_compose_and_own_scale_spares_translation() {
        let world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let parent = world.spawn();
        world.set(
            parent,
            tid,
            transform(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(2.0)),
        );
        let child = world.spawn_child(parent);
        world.set(
            child,
            tid,
            transform(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(3.0)),
        );
        let grandchild = world.spawn_child(child);
        world.set(
            grandchild,
            tid,
            transform(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let local = world.get::<TransformComponent>(grandchild, tid).unwrap();

        let (pos, _rot, scale) = world_pose(&world, grandchild, &local);

        // parent offset 10, child offset 1 × parent scale 2, grandchild offset
        // 2 × (parent 2 × child 3).
        assert!((pos - Vec3::new(12.0, 12.0, 0.0)).length() < 1e-5, "{pos}");
        assert!((scale - Vec3::splat(6.0)).length() < 1e-6, "{scale}");

        let child_local = world.get::<TransformComponent>(child, tid).unwrap();
        let (own_pos, _, own_scale) = world_pose(&world, child, &child_local);
        assert!(
            (own_pos - Vec3::new(12.0, 0.0, 0.0)).length() < 1e-5,
            "{own_pos}"
        );
        assert!(
            (own_scale - Vec3::splat(6.0)).length() < 1e-6,
            "{own_scale}"
        );
    }

    /// A burst of new transforms (a staged glTF load) is fully synced by one
    /// call: nothing is written while a query is being walked, so no row is
    /// skipped or walked twice.
    #[test]
    fn one_sync_covers_a_burst_of_new_transforms() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );
        let root = world.spawn();
        world.set(
            root,
            tid,
            transform(Vec3::new(3.0, 4.0, 5.0), Quat::IDENTITY, Vec3::ONE),
        );
        let mut spawned = vec![root];
        for i in 0..300 {
            let child = world.spawn_child(root);
            world.set(
                child,
                tid,
                transform(Vec3::new(i as f32, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            );
            spawned.push(child);
        }

        let stats = sync_world_transforms(&mut world, q_roots, q_parented);

        assert_eq!(stats.unchanged, 0, "every row was new");
        assert_eq!(stats.visited, spawned.len() as u32);
        for (i, ent) in spawned.iter().enumerate() {
            let got = world
                .get::<WorldTransformComponent>(*ent, wid)
                .expect("synced by one call");
            let local = world.get::<TransformComponent>(*ent, tid).unwrap();
            let (pos, _, _) = world_pose(&world, *ent, &local);
            assert!((got.position - pos).length() < 1e-5, "entity {i}");
        }

        // The first pass *added* WorldTransformComponent to every row, which
        // moves each entity to a new archetype table — per-table change
        // detection flags those tables once, so the next pass value-compares
        // them all and no-op-writes nothing. This one extra visit is the
        // price of first appearance; from there on the scene is settled.
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!((stats.visited, stats.unchanged), (301, 301));

        // And from then on: zero rows visited.
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(
            (stats.visited, stats.unchanged),
            (0, 0),
            "a static frame visits nothing"
        );
    }

    /// A moved parent re-evaluates its whole subtree in the same pass
    /// (parents-first, one cascade walk); a sibling tree in another table is
    /// not visited at all.
    #[test]
    fn moved_parent_updates_subtree_and_spares_other_trees() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );

        // Tree A: root + child + grandchild.
        let root_a = world.spawn();
        world.set(
            root_a,
            tid,
            transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        );
        let child_a = world.spawn_child(root_a);
        world.set(
            child_a,
            tid,
            transform(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let grand_a = world.spawn_child(child_a);
        world.set(
            grand_a,
            tid,
            transform(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );

        // Tree B lives in a different archetype (extra CameraComponent) so it
        // lands in a different table: a move in A's table must not visit it.
        let root_b = world.spawn();
        world.set(
            root_b,
            tid,
            transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        );
        let cid = world.component_init::<CameraComponent>();
        world.set(root_b, cid, CameraComponent::default());

        // First pass: everything is new (adds WorldTransformComponent, which
        // moves every row to a new table — flagged once, see the burst test).
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(stats.visited, 4);
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(
            (stats.visited, stats.unchanged),
            (4, 4),
            "settled pass after the first-appearance table moves"
        );

        // Move root A three units along X. Only A's rows may be visited; the
        // child rows re-evaluate from the same-pass parent order, even though
        // their own tables were never written.
        world.set(
            root_a,
            tid,
            transform(Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(
            (stats.visited, stats.unchanged),
            (3, 0),
            "root + subtree visited, tree B not"
        );

        let child_world = world.get::<WorldTransformComponent>(child_a, wid).unwrap();
        assert!((child_world.position - Vec3::new(4.0, 0.0, 0.0)).length() < 1e-5);
        let grand_world = world.get::<WorldTransformComponent>(grand_a, wid).unwrap();
        assert!((grand_world.position - Vec3::new(4.0, 1.0, 0.0)).length() < 1e-5);
        let b_world = world.get::<WorldTransformComponent>(root_b, wid).unwrap();
        assert_eq!(b_world.position, Vec3::ZERO, "tree B untouched");

        // The move is consumed: the next frame visits nothing.
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!((stats.visited, stats.unchanged), (0, 0));
    }

    /// A static scene (rows written by `set` but with identical values, as a
    /// camera re-`set`ting its pose every frame does) is value-compared and
    /// not re-synced, but does cost a visit — per-table change detection
    /// cannot tell value-equal writes from real moves.
    #[test]
    fn value_equal_rewrites_visit_but_do_not_resync() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );
        let ent = world.spawn();
        world.set(
            ent,
            tid,
            transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::ONE),
        );
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(stats.visited, 1);

        // Same value again: the table is flagged (flecs marks every set),
        // the row is visited and skipped by value.
        world.set(
            ent,
            tid,
            transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::ONE),
        );
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!((stats.visited, stats.unchanged), (1, 1));
    }

    /// Entity add and remove keep the world mirrors consistent across passes.
    #[test]
    fn add_and_remove_stay_consistent() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );

        let root = world.spawn();
        world.set(root, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(stats.visited, 1);
        // Consume the first-appearance table move (WorldTransformComponent
        // added to root).
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!((stats.visited, stats.unchanged), (1, 1));

        // A child spawned later appears in the next pass (new table row).
        let child = world.spawn_child(root);
        world.set(
            child,
            tid,
            transform(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!(stats.visited, 1, "only the new row");
        assert!(world.get::<WorldTransformComponent>(child, wid).is_some());

        // Removing the child's transform drops its world mirror with it (a
        // world pose without a transform is meaningless — see the sync's
        // doc); the pass must not crash or corrupt later passes.
        world.remove(child, tid);
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        let _ = stats;
        assert!(world.get::<WorldTransformComponent>(child, wid).is_none());

        // Destroying it leaves the pass clean.
        world.destroy(child);
        let stats = sync_world_transforms(&mut world, q_roots, q_parented);
        assert_eq!((stats.visited, stats.unchanged), (0, 0));
    }

    /// Moving-case numbers: per-frame sync cost when a few entities move
    /// every frame, against a same-binary re-implementation of the old
    /// full-scene walk (O(N + Σ depth) every frame). `--ignored --nocapture`
    /// prints the µs; the assertions protect the visit counter contract.
    #[test]
    #[ignore]
    fn moving_scene_visit_counts_and_cost() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );

        // 2000 statics in one table + 10 movers, each with 3 children. The
        // movers get an extra component so they (and their subtree tables)
        // never share a table with the statics — mirroring real scenes, where
        // moving entities are networked and live in their own archetypes.
        for i in 0..2000 {
            let ent = world.spawn();
            world.set(
                ent,
                tid,
                transform(
                    Vec3::new(i as f32 * 0.1, 0.0, 0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            );
        }
        let cid = world.component_init::<CameraComponent>();
        let mut movers = Vec::new();
        for _m in 0..10 {
            let root = world.spawn();
            world.set(root, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
            world.set(root, cid, CameraComponent::default());
            for c in 0..3 {
                let child = world.spawn_child(root);
                world.set(
                    child,
                    tid,
                    transform(Vec3::new(c as f32, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
                );
            }
            movers.push(root);
        }
        sync_world_transforms(&mut world, q_roots, q_parented);
        // Consume the first-appearance table moves (WorldTransformComponent
        // added to every row) so the timed frames measure steady state.
        sync_world_transforms(&mut world, q_roots, q_parented);

        let frames = 60;
        let mut new_total = std::time::Duration::ZERO;
        let mut old_total = std::time::Duration::ZERO;
        for f in 0..frames {
            // Move every mover root (its subtree follows).
            for (mi, root) in movers.iter().enumerate() {
                world.set(
                    *root,
                    tid,
                    transform(
                        // +1 so frame 0 differs from the setup pose (a value-equal move
                        // legitimately skips the subtree — see
                        // `value_equal_rewrites_visit_but_do_not_resync`).
                        Vec3::new((f % 100) as f32 * 0.1 + 1.0, mi as f32 * 0.5, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                );
            }

            // Old-style walk FIRST (read-only): every entity, full parent
            // chain, value-compare against the stale mirrors — the per-frame
            // cost the pre-change sync paid.
            let t1 = std::time::Instant::now();
            let mut old_rows = 0u32;
            let mut all = Vec::new();
            world.for_each_with_component(tid, |ent| all.push(ent));
            for ent in all {
                let Some(local) = world.get::<TransformComponent>(ent, tid) else {
                    continue;
                };
                let (pos, rot, scale) = world_pose_with_ids(&world, ent, &local, tid);
                let world_t = WorldTransformComponent {
                    position: pos,
                    rotation: rot,
                    scale,
                };
                if world.get::<WorldTransformComponent>(ent, wid) != Some(world_t) {
                    old_rows += 1;
                }
            }
            old_total += t1.elapsed();
            assert_eq!(old_rows, 40, "old walk sees exactly the moved rows");

            let t0 = std::time::Instant::now();
            let stats = sync_world_transforms(&mut world, q_roots, q_parented);
            new_total += t0.elapsed();
            if stats.visited != 40 {
                for (mi, root) in movers.iter().enumerate() {
                    let l = world.get::<TransformComponent>(*root, tid).unwrap();
                    let w = world.get::<WorldTransformComponent>(*root, wid).unwrap();
                    println!(
                        "frame {f} mover {mi}: local {:?} world {:?}",
                        l.position, w.position
                    );
                }
                panic!(
                    "visited {} unchanged {} frame {f}",
                    stats.visited, stats.unchanged
                );
            }
        }
        println!(
            "moving scene, {frames} frames, 2040 transform entities, 10 movers × 4 rows: \
             new sync avg {} µs/frame, old-style full walk avg {} µs/frame",
            new_total.as_secs_f64() * 1e6 / frames as f64,
            old_total.as_secs_f64() * 1e6 / frames as f64,
        );
    }

    // ── Structural changes ─────────────────────────────────────────────
    //
    // Every test syncs, applies a structural change, syncs again and
    // requires the audit (full-walk recompute vs stored mirrors) to be
    // clean — the property the change-driven sync must keep.

    fn assert_audit_clean(world: &World, context: &str) {
        let rows = audit_world_transforms(world);
        assert!(rows.is_empty(), "{context}: stale rows {rows:?}");
    }

    fn prepare_queries(world: &mut World) -> (QueryId, QueryId) {
        let q_roots = world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );
        (q_roots, q_parented)
    }

    /// Reparenting an entity into an existing table (the destination table
    /// already holds the new parent's other children) must recompute the
    /// row — and, when the pose changes, its subtree.
    #[test]
    fn reparent_into_existing_table_updates_row_and_subtree() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let pa = world.spawn();
        world.set(pa, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let pb = world.spawn();
        world.set(
            pb,
            tid,
            transform(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        // Give B an extra child so E's destination table already exists.
        let filler = world.spawn_child(pb);
        world.set(
            filler,
            tid,
            transform(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let e = world.spawn_child(pa);
        world.set(
            e,
            tid,
            transform(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let g = world.spawn_child(e);
        world.set(
            g,
            tid,
            transform(Vec3::new(0.0, 0.0, 2.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "settled");

        world.set_parent(e, Some(pb));
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after reparent");

        let we = world.get::<WorldTransformComponent>(e, wid).unwrap();
        assert!(
            (we.position - Vec3::new(10.0, 1.0, 0.0)).length() < 1e-5,
            "{:?}",
            we.position
        );
        let wg = world.get::<WorldTransformComponent>(g, wid).unwrap();
        assert!(
            (wg.position - Vec3::new(10.0, 1.0, 2.0)).length() < 1e-5,
            "{:?}",
            wg.position
        );
    }

    /// `(ChildOf, _)` added to an entity that was already synced as a root:
    /// the row moves into the parented query's match space and must be
    /// recomputed against the new chain.
    #[test]
    fn childof_added_after_sync_recomputes_row() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let p = world.spawn();
        world.set(
            p,
            tid,
            transform(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let e = world.spawn();
        world.set(
            e,
            tid,
            transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "settled");

        world.set_parent(e, Some(p));
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after parenting");

        let we = world.get::<WorldTransformComponent>(e, wid).unwrap();
        assert!(
            (we.position - Vec3::new(6.0, 2.0, 3.0)).length() < 1e-5,
            "{:?}",
            we.position
        );
    }

    /// `TransformComponent` added to an entity that was already parented
    /// (staged load order): the row enters the parented query and must get a
    /// world pose derived through the parent.
    #[test]
    fn transform_added_after_childof_recomputes_row() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let p = world.spawn();
        world.set(
            p,
            tid,
            transform(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let e = world.spawn_child(p);
        sync_world_transforms(&mut world, q_roots, q_parented);
        world.set(
            e,
            tid,
            transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after transform arrives");

        let we = world.get::<WorldTransformComponent>(e, wid).unwrap();
        assert!(
            (we.position - Vec3::new(6.0, 2.0, 3.0)).length() < 1e-5,
            "{:?}",
            we.position
        );
    }

    /// Staged load: a child is synced while its parent still has no
    /// `TransformComponent` (the chain walk breaks at the parent); the
    /// parent's component arriving frames later must re-derive the child.
    #[test]
    fn staged_parent_transform_arrives_after_children() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let r = world.spawn();
        world.set(
            r,
            tid,
            transform(Vec3::new(100.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let p = world.spawn_child(r);
        let c = world.spawn_child(p);
        world.set(
            c,
            tid,
            transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        // Parent has no transform yet: the child's chain stops at it.
        let wc = world.get::<WorldTransformComponent>(c, wid).unwrap();
        assert_eq!(wc.position, Vec3::new(1.0, 2.0, 3.0));

        world.set(
            p,
            tid,
            transform(Vec3::new(0.0, 5.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after parent transform arrives");

        let wc = world.get::<WorldTransformComponent>(c, wid).unwrap();
        assert!(
            (wc.position - Vec3::new(101.0, 7.0, 3.0)).length() < 1e-5,
            "{:?}",
            wc.position
        );
    }

    /// A parent losing `TransformComponent` shortens every descendant's
    /// chain; their tables get no Flecs flag and no value change of their
    /// own, so the sync must catch the structural event another way. The
    /// parent's own stale world mirror is dropped with its transform.
    #[test]
    fn parent_losing_transform_updates_subtree() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let p = world.spawn();
        world.set(
            p,
            tid,
            transform(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let c = world.spawn_child(p);
        world.set(
            c,
            tid,
            transform(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let g = world.spawn_child(c);
        world.set(
            g,
            tid,
            transform(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "settled");
        assert!(
            world
                .get::<WorldTransformComponent>(g, wid)
                .unwrap()
                .position
                == Vec3::new(11.0, 2.0, 0.0)
        );

        world.remove(p, tid);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after parent transform removal");

        // The transform-less parent no longer has a world mirror.
        assert!(world.get::<WorldTransformComponent>(p, wid).is_none());
        // The descendants re-derive from the shortened chain.
        let wc = world.get::<WorldTransformComponent>(c, wid).unwrap();
        assert_eq!(wc.position, Vec3::new(1.0, 0.0, 0.0));
        let wg = world.get::<WorldTransformComponent>(g, wid).unwrap();
        assert_eq!(wg.position, Vec3::new(1.0, 2.0, 0.0));
    }

    /// Clearing the scene and loading it again (fresh rows landing in
    /// previously emptied tables) stays consistent.
    #[test]
    fn scene_clear_and_reload_stays_consistent() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let r = world.spawn();
        world.set(r, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let c = world.spawn_child(r);
        world.set(
            c,
            tid,
            transform(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "first load");

        world.destroy(c);
        world.destroy(r);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after clear");

        // Reload the same shape: new rows land in the emptied tables.
        let r = world.spawn();
        world.set(r, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let c = world.spawn_child(r);
        world.set(
            c,
            tid,
            transform(Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after reload");

        let wc = world.get::<WorldTransformComponent>(c, wid).unwrap();
        assert_eq!(wc.position, Vec3::new(3.0, 0.0, 0.0));
    }

    /// An entity gaining an unrelated component moves to another table; the
    /// world mirrors must stay correct across the move.
    #[test]
    fn unrelated_component_gain_keeps_mirrors_clean() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let r = world.spawn();
        world.set(r, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let e = world.spawn_child(r);
        world.set(
            e,
            tid,
            transform(Vec3::new(1.0, 1.0, 1.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "settled");

        let cid = world.component_init::<CameraComponent>();
        world.set(e, cid, CameraComponent::default());
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after unrelated component");

        let we = world.get::<WorldTransformComponent>(e, wid).unwrap();
        assert_eq!(we.position, Vec3::new(1.0, 1.0, 1.0));
    }

    /// Reparenting a mid-hierarchy parent moves its whole subtree at once:
    /// every moved row (the parent and each descendant) must be re-derived
    /// against the new chain, not only the top row.
    #[test]
    fn reparenting_mid_hierarchy_updates_whole_subtree() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let wid = world.component_init::<WorldTransformComponent>();
        let (q_roots, q_parented) = prepare_queries(&mut world);

        let pa = world.spawn();
        world.set(pa, tid, transform(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        let pb = world.spawn();
        world.set(
            pb,
            tid,
            transform(Vec3::new(0.0, 20.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let c = world.spawn_child(pa);
        world.set(
            c,
            tid,
            transform(Vec3::new(1.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let g = world.spawn_child(c);
        world.set(
            g,
            tid,
            transform(Vec3::new(0.0, 0.0, 5.0), Quat::IDENTITY, Vec3::ONE),
        );
        sync_world_transforms(&mut world, q_roots, q_parented);
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "settled");

        world.set_parent(c, Some(pb));
        sync_world_transforms(&mut world, q_roots, q_parented);
        assert_audit_clean(&world, "after mid-hierarchy reparent");

        let wc = world.get::<WorldTransformComponent>(c, wid).unwrap();
        assert_eq!(wc.position, Vec3::new(1.0, 21.0, 0.0));
        let wg = world.get::<WorldTransformComponent>(g, wid).unwrap();
        assert_eq!(wg.position, Vec3::new(1.0, 21.0, 5.0));
    }
}
