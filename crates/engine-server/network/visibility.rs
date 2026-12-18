//! PVS (potentially visible set) gating on top of AOI.
//!
//! The map is partitioned into zones by the game; each zone carries a
//! visibility row — a bitset over zones saying which zones are reachable
//! from it. A player's relevance set is the row of the zone its pawn
//! currently occupies. AOI still applies on top: an entity must be inside
//! the distance radius AND in the player's PVS to stream.
//!
//! Unconfigured (no [`Visibility::configure`] call yet) the whole feature is
//! off and replication behaves exactly as before. Entities without zone
//! membership and players without a PVS row bypass only the PVS check
//! (AOI still gates them); a player's own pawn is always relevant. Dormant
//! entities follow their existing broadcast contract and never reach this
//! filter.

use std::collections::HashMap;

/// Max number of zones; rows are `ceil(count / 8)` bytes each.
const MAX_ZONES: u32 = 65536;

/// Sparse zone → PVS row table plus per-player state.
///
/// Row storage: one `Vec<u8>` per configured zone, allocated on demand by
/// [`Visibility::set_zone_pvs`] — no upfront quadratic memory for a 64k zone
/// map. Player rows are never copied: selection stores the zone index and
/// [`Visibility::visible`] reads through it.
#[derive(Default)]
pub struct Visibility {
    /// Number of zones; 0 = feature disabled.
    count: u32,
    /// Row length in bytes: `ceil(count / 8)`; 0 while disabled.
    row_len: usize,
    /// zone index → row (LSB-first over zone indices). Missing zone = no
    /// membership, which clears any PVS restriction for it.
    zone_rows: HashMap<u32, Vec<u8>>,
    /// Player slot → its PVS source (zone selection or explicit mask);
    /// last writer wins, absent = no restriction.
    player_pvs: HashMap<u32, PlayerPvs>,
    /// Player slot → entity id of its pawn (`None` until set).
    pawns: HashMap<u32, Option<u64>>,
    /// Entity → zones it belongs to (first entry gates; all entries count
    /// for visibility). Kept so removal clears membership before first join.
    entity_zones: HashMap<u64, Vec<u32>>,
    /// Set when any membership / row / player assignment actually changed;
    /// consumed by the AOI stage to force one stationary full sweep.
    changed: bool,
}

/// Error returned by the public [`Visibility`] mutators.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub enum VisibilityError {
    /// Bad zone index, count or mask length.
    InvalidArgument,
    /// Mutator called before [`Visibility::configure`].
    NotConfigured,
    /// [`Visibility::set_player_zone`] on a zone with no loaded row.
    MissingRow,
}

/// A player slot's PVS source: last writer wins. `Zone` selects the shared
/// row of a zone; `Mask` is an explicit per-player row.
#[derive(PartialEq, Eq)]
enum PlayerPvs {
    Zone(u32),
    Mask(Vec<u8>),
}

impl Visibility {
    /// Enable PVS with `count` zones. Clears all prior state (rows must be
    /// reloaded).
    pub fn configure(&mut self, count: u32) -> Result<(), VisibilityError> {
        if count == 0 || count > MAX_ZONES {
            return Err(VisibilityError::InvalidArgument);
        }
        self.count = count;
        self.row_len = count.div_ceil(8) as usize;
        self.zone_rows.clear();
        self.player_pvs.clear();
        self.entity_zones.clear();
        self.pawns.clear();
        self.changed = true;
        Ok(())
    }

    /// Set which zones an entity belongs to. An empty slice clears the
    /// entity's membership (it becomes visible to everyone again).
    pub fn set_zones(&mut self, entity: u64, zones: &[u32]) -> Result<(), VisibilityError> {
        if !self.enabled() {
            return Err(VisibilityError::NotConfigured);
        }
        for &z in zones {
            if z >= self.count {
                return Err(VisibilityError::InvalidArgument);
            }
        }
        if zones.is_empty() {
            if self.entity_zones.remove(&entity).is_some() {
                self.changed = true;
            }
            return Ok(());
        }
        match self.entity_zones.get_mut(&entity) {
            // Equal assignment: no copy, no invalidation.
            Some(prev) if prev == zones => {}
            Some(prev) => {
                prev.clear();
                prev.extend_from_slice(zones);
                self.changed = true;
            }
            None => {
                self.entity_zones.insert(entity, zones.to_vec());
                self.changed = true;
            }
        }
        Ok(())
    }

    /// Drop an entity's zone membership entirely.
    pub fn clear_zones(&mut self, entity: u64) -> Result<(), VisibilityError> {
        if self.entity_zones.remove(&entity).is_some() {
            self.changed = true;
        }
        Ok(())
    }

    /// Load the PVS row for one zone. Rows are stored, not copied per
    /// player — players select a zone by index.
    pub fn set_zone_pvs(&mut self, zone: u32, mask: &[u8]) -> Result<(), VisibilityError> {
        if !self.enabled() {
            return Err(VisibilityError::NotConfigured);
        }
        if zone >= self.count {
            return Err(VisibilityError::InvalidArgument);
        }
        if mask.len() != self.row_len {
            return Err(VisibilityError::InvalidArgument);
        }
        let row = mask;
        match self.zone_rows.get_mut(&zone) {
            Some(prev) if prev == row => {}
            // Reuse the existing row's capacity instead of reallocating.
            Some(prev) => {
                prev.clear();
                prev.extend_from_slice(row);
                self.changed = true;
            }
            None => {
                self.zone_rows.insert(zone, row.to_vec());
                self.changed = true;
            }
        }
        Ok(())
    }

    /// Assign a player to a zone: its PVS becomes that zone's row. The row
    /// must already be loaded via [`Visibility::set_zone_pvs`]; use
    /// [`Visibility::clear_player_pvs`] to lift the restriction instead.
    pub fn set_player_zone(&mut self, slot: u32, zone: u32) -> Result<(), VisibilityError> {
        if !self.enabled() {
            return Err(VisibilityError::NotConfigured);
        }
        if zone >= self.count {
            return Err(VisibilityError::InvalidArgument);
        }
        if !self.zone_rows.contains_key(&zone) {
            return Err(VisibilityError::MissingRow);
        }
        let entry = PlayerPvs::Zone(zone);
        if self.player_pvs.get(&slot) != Some(&entry) {
            self.player_pvs.insert(slot, entry);
            self.changed = true;
        }
        Ok(())
    }

    /// Override a player's PVS with an explicit row. An all-zero mask hides
    /// every zoned object for that player. The mask must be exactly
    /// `ceil(count / 8)` bytes — no trailing padding accepted.
    pub fn set_player_pvs(&mut self, slot: u32, mask: &[u8]) -> Result<(), VisibilityError> {
        if !self.enabled() {
            return Err(VisibilityError::NotConfigured);
        }
        if mask.len() != self.row_len {
            return Err(VisibilityError::InvalidArgument);
        }
        match self.player_pvs.get_mut(&slot) {
            Some(PlayerPvs::Mask(prev)) if prev == mask => return Ok(()),
            Some(PlayerPvs::Mask(prev)) => prev.copy_from_slice(mask),
            _ => {
                self.player_pvs.insert(slot, PlayerPvs::Mask(mask.to_vec()));
            }
        }
        self.changed = true;
        Ok(())
    }

    /// Lift the PVS restriction for a player (sees all zoned objects, AOI
    /// still applies). No-op when the player had no PVS.
    pub fn clear_player_pvs(&mut self, slot: u32) -> Result<(), VisibilityError> {
        if self.player_pvs.remove(&slot).is_some() {
            self.changed = true;
        }
        Ok(())
    }

    /// Record the pawn entity of a player slot (its pawn is always visible
    /// to it, even when zoned out of the pawn's own zone). A pawn change
    /// invalidates the AOI cache so the gate re-sweeps for that slot.
    pub fn set_pawn(&mut self, slot: u32, entity: Option<u64>) {
        if self.pawns.get(&slot) != Some(&entity) {
            self.pawns.insert(slot, entity);
            self.changed = true;
        }
    }

    /// PVS-only relevance of `entity` for `slot`. True when the feature is
    /// disabled, the player has no PVS, or the entity has no membership;
    /// otherwise the entity's zones must intersect the player's row.
    pub fn visible(&self, slot: u32, entity: u64) -> bool {
        if !self.enabled() {
            return true;
        }
        let row: &[u8] = match self.player_pvs.get(&slot) {
            Some(PlayerPvs::Mask(row)) => row,
            Some(PlayerPvs::Zone(zone)) => match self.zone_rows.get(zone) {
                Some(row) => row,
                // Row was never loaded (or reconfigured away): no gate.
                None => return true,
            },
            // Player without any PVS: bypasses the PVS check.
            None => return true,
        };
        let Some(zones) = self.entity_zones.get(&entity) else {
            // Entity without membership: visible everywhere.
            return true;
        };
        zones
            .iter()
            .any(|&z| row[(z / 8) as usize] & (1 << (z % 8)) != 0)
    }

    /// Is `entity` the pawn of `slot`?
    pub fn is_pawn(&self, slot: u32, entity: u64) -> bool {
        matches!(&self.pawns.get(&slot), Some(Some(e)) if *e == entity)
    }

    /// Drop all per-player state for a disconnected slot.
    pub fn remove_player(&mut self, slot: u32) {
        self.player_pvs.remove(&slot);
        self.pawns.remove(&slot);
    }

    /// Drop an entity's zone membership (safe to call before it ever joins
    /// the replication set).
    pub fn remove_entity(&mut self, entity: u64) {
        self.entity_zones.remove(&entity);
    }

    /// Take the change flag: true if any membership / row / player state
    /// changed since the last take. Drives a stationary full AOI sweep.
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// Reset to the unconfigured (disabled) state for a new map.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn enabled(&self) -> bool {
        self.count != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16 zones → 2-byte rows. Helpers build LSB-first masks.
    fn row(zones: &[u32]) -> Vec<u8> {
        let mut r = vec![0u8; 2];
        for &z in zones {
            r[(z / 8) as usize] |= 1 << (z % 8);
        }
        r
    }

    #[test]
    fn configure_rejects_bad_counts() {
        let mut v = Visibility::default();
        assert_eq!(v.configure(0), Err(VisibilityError::InvalidArgument));
        assert_eq!(v.configure(65537), Err(VisibilityError::InvalidArgument));
        assert!(v.configure(65536).is_ok());
    }

    #[test]
    fn unconfigured_setters_err_clears_noop() {
        let mut v = Visibility::default();
        assert!(v.visible(1, 42));
        // Setters require configuration; clears stay no-op.
        assert_eq!(v.set_zones(42, &[0]), Err(VisibilityError::NotConfigured));
        assert_eq!(
            v.set_zone_pvs(0, &[0xff, 0xff]),
            Err(VisibilityError::NotConfigured)
        );
        assert_eq!(v.set_player_zone(1, 0), Err(VisibilityError::NotConfigured));
        assert_eq!(
            v.set_player_pvs(1, &[0xff]),
            Err(VisibilityError::NotConfigured)
        );
        assert!(v.clear_player_pvs(1).is_ok());
        assert!(v.clear_zones(42).is_ok());
        assert!(!v.take_changed());
        // Pawn setter is internal (no Result) and must not panic pre-config.
        v.set_pawn(1, Some(42));
        assert!(v.visible(1, 42));
    }

    #[test]
    fn validation_before_mutation() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        assert_eq!(v.set_zones(1, &[16]), Err(VisibilityError::InvalidArgument));
        assert_eq!(
            v.set_zone_pvs(16, &[0, 0]),
            Err(VisibilityError::InvalidArgument)
        );
        assert_eq!(
            v.set_player_zone(1, 16),
            Err(VisibilityError::InvalidArgument)
        );
        // Failed calls must not leave partial state behind.
        assert!(v.entity_zones.is_empty());
        assert!(v.zone_rows.is_empty());
        assert!(v.player_pvs.is_empty());
    }

    #[test]
    fn row_length_validated() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        assert!(v.set_zone_pvs(0, &[0xff]).is_err());
        assert!(v.set_player_pvs(1, &[0xff]).is_err());
        // Both zone rows and direct player masks must be exactly row_len.
        assert!(v.set_zone_pvs(0, &[0xff, 0x00, 0xaa]).is_err());
        assert!(v.set_player_pvs(1, &[0xff, 0x00, 0xaa]).is_err());
    }

    #[test]
    fn zoned_entity_hidden_without_row_bit() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0, 1])).unwrap();
        v.set_zones(100, &[2]).unwrap();
        v.set_player_zone(1, 0).unwrap();
        assert!(!v.visible(1, 100));
        // Widening zone 0's row makes it visible; no state copy needed.
        v.set_zone_pvs(0, &row(&[0, 1, 2])).unwrap();
        assert!(v.visible(1, 100));
    }

    #[test]
    fn unzoned_entity_and_unrestricted_player_bypass_pvs() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_player_zone(1, 0).unwrap();
        // Entity without membership: visible everywhere.
        assert!(v.visible(1, 7));
        // Player without any PVS: bypasses only PVS.
        assert!(v.visible(2, 7));
    }

    #[test]
    fn empty_membership_clears_restriction() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_zones(5, &[1]).unwrap();
        v.set_player_zone(1, 0).unwrap();
        assert!(!v.visible(1, 5));
        v.set_zones(5, &[]).unwrap();
        assert!(v.visible(1, 5));
        assert!(v.entity_zones.get(&5).is_none());
    }

    #[test]
    fn all_zero_mask_hides_zoned_objects() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_zones(5, &[0]).unwrap();
        v.set_player_pvs(1, &row(&[])).unwrap();
        assert!(!v.visible(1, 5));
        // Unzoned entity still passes.
        assert!(v.visible(1, 6));
    }

    #[test]
    fn direct_mask_then_zone_then_clear_last_writer_wins() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        // Zone selection on a rowless zone is a MissingRow state error.
        assert_eq!(v.set_player_zone(1, 3), Err(VisibilityError::MissingRow));
        v.set_zone_pvs(3, &row(&[3])).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_player_zone(1, 0).unwrap();
        // Unzoned entity: visible under any mask.
        assert!(v.visible(1, 4));
        v.set_zones(4, &[3]).unwrap();
        assert!(!v.visible(1, 4)); // zone 0 row hides zone 3
                                   // Direct mask overrides the zone selection.
        v.set_player_pvs(1, &row(&[3])).unwrap();
        assert!(v.visible(1, 4));
        // Zone assignment replaces the mask (last writer wins).
        v.set_player_zone(1, 3).unwrap();
        assert!(v.visible(1, 4));
        v.set_zone_pvs(3, &row(&[7])).unwrap();
        assert!(!v.visible(1, 4));
        // Explicit clear returns to unrestricted, NOT the zone row.
        v.clear_player_pvs(1).unwrap();
        assert!(v.visible(1, 4));
    }

    #[test]
    fn pawn_always_visible_to_owner() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_zones(9, &[1]).unwrap();
        v.set_player_zone(1, 0).unwrap();
        assert!(!v.visible(1, 9));
        v.set_pawn(1, Some(9));
        assert!(v.is_pawn(1, 9));
        assert!(!v.is_pawn(2, 9));
        // Pawn change invalidates the sweep flag like membership changes do.
        assert!(v.take_changed());
        v.set_pawn(1, Some(9)); // same pawn again: no invalidation
        assert!(!v.take_changed());
        v.set_pawn(1, None);
        assert!(v.take_changed());
    }

    #[test]
    fn remove_entity_clears_membership_before_join() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_player_zone(1, 0).unwrap();
        v.remove_entity(123); // never zoned, never joined: no panic
                              // Zone 1 is not in zone 0's row → hidden.
        v.set_zones(123, &[1]).unwrap();
        assert!(!v.visible(1, 123));
        v.remove_entity(123);
        assert!(v.visible(1, 123));
        v.clear_zones(123).unwrap(); // clearing absent entity is a no-op
    }

    #[test]
    fn remove_player_drops_all_state() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_zones(5, &[1]).unwrap();
        v.set_player_zone(1, 0).unwrap();
        v.set_pawn(1, Some(5));
        v.remove_player(1);
        // Without a PVS the player is unrestricted again.
        assert!(v.visible(1, 5));
        assert!(!v.is_pawn(1, 5));
    }

    #[test]
    fn changed_flag_tracks_real_changes_only() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        assert!(v.take_changed());
        assert!(!v.take_changed());
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        assert!(v.take_changed());
        // Same row again: no change.
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        assert!(!v.take_changed());
        v.set_zones(1, &[0]).unwrap();
        assert!(v.take_changed());
        v.set_zones(1, &[0]).unwrap();
        assert!(!v.take_changed());
        v.set_player_zone(1, 0).unwrap();
        assert!(v.take_changed());
        v.set_player_zone(1, 0).unwrap();
        assert!(!v.take_changed());
        v.set_player_pvs(1, &row(&[1])).unwrap(); // replaces zone: change
        assert!(v.take_changed());
        v.set_player_pvs(1, &row(&[1])).unwrap(); // same mask: no change
        assert!(!v.take_changed());
        v.clear_player_pvs(1).unwrap(); // had state → change
        assert!(v.take_changed());
        v.clear_player_pvs(1).unwrap(); // nothing left → no change
        assert!(!v.take_changed());
        v.clear_zones(1).unwrap();
        assert!(v.take_changed());
        v.clear_zones(1).unwrap();
        assert!(!v.take_changed());
    }

    #[test]
    fn reconfigure_and_reset_clear_state() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[0])).unwrap();
        v.set_player_zone(1, 0).unwrap();
        v.set_pawn(1, Some(5));
        v.set_zones(5, &[0]).unwrap();
        v.configure(8).unwrap();
        assert!(v.zone_rows.is_empty() && v.player_pvs.is_empty() && v.entity_zones.is_empty());
        assert!(v.pawns.is_empty());
        // Rows must be reloaded after reconfigure.
        assert!(v.set_player_zone(1, 0).is_err());
        v.reset();
        assert!(!v.enabled());
        assert!(v.visible(1, 5));
    }

    #[test]
    fn multi_zone_membership_any_bit_matches() {
        let mut v = Visibility::default();
        v.configure(16).unwrap();
        v.set_zone_pvs(0, &row(&[2])).unwrap();
        v.set_zone_pvs(1, &row(&[7])).unwrap();
        v.set_zones(5, &[3, 7]).unwrap();
        v.set_player_zone(1, 0).unwrap();
        assert!(!v.visible(1, 5));
        v.set_player_zone(1, 1).unwrap();
        assert!(v.visible(1, 5));
    }
}
