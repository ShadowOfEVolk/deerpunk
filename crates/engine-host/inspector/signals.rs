//! `signals` collection reply builder: turns a [`SignalBusSnapshot`] into the
//! `signals.list` JSON. Pure data over an owned snapshot, built on the sim
//! thread only when the main-thread poll asked (request flag), so the bus's
//! per-event path stays allocation- and lock-free.
//!
//! Full snapshots only, no delta history: the counters are cumulative and
//! move every flowing tick, so a `since` diff would never go quiet.

use serde_json::{json, Value};

use crate::signal_bus::SignalBusSnapshot;

/// `signals.list` reply: one row per registered topic (definition +
/// counters, id order from the snapshot) in the generic `items` array, plus
/// the aggregate `health` block.
pub(crate) fn signals_value(snap: &SignalBusSnapshot, time_secs: f32) -> Value {
    let items: Vec<Value> = snap
        .topics
        .iter()
        .map(|topic| {
            // Metadata was canonicalized (validated JSON) at registration, so
            // the parse cannot fail and yields any JSON value (object, array
            // or scalar) exactly as registered; the empty string means "no
            // metadata".
            let metadata = if topic.def.metadata.is_empty() {
                Value::Null
            } else {
                serde_json::from_str(&topic.def.metadata).unwrap_or(Value::Null)
            };
            let s = &topic.stats;
            json!({
                "id": topic.def.id,
                "name": topic.def.name.as_ref(),
                "metadata": metadata,
                "stats": {
                    "published": s.published,
                    "delivered": s.delivered,
                    "dropped_stale": s.dropped_stale,
                    "rejected_full": s.rejected_full,
                    "rejected_too_large": s.rejected_too_large,
                    "bytes_published": s.bytes_published,
                    "bytes_delivered": s.bytes_delivered,
                    "queued_records": s.queued_records,
                    "queued_bytes": s.queued_bytes,
                },
            })
        })
        .collect();
    json!({
        "time": time_secs,
        "count": items.len(),
        "items": items,
        // Aggregate bus health; counters are cumulative since the current
        // game library was loaded (`reset_dll` zeroes them, `reset_map`
        // keeps them and clears queued occupancy).
        "health": {
            "queued_records": snap.queued_records,
            "queued_bytes": snap.queued_bytes,
            "next_sequence": snap.next_sequence,
            "loans_leased": snap.loans_leased,
            "phases_run": snap.phases_run,
            "drain_installed": snap.drain_installed,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal_bus::{SignalTopicDef, SignalTopicSnapshot, SignalTopicStats};
    use serde_json::json;

    fn topic(id: u32, name: &str, metadata: &str, stats: SignalTopicStats) -> SignalTopicSnapshot {
        SignalTopicSnapshot {
            def: SignalTopicDef {
                id,
                name: name.into(),
                metadata: metadata.to_string(),
            },
            stats,
        }
    }

    fn stats(published: u64, delivered: u64, queued_records: u64) -> SignalTopicStats {
        SignalTopicStats {
            published,
            delivered,
            queued_records,
            ..SignalTopicStats::default()
        }
    }

    fn snapshot(topics: Vec<SignalTopicSnapshot>) -> SignalBusSnapshot {
        SignalBusSnapshot {
            topics,
            queued_records: 7,
            queued_bytes: 91,
            next_sequence: 42,
            loans_leased: 3,
            phases_run: 11,
            drain_installed: true,
        }
    }

    #[test]
    fn rows_carry_definition_and_counters_in_snapshot_order() {
        let snap = snapshot(vec![
            topic(1, "a", "", stats(9, 8, 1)),
            topic(2, "b", "{\"x\":1}", stats(5, 4, 1)),
        ]);
        let value = signals_value(&snap, 1.5);
        assert_eq!(value.get("time"), Some(&json!(1.5)));
        assert_eq!(value.get("count"), Some(&json!(2)));
        let rows = value.get("items").and_then(Value::as_array).unwrap();
        // Row order is the snapshot's (id order); the builder does not sort.
        assert_eq!(rows[0].get("id"), Some(&json!(1)));
        assert_eq!(rows[0].get("name"), Some(&json!("a")));
        assert_eq!(rows[0].get("metadata"), Some(&Value::Null));
        assert_eq!(
            rows[0].get("stats").and_then(|s| s.get("published")),
            Some(&json!(9))
        );
        assert_eq!(rows[1].get("id"), Some(&json!(2)));
        assert_eq!(rows[1].get("metadata"), Some(&json!({ "x": 1 })));
        assert_eq!(
            rows[1].get("stats").and_then(|s| s.get("queued_records")),
            Some(&json!(1))
        );
    }

    #[test]
    fn health_block_mirrors_bus_globals() {
        let value = signals_value(&snapshot(vec![]), 0.0);
        let health = value.get("health").expect("health block");
        assert_eq!(health.get("queued_records"), Some(&json!(7)));
        assert_eq!(health.get("queued_bytes"), Some(&json!(91)));
        assert_eq!(health.get("next_sequence"), Some(&json!(42)));
        assert_eq!(health.get("loans_leased"), Some(&json!(3)));
        assert_eq!(health.get("phases_run"), Some(&json!(11)));
        assert_eq!(health.get("drain_installed"), Some(&json!(true)));
        assert_eq!(value.get("count"), Some(&json!(0)));
        assert_eq!(value.get("items"), Some(&json!([])));
    }
}
