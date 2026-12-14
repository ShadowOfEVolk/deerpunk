//! Datapack / JSON sound event definitions (Kira and tools).

use std::collections::HashMap;

use serde::Deserialize;

/// Merged registry of logical event names → definition.
#[derive(Clone, Debug, Default)]
pub struct SoundEventRegistry {
    pub events: HashMap<String, SoundEventDef>,
}

impl SoundEventRegistry {
    pub fn merge_bank(&mut self, bank: SoundEventBank) {
        for (k, v) in bank.events {
            self.events.insert(k, v);
        }
    }

    pub fn insert(&mut self, id: impl Into<String>, def: SoundEventDef) {
        self.events.insert(id.into(), def);
    }
}

/// `sound_banks/*.json` — many events in one file.
#[derive(Clone, Debug, Deserialize)]
pub struct SoundEventBank {
    #[serde(default)]
    pub events: HashMap<String, SoundEventDef>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SoundEventDef {
    /// One clip.
    Single {
        /// `file://…` or datapack-relative (`sounds/foo.ogg`).
        clip: String,
        #[serde(default = "default_volume")]
        volume: f32,
        #[serde(default)]
        pitch: PitchRange,
        #[serde(default)]
        params: HashMap<String, SoundParamMap>,
        #[serde(default)]
        r#loop: bool,
        /// Stream from disk (chunked background decode) instead of loading
        /// the whole clip into memory. For long tracks (music).
        #[serde(default)]
        stream: bool,
    },
    /// Pick a clip at random each play.
    Random {
        clips: Vec<String>,
        #[serde(default = "default_volume")]
        volume: f32,
        #[serde(default)]
        pitch: PitchRange,
        #[serde(default)]
        params: HashMap<String, SoundParamMap>,
        #[serde(default)]
        r#loop: bool,
        /// See [`SoundEventDef::Single`].
        #[serde(default)]
        stream: bool,
    },
}

fn default_volume() -> f32 {
    1.0
}

/// Pitch multiplier range (`1.0` = unchanged).
#[derive(Clone, Copy, Debug)]
pub struct PitchRange {
    pub min: f32,
    pub max: f32,
}

impl Default for PitchRange {
    fn default() -> Self {
        Self { min: 1.0, max: 1.0 }
    }
}

impl<'de> Deserialize<'de> for PitchRange {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Rep {
            Scalar(f32),
            Pair([f32; 2]),
            Obj { min: f32, max: f32 },
        }
        let check = |min: f32, max: f32| {
            // Reject rather than repair: a reversed pair like `[1.2, 0.8]`
            // is authoring data with an empty sampling range; fail loudly.
            if !min.is_finite() || !max.is_finite() {
                Err(serde::de::Error::custom(
                    "pitch range bounds must be finite",
                ))
            } else if min > max {
                Err(serde::de::Error::custom(format!(
                    "pitch range min {min} > max {max} (reversed bounds)"
                )))
            } else {
                Ok(Self { min, max })
            }
        };
        match Rep::deserialize(deserializer)? {
            Rep::Scalar(v) => check(v, v),
            Rep::Pair([a, b]) => check(a, b),
            Rep::Obj { min, max } => check(min, max),
        }
    }
}

impl PitchRange {
    /// Bounds normalized so `min <= max`; rejects an empty/reversed range.
    pub fn normalized(&self) -> (f32, f32) {
        (self.min.min(self.max), self.min.max(self.max))
    }

    /// Shared pitch sampling for every playback path (streaming, one-shot,
    /// attached). Never panics: equal bounds short-circuit to the value.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> f32 {
        let (min, max) = self.normalized();
        if min >= max {
            min
        } else {
            rng.gen_range(min..=max)
        }
    }
}

/// Maps a gameplay parameter (e.g. `intensity`) to volume/pitch scaling.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct SoundParamMap {
    /// `volume *= lerp(min, max, param)` when param is in 0..1.
    #[serde(default)]
    pub volume: Option<ParamLerp>,
    #[serde(default)]
    pub pitch: Option<ParamLerp>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct ParamLerp {
    pub min: f32,
    pub max: f32,
}

impl SoundEventDef {
    pub fn is_loop(&self) -> bool {
        match self {
            Self::Single { r#loop, .. } => *r#loop,
            Self::Random { r#loop, .. } => *r#loop,
        }
    }

    /// `stream: true` in the bank: play from disk with chunked background
    /// decode instead of a full in-memory load.
    pub fn is_stream(&self) -> bool {
        match self {
            Self::Single { stream, .. } => *stream,
            Self::Random { stream, .. } => *stream,
        }
    }

    pub fn pick_clip<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Option<&str> {
        match self {
            Self::Single { clip, .. } => Some(clip.as_str()),
            Self::Random { clips, .. } => {
                if clips.is_empty() {
                    None
                } else {
                    let i = rng.gen_range(0..clips.len());
                    Some(clips[i].as_str())
                }
            }
        }
    }

    pub fn base_volume(&self) -> f32 {
        match self {
            Self::Single { volume, .. } | Self::Random { volume, .. } => *volume,
        }
    }

    pub fn pitch_range(&self) -> PitchRange {
        match self {
            Self::Single { pitch, .. } | Self::Random { pitch, .. } => *pitch,
        }
    }

    pub fn params_map(&self) -> &HashMap<String, SoundParamMap> {
        match self {
            Self::Single { params, .. } | Self::Random { params, .. } => params,
        }
    }
}

/// Normalize event path from gameplay / network (`event:/foo` → `foo`).
pub fn normalize_event_id(event: &str) -> &str {
    event
        .strip_prefix("event:/")
        .or_else(|| event.strip_prefix("event:"))
        .unwrap_or(event)
}
#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> PitchRange {
        serde_json::from_str(json).expect("parse pitch")
    }

    #[test]
    fn pitch_range_rejects_reversed_and_nonfinite() {
        // Reversed bounds: rejected with a useful serde error, not repaired.
        assert!(serde_json::from_str::<PitchRange>("[1.2, 0.8]")
            .unwrap_err()
            .to_string()
            .contains("reversed"));
        assert!(
            serde_json::from_str::<PitchRange>("{ \"min\": 2.0, \"max\": 1.0 }")
                .unwrap_err()
                .to_string()
                .contains("reversed")
        );
        assert!(serde_json::from_str::<PitchRange>("NaN").is_err());
    }

    #[test]
    fn pitch_range_valid_bounds_and_safe_sampling() {
        // Equal bounds: sample short-circuits instead of gen_range panic.
        let r = parse("1.5");
        assert_eq!(r.normalized(), (1.5, 1.5));
        let mut rng = rand::thread_rng();
        assert_eq!(r.sample(&mut rng), 1.5);

        // Valid bounds: samples stay inside.
        let r = parse("{ \"min\": 0.5, \"max\": 2.0 }");
        assert_eq!(r.normalized(), (0.5, 2.0));
        for _ in 0..64 {
            let p = r.sample(&mut rng);
            assert!((0.5..=2.0).contains(&p));
        }

        // Direct construction with bad bounds still cannot panic at playback.
        let r = PitchRange {
            min: 1.2,
            max: f32::NAN,
        };
        assert_eq!(r.normalized(), (1.2, 1.2));
        assert_eq!(r.sample(&mut rng), 1.2);
    }
}
