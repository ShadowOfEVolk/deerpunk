//! Persist / load host configs under `{gamedir}/configs/` (Xash-style split).
//!
//! - `video.cfg`  — cvars with [`crate::cvar::RENDERINFO`]
//! - `config.cfg` — keybinds + cvars with [`crate::cvar::ARCHIVE`]
//! - `autoexec.cfg` — user script (never overwritten by the engine)

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::binds::{self, key_name};
use crate::cmd::CmdSystem;
use crate::cvar::{self, CvarSystem};
use crate::fs::FileSystem;

const VIDEO_CFG: &str = "configs/video.cfg";
const CONFIG_CFG: &str = "configs/config.cfg";
const AUTOEXEC_CFG: &str = "configs/autoexec.cfg";

/// Exec archived configs then autoexec (host owns the order — like valve.rc fallback).
pub fn exec_startup(cmd: &CmdSystem, fs: &FileSystem) {
    exec_if_exists(cmd, fs, VIDEO_CFG);
    exec_if_exists(cmd, fs, CONFIG_CFG);
    exec_if_exists(cmd, fs, AUTOEXEC_CFG);
}

/// Write `video.cfg` + `config.cfg` (atomic `.new` → rename).
pub fn write_all(cvar: &CvarSystem, fs: &FileSystem) {
    if let Err(e) = write_video_cfg(cvar, fs) {
        log::warn!("[cfg] write {VIDEO_CFG}: {e}");
    }
    if let Err(e) = write_config_cfg(cvar, fs) {
        log::warn!("[cfg] write {CONFIG_CFG}: {e}");
    }
}

fn exec_if_exists(cmd: &CmdSystem, fs: &FileSystem, rel: &str) {
    let path = fs.resolve_path(rel);
    if !path.is_file() {
        return;
    }
    log::info!("[cfg] exec {}", path.display());
    cmd.exec_script_file(&path.to_string_lossy());
}

fn write_video_cfg(cvar: &CvarSystem, fs: &FileSystem) -> std::io::Result<()> {
    let path = fs.resolve_path(VIDEO_CFG);
    ensure_parent(&path)?;
    let mut body = String::new();
    body.push_str("// video.cfg — renderer archive (RENDERINFO). Auto-written.\n");
    for (name, value) in cvar.dump_flagged(cvar::RENDERINFO) {
        push_cvar_line(&mut body, &name, &value);
    }
    atomic_write(&path, &body)
}

fn write_config_cfg(cvar: &CvarSystem, fs: &FileSystem) -> std::io::Result<()> {
    let path = fs.resolve_path(CONFIG_CFG);
    ensure_parent(&path)?;
    let mut body = String::new();
    body.push_str("// config.cfg — binds + ARCHIVE cvars. Auto-written.\n");
    body.push_str("unbindall\n");
    for (key, command) in binds::global().list() {
        body.push_str(&format!(
            "bind \"{}\" \"{}\"\n",
            escape_cfg(key_name(key).as_str()),
            escape_cfg(&command)
        ));
    }
    for (device, action, scale) in binds::global().list_axis() {
        body.push_str(&format!(
            "bindaxis \"joy_axis{device}\" \"{}\" {scale}\n",
            action.name()
        ));
    }
    body.push('\n');
    for (name, value) in cvar.dump_flagged(cvar::ARCHIVE) {
        push_cvar_line(&mut body, &name, &value);
    }
    atomic_write(&path, &body)
}

fn push_cvar_line(out: &mut String, name: &str, value: &str) {
    // Quote anything the tokenizer would re-split or unescape (`;` splits
    // statements, whitespace splits args, `"`/`\` are escaped) so the value
    // survives the config round-trip.
    if value.is_empty()
        || value.contains(char::is_whitespace)
        || value.contains(';')
        || value.contains('"')
        || value.contains('\\')
    {
        out.push_str(&format!("{name} \"{}\"\n", escape_cfg(value)));
    } else {
        out.push_str(&format!("{name} {value}\n"));
    }
}

fn escape_cfg(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn ensure_parent(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn atomic_write(path: &Path, body: &str) -> std::io::Result<()> {
    let tmp = PathBuf::from(format!("{}.new", path.display()));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(body.as_bytes())?;
        f.flush()?;
        f.sync_all()?;
    }
    // Plain rename replaces the destination atomically on both Unix and
    // Windows (`MOVEFILE_REPLACE_EXISTING`); removing the destination first
    // would leave no config behind on a failed replacement.
    fs::rename(&tmp, path)?;
    log::info!("[cfg] wrote {}", path.display());
    Ok(())
}

/// Reverse [`escape_cfg`]: `\\` → `\`, `\"` → `"`, scanned left to right.
pub(crate) fn unescape_cfg(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("deerpunk-cfgio-{}-{}.cfg", tag, std::process::id()));
        p
    }

    /// A failed write must leave the previous config untouched.
    #[test]
    fn failed_write_preserves_old_file() {
        let path = temp_path("fail");
        fs::write(&path, "old contents").unwrap();
        // `path.new` as a directory makes the temp-file creation fail before
        // any replacement can happen.
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        fs::create_dir(&tmp).unwrap();
        assert!(atomic_write(&path, "new contents").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "old contents");
        fs::remove_dir(&tmp).unwrap();
        fs::remove_file(&path).unwrap();
    }

    /// A successful save replaces the old file and leaves no `.new` behind.
    #[test]
    fn successful_write_replaces_file() {
        let path = temp_path("ok");
        fs::write(&path, "old contents").unwrap();
        atomic_write(&path, "new contents").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new contents");
        assert!(!PathBuf::from(format!("{}.new", path.display())).exists());
        fs::remove_file(&path).unwrap();
    }

    /// Escaped values written by `push_cvar_line` must read back unchanged.
    #[test]
    fn cvar_line_round_trip_through_tokenizer() {
        let values = [
            "",
            "hello world",
            "a;b",
            "a\"b",
            "a\\b",
            "C:\\maps\\my map",
            "42",
        ];
        let mut body = String::new();
        for (i, v) in values.iter().enumerate() {
            push_cvar_line(&mut body, &format!("set{i}"), v);
        }
        let path = temp_path("roundtrip");
        fs::write(&path, &body).unwrap();

        let cvar = Box::new(crate::cvar::CvarSystem::new());
        let fs = Box::new(crate::fs::FileSystem::new());
        let mut cmd = crate::cmd::CmdSystem::new();
        cmd.set_refs(&cvar, &fs);
        cmd.exec_script_file(path.to_str().unwrap());
        for (i, v) in values.iter().enumerate() {
            let name = format!("set{i}");
            assert_eq!(
                cvar.with_string(&name, |got| got.to_string()),
                Some((*v).to_string()),
                "round-trip failed for {v:?} (line: {:?})",
                body.lines().nth(i)
            );
        }
        fs::remove_file(&path).unwrap();
    }

    /// Issue #8 end to end over the real config files: custom `video.cfg`
    /// (RENDERINFO cvars) and `config.cfg` (binds) are exec'd at startup,
    /// then the shutdown gate decides. A failed/late/interrupted startup
    /// (`can_save_configs() == false`) must leave both files byte-identical;
    /// a completed startup rewrites changed cvars while keeping the user's
    /// binds. Mirrors the exact branch in `Host::shutdown`.
    #[test]
    fn unread_configs_survive_failed_startup_and_saved_after_complete_one() {
        let dir = std::env::temp_dir().join(format!("deerpunk-cfg-gate-{}", std::process::id()));
        fs::create_dir_all(dir.join("configs")).unwrap();
        let video = dir.join("configs/video.cfg");
        let config = dir.join("configs/config.cfg");
        fs::write(&video, "cfg_gate_video 3\n").unwrap();
        fs::write(
            &config,
            "unbindall\nbind \"F\" \"+forward\"\nbind \"TAB\" \"impulse 10\"\n",
        )
        .unwrap();
        let video_before = fs::read(&video).unwrap();
        let config_before = fs::read(&config).unwrap();

        let cvar = Box::new(crate::cvar::CvarSystem::new());
        let mut fsys = Box::new(crate::fs::FileSystem::new());
        fsys.set_gamedir(&dir);
        let mut cmd = crate::cmd::CmdSystem::new();
        cmd.set_refs(&cvar, &fsys);
        binds::Binds::register_commands(&mut cmd);
        cvar.register("cfg_gate_video", "0", cvar::RENDERINFO);
        exec_startup(&cmd, &fsys);

        // The configs were actually read: custom values landed in the live
        // systems, including the binds.
        assert_eq!(
            cvar.with_string("cfg_gate_video", |v| v.to_string()),
            Some("3".into())
        );
        assert!(binds::global()
            .list()
            .iter()
            .any(|(k, c)| key_name(*k) == "f" && c == "+forward"));

        // Interrupted / failed / delayed startup: shutdown must not touch
        // the files the engine never would have read defaults over.
        let mut failed = crate::StartupState::AwaitingServerDll;
        failed.on_server_dll_failed("missing DLL".into());
        if failed.can_save_configs() {
            write_all(&cvar, &fsys);
        }
        assert_eq!(
            fs::read(&video).unwrap(),
            video_before,
            "video.cfg rewritten"
        );
        assert_eq!(
            fs::read(&config).unwrap(),
            config_before,
            "config.cfg rewritten"
        );

        // Completed startup: cvar changes persist; binds survive the save.
        cvar.set_or_create("cfg_gate_video", "1");
        let mut started = crate::StartupState::AwaitingServerDll;
        started.on_server_dll_started();
        if started.can_save_configs() {
            write_all(&cvar, &fsys);
        }
        let video_after = fs::read_to_string(&video).unwrap();
        let config_after = fs::read_to_string(&config).unwrap();
        assert!(
            video_after.contains("cfg_gate_video 1"),
            "changed cvar not saved: {video_after}"
        );
        assert!(
            config_after.contains(r#"bind "tab" "impulse 10""#),
            "custom bind lost: {config_after}"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
