# Deerpunk

- Use English for engine code, comments, Rustdoc, technical docs, logs and diagnostics. Follow existing localization for translated strings.
- Use the `log` crate. The logger already prints the target. Reuse a short, stable subsystem target (e.g. `target: "ui"`) when the default module path is noisy. Keep subsystem tags out of the message body. Direct printing is reserved for Cargo directives in `build.rs` and the cvar console printer. No `dbg!` in engine code.
- Keep prototypes local to the owning subsystem. Label stubs explicitly. A failed asset load or backend initialization must remain visible to callers, even when a supported fallback exists.
- Preserve unrelated edits, including uncommitted work. Update generated bindings through their source of truth.

## Engine contracts

- Preserve GoldSrc asset interpretation and coordinate conventions. Check offsets, counts and allocation sizes before using untrusted asset data.
- Carry the camera quaternion from entity transform through extraction to the view basis. Euler angles belong only at mouse input and UI/debug display. Reconstructing the view with `look_at` or `look_to` and an up hint loses roll and can collapse yaw near the poles.
- The server validates client requests. Keep one-shot events separate from replicated state that must survive late joins and re-entry.
- Across DLLs, use explicit ABI-safe layouts and document ownership, release and callback lifetimes. Validate foreign inputs at the boundary. Explain non-obvious unsafe invariants in `// SAFETY:` comments.

## Verification

- Run relevant checks from `.github/workflows/rust.yml`. For SDK or MethodDB changes, include the ABI check and affected game libraries. Report checks run and remaining gaps. Preserve existing test coverage.
- Add Rust unit or integration tests only for critical or near-critical paths such as ECS, physics, networking, scene and texture data, parsers and FFI/MethodDB.
- For debug UI, cvars, console commands and cosmetic rendering, use a compile check when sufficient. Use a smoke run or human visual review for loading or rendering risks. Avoid assertions on pixel equality, console drawing or debug text formatting.
- Support performance claims with comparable measurements and state the conditions.
