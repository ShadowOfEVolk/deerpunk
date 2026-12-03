//! Link-time setup for the engine binary.
//!
//! The bundled SDL2 (`sdl2-sys` feature `bundled`) ends up next to the binary
//! in `target/<profile>`. `cargo run` puts that directory on the dynamic
//! library path; a direct launch of the binary does not, and the loader fails
//! on `@rpath/libSDL2-2.0.0.dylib`. The `@executable_path` rpath makes
//! `target/<profile>/deerpunk` start on its own.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    }
}
