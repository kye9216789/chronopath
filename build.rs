use std::{env, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src/cuda/bridge.c");
    if env::var_os("CARGO_FEATURE_CUDA").is_some()
        && env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux"
    {
        let out = env::var("OUT_DIR").unwrap();
        let obj = format!("{out}/cuda.o");
        assert!(
            Command::new("cc")
                .args(["-O2", "-fPIC", "-c", "src/cuda/bridge.c", "-o", &obj])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("ar")
                .args(["rcs", &format!("{out}/libcpcuda.a"), &obj])
                .status()
                .unwrap()
                .success()
        );
        println!("cargo:rustc-link-search=native={out}");
        println!("cargo:rustc-link-lib=static=cpcuda");
        println!("cargo:rustc-link-lib=dl");
    }
    println!("cargo:rerun-if-changed=src/metal/bridge.m");
    if env::var_os("CARGO_FEATURE_METAL").is_none()
        || env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos"
    {
        return;
    }
    let out = env::var("OUT_DIR").unwrap();
    let obj = format!("{out}/bridge.o");
    assert!(
        Command::new("xcrun")
            .args([
                "clang",
                "-O2",
                "-fobjc-arc",
                "-c",
                "src/metal/bridge.m",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("ar")
            .args(["rcs", &format!("{out}/libcpmetal.a"), &obj])
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=cpmetal");
    for f in ["Metal", "Foundation"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }
}
