use std::env;
use std::fs;
use std::path::PathBuf;

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    assert!(hex.len() % 2 == 0);
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
}

/// Minimal dependency-free parser for `test_vectors/test_vectors.json`.
fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let board = env::var("CORTEX_M_BOARD").unwrap_or_else(|_| "an505".to_owned());
    let link_name = match board.as_str() {
        "an505" => "memory_an505.x",
        "an547" => "memory_an547.x",
        other => panic!("unsupported CORTEX_M_BOARD={other} (expected an505 or an547)"),
    };
    let link_script = manifest_dir.join(link_name);
    println!("cargo::rustc-check-cfg=cfg(expect_mve)");
    println!("cargo::rerun-if-env-changed=CORTEX_M_BOARD");
    println!("cargo::rerun-if-env-changed=CORTEX_M_EXPECT_MVE");
    if env::var("CORTEX_M_EXPECT_MVE").ok().as_deref() == Some("1") {
        println!("cargo::rustc-cfg=expect_mve");
    }
    println!("cargo::rerun-if-changed={}", link_script.display());
    println!("cargo::rustc-link-search={}", manifest_dir.display());
    println!("cargo::rustc-link-arg=-T{link_name}");

    let tv_path = manifest_dir.join("../../test_vectors/test_vectors.json");
    println!("cargo::rerun-if-changed={}", tv_path.display());
    let text = fs::read_to_string(&tv_path).unwrap();

    let mut cases = Vec::new();
    let mut cur_len: Option<usize> = None;
    let mut cur_hash: Option<String> = None;
    let mut cur_keyed: Option<String> = None;
    let mut cur_derive: Option<String> = None;

    for raw in text.lines() {
        let line = raw.trim().trim_end_matches(',');
        if let Some(rest) = line.strip_prefix("\"input_len\":") {
            cur_len = Some(rest.trim().parse::<usize>().unwrap());
        } else if let Some(rest) = line.strip_prefix("\"hash\":") {
            cur_hash = Some(rest.trim().trim_matches('"').to_owned());
        } else if let Some(rest) = line.strip_prefix("\"keyed_hash\":") {
            cur_keyed = Some(rest.trim().trim_matches('"').to_owned());
        } else if let Some(rest) = line.strip_prefix("\"derive_key\":") {
            cur_derive = Some(rest.trim().trim_matches('"').to_owned());
        }
        if let (Some(l), Some(h), Some(k), Some(d)) = (&cur_len, &cur_hash, &cur_keyed, &cur_derive) {
            cases.push((*l, hex_to_bytes(h), hex_to_bytes(k), hex_to_bytes(d)));
            cur_len = None;
            cur_hash = None;
            cur_keyed = None;
            cur_derive = None;
        }
    }
    assert_eq!(cases.len(), 35, "expected all 35 official BLAKE3 test vectors");

    let mut code = String::from("pub struct Case { pub len: usize, pub hash: [u8; 131], pub keyed: [u8; 131], pub derive: [u8; 131] }\n");
    code.push_str("pub const CASES: &[Case] = &[\n");
    for (len, h, k, d) in &cases {
        assert_eq!(h.len(), 131);
        assert_eq!(k.len(), 131);
        assert_eq!(d.len(), 131);
        code.push_str(&format!("    Case {{ len: {len}, hash: {h:?}, keyed: {k:?}, derive: {d:?} }},\n"));
    }
    code.push_str("];\n");
    fs::write(out_dir.join("vectors.rs"), code).unwrap();
}
