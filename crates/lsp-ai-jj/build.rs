// Mac links of anything with SurrealDB carry more than 16 MB of DWARF unwind
// info, more than Apple's compact unwind table can point into, and ld64 warns
// "__eh_frame section too large". Same fix as rudoc/crates/core/build.rs: a
// link argument from build.rs reaches only this crate's own links, so the
// libraries keep their keys in the shared compile cache (buildcache/STANDARD.md).
fn main() {
  println!("cargo:rerun-if-changed=build.rs");
  if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
    println!("cargo:rustc-link-arg=-Wl,-no_compact_unwind");
  }
}
