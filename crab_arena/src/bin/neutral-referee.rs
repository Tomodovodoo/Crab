//! CPU-only neutral D6 referee for move switches. See `crab_arena::neutral_referee`.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    crab_arena::neutral_referee::run(&args)
}
