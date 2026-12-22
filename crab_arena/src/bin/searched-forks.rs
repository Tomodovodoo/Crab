fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((s, tail)) if s == "native-duel" => crab_arena::searched_root::native_duel::run(tail),
        Some((s, tail)) if s == "rack-refills" => {
            crab_arena::searched_root::rack_refills::run(tail)
        }
        Some((s, tail)) if s == "reply-advantage" => crab_arena::searched_root::reply_advantage::run(tail),
        Some((s, tail)) if s == "depletion-targets" => crab_arena::searched_root::depletion_targets::run(tail),
        Some((s, tail)) if s == "contests" => crab_arena::searched_root::contests::run(tail),
        Some((s, tail)) if s == "produce" => crab_arena::searched_root::produce(tail),
        Some((s, tail)) if s == "verify" => crab_arena::searched_root::verify(tail),
        Some((s, tail)) if s == "diagnose" => crab_arena::searched_root::diagnostics::run(tail),
        _ => crab_arena::searched_forks::generate(&args),
    }
}
