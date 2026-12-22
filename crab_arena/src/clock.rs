/// Milliseconds available for a normal turn, given the spendable game clock.
pub(super) fn ordinary(remaining: u64, bag: usize) -> u64 {
    let guard = (remaining / 10).min(250);
    (remaining - guard) * 17 / (34 + 2 * bag as u64)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bank {
    pub saved: u64,
    protected: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Allowance {
    pub ordinary: u64,
    pub total: u64,
}

impl Bank {
    pub fn plan(self, remaining: u64, bag: usize, cap: Option<u64>) -> Allowance {
        let guard = (remaining / 10).min(250);
        let saved = self.saved.min(remaining - guard);
        let ordinary = ordinary(remaining - saved, bag);
        // One future contested decision per roughly two pairs of turns.
        // Keep a quarter of each deposit for the late bag. Most games have
        // only one turn per seat between entering bag seven and emptying it.
        let extra = match bag {
            0 => saved,
            1..=7 => saved * 3 / 4,
            _ => 17 * saved.saturating_sub(self.protected) / (17 + bag as u64),
        };
        let normal = if bag <= 7 { ordinary * 6 / 5 } else { ordinary };
        let cap = cap.unwrap_or(u64::MAX).min(remaining - guard).max(1);
        Allowance {
            ordinary: ordinary.max(1).min(cap),
            total: (normal + extra).max(1).min(cap),
        }
    }

    pub fn debit(&mut self, plan: Allowance, bag: usize, elapsed_ns: u64) {
        let used = elapsed_ns.div_ceil(1_000_000);
        // An unused extension stays in the reserve. Only genuine savings
        // from the ordinary midgame allowance can create a new deposit.
        self.saved = self
            .saved
            .saturating_sub(used.saturating_sub(plan.ordinary));
        self.protected = self.protected.min(self.saved);
        if bag >= 8 {
            let deposit = plan.ordinary.saturating_sub(used);
            self.saved += deposit;
            self.protected += deposit / 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_early_turn_funds_both_close_and_late_turns() {
        let mut bank = Bank::default();
        let first = bank.plan(60_000, 86, None);
        assert_eq!(first.total, ordinary(60_000, 86));
        bank.debit(first, 86, 100_000_000);
        let saved = first.total - 100;
        assert_eq!(bank.saved, saved);
        assert_eq!(bank.protected, saved / 4);
        let close = bank.plan(59_900, 69, None);
        assert!(close.total > ordinary(59_900, 69));
        bank.debit(close, 69, close.total * 1_000_000);
        assert_eq!(bank.saved, saved - (close.total - close.ordinary));
        let peg = bank.plan(20_000, 3, None);
        assert!(peg.total > ordinary(20_000, 3));
        bank.debit(peg, 3, peg.ordinary * 1_000_000);
        let empty = bank.plan(12_000, 0, None);
        assert!(empty.total >= empty.ordinary + bank.saved);
        bank.debit(empty, 0, empty.total * 1_000_000);
        assert_eq!(bank.saved, 0);
        assert_eq!(bank.protected, 0);
    }

}
