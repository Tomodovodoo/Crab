use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::Scope;

/// Ordered, one-batch lookahead. Drop the receiver before leaving the scope on
/// early exit; the producer then stops even if it is blocked in send().
pub fn prefetch<'s, 'env, T: Send + 's>(
    scope: &'s Scope<'s, 'env>,
    ids: &'s [usize],
    batch: usize,
    mut prepare: impl FnMut(&[usize]) -> T + Send + 's,
) -> Receiver<T> {
    let (tx, rx) = sync_channel(1);
    scope.spawn(move || {
        for group in ids.chunks(batch) {
            if tx.send(prepare(group)).is_err() {
                break;
            }
        }
    });
    rx
}
