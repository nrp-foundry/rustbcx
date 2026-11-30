//! Work shared out among threads, with the standard library only. (The crate's own: `bc7enc_rdo`
//! uses OpenMP.)

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::sync::Mutex;

/// Ceiling on concurrent worker threads so absurd thread counts cannot exhaust OS resources.
#[cfg(feature = "std")]
const MAX_WORKERS: usize = 256;

/// How many threads to use for a setting where 0 means all the machine has, capped to a safe
/// ceiling.
#[cfg(feature = "std")]
pub(crate) fn worker_count(threads: u32) -> usize {
    let count = if threads != 0 {
        threads as usize
    } else {
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
    };
    count.clamp(1, MAX_WORKERS)
}

/// Without the `std` feature, work runs sequentially on the calling thread.
#[cfg(not(feature = "std"))]
pub(crate) fn worker_count(_threads: u32) -> usize {
    1
}

/// Calls `work` for every item, on up to `threads` threads at once. The items are handed out
/// one by one as threads come free, so their order of completion is not fixed; what each call
/// does must not depend on the others.
///
/// If thread creation fails (for instance on `wasm32-unknown-unknown` or under resource limits),
/// remaining items run on the calling thread instead of panicking.
#[cfg(feature = "std")]
pub(crate) fn for_each<T, F>(items: Vec<T>, threads: usize, work: F)
where
    T: Send,
    F: Fn(T) + Sync,
{
    let threads = threads.min(MAX_WORKERS).min(items.len());
    if threads <= 1 {
        items.into_iter().for_each(work);
        return;
    }
    let queue = Mutex::new(items.into_iter());
    let drain = || {
        loop {
            // (The lock is let go before the work is done.)
            let next = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            match next {
                Some(item) => work(item),
                None => break,
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new()
                .spawn_scoped(scope, drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
}

#[cfg(not(feature = "std"))]
pub(crate) fn for_each<T, F>(items: Vec<T>, _threads: usize, work: F)
where
    T: Send,
    F: Fn(T) + Sync,
{
    items.into_iter().for_each(work);
}

/// Calls `work` for runs of blocks and the runs of pixels that go with them, on up to
/// `threads` threads (0 for all the machine has). A few blocks are not worth a thread: under
/// 64 they are done where they are.
pub(crate) fn for_each_run<B, P, F>(blocks: &mut [B], pixels: &[P], threads: u32, work: F)
where
    B: Send,
    P: Sync,
    F: Fn(&mut [B], &[P]) + Sync,
{
    let threads = worker_count(threads).min(blocks.len());
    if threads <= 1 || blocks.len() < 64 {
        work(blocks, pixels);
        return;
    }
    // Several runs for each thread, so that a thread with easy blocks takes more of them.
    let divisor = threads.saturating_mul(4).max(1);
    let run = (blocks.len() / divisor).max(16);
    let runs: Vec<(&mut [B], &[P])> = blocks.chunks_mut(run).zip(pixels.chunks(run)).collect();
    for_each(runs, threads, |(blocks, pixels)| work(blocks, pixels));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn every_item_is_done_once_whatever_the_thread_count() {
        for threads in [0usize, 1, 2, 3, 16, 10_000, usize::MAX] {
            let mut data = vec![0u32; 1000];
            let total = AtomicU32::new(0);
            let items: Vec<(usize, &mut [u32])> = data.chunks_mut(7).enumerate().collect();
            for_each(items, threads, |(index, chunk)| {
                for value in chunk.iter_mut() {
                    *value += 1 + index as u32;
                }
                total.fetch_add(chunk.len() as u32, Ordering::Relaxed);
            });
            assert_eq!(total.load(Ordering::Relaxed), 1000);
            assert!(
                data.iter()
                    .enumerate()
                    .all(|(i, &value)| value == 1 + (i / 7) as u32)
            );
        }
        assert!(worker_count(0) >= 1);
        #[cfg(feature = "std")]
        {
            assert_eq!(worker_count(5), 5);
            assert_eq!(worker_count(u32::MAX), MAX_WORKERS);
            assert_eq!(worker_count(0x4000_0000), MAX_WORKERS);
        }
        #[cfg(not(feature = "std"))]
        {
            assert_eq!(worker_count(5), 1);
            assert_eq!(worker_count(u32::MAX), 1);
        }
    }

    #[test]
    fn huge_thread_counts_do_not_overflow_run_sizing() {
        for threads in [0x4000_0000u32, 0x8000_0000, u32::MAX] {
            let mut blocks = vec![0u32; 200];
            let pixels: Vec<u32> = (0..200).collect();
            for_each_run(&mut blocks, &pixels, threads, |b, p| {
                for (dst, &src) in b.iter_mut().zip(p) {
                    *dst = src + 1;
                }
            });
            for (i, &val) in blocks.iter().enumerate() {
                assert_eq!(val, i as u32 + 1);
            }
        }
    }
}
