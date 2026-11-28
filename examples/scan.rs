//! cargo run --release --example scan -- GRAPH.npz... [--workers W] [--repeat R]
//! AAE harness (fixed during the session): the Leiden work of a Markov Stability scan as scpipe
//! runs it through genstab. Per graph, 30 resolutions x 10 tries, each `leiden` with one
//! iteration and `threads: Some(1)`, pulled from a counter by W OS threads. Prints per graph the
//! fastest of R repeats and a hash of every run's labels (job order), then the geometric mean of
//! the times and the hash over all graphs.

#[path = "../tests/common/mod.rs"]
mod common;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const RESOLUTIONS: [f64; 30] = [
    0.02, 0.0254, 0.0322, 0.0409, 0.0519, 0.0658, 0.0835, 0.106, 0.134, 0.171, 0.217, 0.275, 0.349, 0.442, 0.561, 0.712, 0.904, 1.15,
    1.46, 1.85, 2.34, 2.97, 3.77, 4.79, 6.08, 7.71, 9.79, 12.4, 15.8, 20.0,
];
const TRIES: usize = 10;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, d: usize| args.iter().position(|a| a == name).map_or(d, |i| args[i + 1].parse().unwrap());
    let (workers, repeat) = (flag("--workers", 8), flag("--repeat", 5));
    let fnv = |h: u64, x: u64| (h ^ x).wrapping_mul(0x100000001b3);
    let (mut log_sum, mut all, mut graphs) = (0.0f64, 0xcbf29ce484222325u64, 0);
    for path in args.iter().take_while(|a| !a.starts_with("--")) {
        let g = common::load_npz(path).expect("open npz");
        let jobs = RESOLUTIONS.len() * TRIES;
        let (mut best, mut hash) = (f64::INFINITY, 0u64);
        for _ in 0..repeat {
            let next = AtomicUsize::new(0);
            let t = std::time::Instant::now();
            let mut out: Vec<(usize, Vec<u32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        s.spawn(|| {
                            let mut mine = Vec::new();
                            loop {
                                let k = next.fetch_add(1, Relaxed);
                                if k >= jobs {
                                    return mine;
                                }
                                let o = clust_libreville_rs::Options {
                                    resolution: RESOLUTIONS[k / TRIES],
                                    seed: (k % TRIES) as u64 + 1,
                                    n_iterations: 1,
                                    threads: Some(1),
                                    ..Default::default()
                                };
                                mine.push((k, clust_libreville_rs::leiden(&g, &o)));
                            }
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            best = best.min(t.elapsed().as_secs_f64());
            out.sort_by_key(|x| x.0);
            let h = out.iter().flat_map(|(_, l)| l).fold(0xcbf29ce484222325u64, |h, &x| fnv(h, x as u64));
            assert!(hash == 0 || hash == h, "labels differ between repeats");
            hash = h;
        }
        println!("graph: {path} n {} time_s {best:.4} hash {hash:016x}", g.n());
        log_sum += best.ln();
        all = fnv(all, hash);
        graphs += 1;
    }
    println!("time_gm: {:.4}", (log_sum / graphs as f64).exp());
    println!("hash: {all:016x}");
}
