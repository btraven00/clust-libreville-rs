//! A resolution selector by compression: the map equation (Rosvall & Bergstrom 2008, "Maps of random
//! walks on complex networks reveal community structure", PNAS 105:1118). `codelength` is the
//! two-level map equation of a partition, in bits, for a random walk on the undirected graph (visit
//! rate of v = k_v / 2m; exit rate of module i = its cut / 2m):
//! L = q log q − 2 Σ q_i log q_i − Σ_v p_v log p_v + Σ_i (q_i + p_i) log(q_i + p_i), q = Σ q_i.
//! One module costs the node-visit entropy H(p), so L < H(p) means the partition compresses the walk.
//! `select_codelength` runs `leiden` over a log grid of resolutions, then refines around the grid's
//! shortest codelength by golden-section search in log γ. On kNN graphs the minimum sits at finer
//! partitions than γ = 1 (hao3k: γ ≈ 5, ~60 communities), so the default range reaches well above 1.

use crate::{community_sums, leiden, Csr, Graph, Options, Repr, Weight};

fn plogp(x: f64) -> f64 {
    if x > 0.0 { x * x.log2() } else { 0.0 }
}

/// Two-level map equation codelength of `labels` on `g`, in bits per step of the walk. 0 on an empty graph.
pub fn codelength(g: &Graph, labels: &[u32]) -> f64 {
    fn of<W: Weight>(g: &Csr<W>, labels: &[u32]) -> f64 {
        assert_eq!(labels.len(), g.n(), "one label per vertex");
        if g.total <= 0.0 {
            return 0.0;
        }
        let (inside, tot) = community_sums(g, labels);
        let m = g.total;
        // a self-loop counts as inside: the walk stays in its module
        let q: Vec<f64> = inside.iter().zip(&tot).map(|(i, t)| (t - i) / m).collect();
        let nodes: f64 = g.strength.iter().map(|&k| plogp(k / m)).sum();
        let modules: f64 = q.iter().zip(&tot).map(|(&qi, &t)| plogp(qi + t / m) - 2.0 * plogp(qi)).sum();
        plogp(q.iter().sum()) + modules - nodes
    }
    match &g.0 {
        Repr::F32(c) => of(c, labels),
        Repr::F64(c) => of(c, labels),
    }
}

/// One Leiden run of the search: its resolution, codelength and labels.
#[derive(Clone, Debug)]
pub struct Eval {
    pub resolution: f64,
    pub codelength: f64,
    pub labels: Vec<u32>,
}

/// Every run of the search in increasing resolution; `evals[best]` has the shortest codelength
/// (ties: the first evaluated).
#[derive(Clone, Debug)]
pub struct Selected {
    pub best: usize,
    pub evals: Vec<Eval>,
}

/// `leiden` at `n_grid` resolutions log-spaced over `[gamma_min, gamma_max]`, then golden-section search in
/// log γ over the grid neighbours of the shortest codelength, `n_refine` runs at most (counting its first
/// two), stopping once the bracket's relative width is ≤ `rtol`. Other options (seed, …) from `o`.
pub fn select_codelength(g: &Graph, o: &Options, gamma_min: f64, gamma_max: f64, n_grid: usize, n_refine: usize,
                         rtol: f64) -> Selected {
    assert!(0.0 < gamma_min && gamma_min <= gamma_max && gamma_max.is_finite(), "need 0 < gamma_min <= gamma_max < inf");
    assert!(n_grid >= 2, "need n_grid >= 2");
    let mut evals: Vec<Eval> = vec![];
    let mut eval = |log_gamma: f64| {
        let resolution = log_gamma.exp();
        let labels = leiden(g, &Options { resolution, ..o.clone() });
        let codelength = codelength(g, &labels);
        evals.push(Eval { resolution, codelength, labels });
        codelength
    };
    let (lo, hi) = (gamma_min.ln(), gamma_max.ln());
    let grid: Vec<f64> = (0..n_grid).map(|i| lo + (hi - lo) * i as f64 / (n_grid - 1) as f64).collect();
    let lens: Vec<f64> = grid.iter().map(|&x| eval(x)).collect();
    let i = (0..n_grid).min_by(|&a, &b| lens[a].total_cmp(&lens[b]).then(a.cmp(&b))).unwrap();
    let (mut a, mut b) = (grid[i.saturating_sub(1)], grid[(i + 1).min(n_grid - 1)]);
    let invphi = (5f64.sqrt() - 1.0) / 2.0;
    if n_refine >= 2 {
        let (mut c, mut d) = (b - invphi * (b - a), a + invphi * (b - a));
        let (mut lc, mut ld) = (eval(c), eval(d));
        for _ in 2..n_refine {
            if (b - a).exp() - 1.0 <= rtol {
                break;
            }
            if lc < ld {
                (b, d, ld) = (d, c, lc);
                c = b - invphi * (b - a);
                lc = eval(c);
            } else {
                (a, c, lc) = (c, d, ld);
                d = a + invphi * (b - a);
                ld = eval(d);
            }
        }
    }
    let best_len = evals.iter().map(|e| e.codelength).fold(f64::INFINITY, f64::min);
    let best_run = evals.iter().position(|e| e.codelength == best_len).unwrap();
    let mut order: Vec<usize> = (0..evals.len()).collect();
    order.sort_by(|&x, &y| evals[x].resolution.total_cmp(&evals[y].resolution).then(x.cmp(&y)));
    let best = order.iter().position(|&j| j == best_run).unwrap();
    let mut slots: Vec<Option<Eval>> = evals.into_iter().map(Some).collect();
    Selected { best, evals: order.into_iter().map(|j| slots[j].take().unwrap()).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    // k cliques of size s, clique i's vertex 0 joined to clique i+1's vertex 1 (a ring)
    fn ring_of_cliques(k: usize, s: usize) -> (Graph, Vec<f64>) {
        let n = k * s;
        let mut adj = vec![vec![]; n];
        for c in 0..k {
            for u in 0..s {
                for v in 0..s {
                    if u != v {
                        adj[c * s + u].push((c * s + v) as u32);
                    }
                }
            }
            let (x, y) = (c * s, ((c + 1) % k) * s + 1);
            adj[x].push(y as u32);
            adj[y].push(x as u32);
        }
        let deg: Vec<f64> = adj.iter().map(|r| r.len() as f64).collect();
        let mut indptr = vec![0];
        let mut indices = vec![];
        for mut row in adj {
            row.sort();
            indices.extend(row);
            indptr.push(indices.len());
        }
        let w = vec![1.0; indices.len()];
        (Graph::from_csr(&indptr, &indices, &w).unwrap(), deg)
    }

    #[test]
    fn cliques_compress_and_are_found() {
        let (k, s) = (4, 10);
        let (g, deg) = ring_of_cliques(k, s);
        let truth: Vec<u32> = (0..k * s).map(|v| (v / s) as u32).collect();
        let one = codelength(&g, &vec![0; k * s]);
        let two_m: f64 = deg.iter().sum();
        let entropy: f64 = -deg.iter().map(|&d| plogp(d / two_m)).sum::<f64>();
        assert!((one - entropy).abs() < 1e-12, "one module = node-visit entropy");
        let l = codelength(&g, &truth);
        assert!(l < one && l < codelength(&g, &(0..(k * s) as u32).collect::<Vec<_>>()));
        let r = select_codelength(&g, &Options::default(), 0.05, 3.0, 8, 4, 0.1);
        assert!(r.evals[r.best].codelength <= l + 1e-12);
        assert!(r.evals.windows(2).all(|w| w[0].resolution <= w[1].resolution));
        assert!(r.evals.iter().all(|e| e.codelength >= r.evals[r.best].codelength));
    }
}
