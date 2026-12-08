//! CART decision trees (Breiman et al., 1984): greedy binary splits that
//! minimize Gini impurity (classification) or variance (regression).

use ferron_tensor::Tensor;

use crate::dims;

#[derive(Clone, Debug)]
enum Node {
    /// Class probabilities (classification) or `[mean]` (regression).
    Leaf(Vec<f32>),
    /// Go left if `x[feature] <= threshold`.
    Split {
        feature: usize,
        threshold: f32,
        left: usize,
        right: usize,
    },
}

#[derive(Clone, Copy, Debug)]
enum Task {
    Classification(usize),
    Regression,
}

#[derive(Clone, Copy, Debug)]
struct Params {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_depth: usize::MAX,
            min_samples_split: 2,
            min_samples_leaf: 1,
        }
    }
}

/// Running sufficient statistics for one side of a candidate split.
#[derive(Clone)]
enum Stats {
    Counts(Vec<f64>),
    Moments { sum: f64, sum_sq: f64 },
}

impl Stats {
    fn empty(task: Task) -> Self {
        match task {
            Task::Classification(c) => Stats::Counts(vec![0.0; c]),
            Task::Regression => Stats::Moments {
                sum: 0.0,
                sum_sq: 0.0,
            },
        }
    }

    fn add(&mut self, y: f32, sign: f64) {
        match self {
            Stats::Counts(c) => c[y as usize] += sign,
            Stats::Moments { sum, sum_sq } => {
                *sum += sign * y as f64;
                *sum_sq += sign * (y as f64) * (y as f64);
            }
        }
    }

    /// `n · impurity`: `n − Σ cᵢ²/n` (Gini) or `Σy² − (Σy)²/n` (variance).
    fn weighted_impurity(&self, n: f64) -> f64 {
        if n <= 0.0 {
            return 0.0;
        }
        match self {
            Stats::Counts(c) => n - c.iter().map(|v| v * v).sum::<f64>() / n,
            Stats::Moments { sum, sum_sq } => (sum_sq - sum * sum / n).max(0.0),
        }
    }

    fn leaf_value(&self, n: f64) -> Vec<f32> {
        match self {
            Stats::Counts(c) => c.iter().map(|&v| (v / n) as f32).collect(),
            Stats::Moments { sum, .. } => vec![(sum / n) as f32],
        }
    }
}

#[derive(Clone, Debug)]
struct Tree {
    nodes: Vec<Node>,
    features: usize,
}

struct Builder<'a> {
    x: &'a [f32],
    y: &'a [f32],
    d: usize,
    task: Task,
    params: Params,
    nodes: Vec<Node>,
}

impl Builder<'_> {
    fn stats(&self, idx: &[usize]) -> Stats {
        let mut s = Stats::empty(self.task);
        for &i in idx {
            s.add(self.y[i], 1.0);
        }
        s
    }

    /// Builds the subtree for samples `idx`, returning its node index.
    fn build(&mut self, idx: &mut [usize], depth: usize) -> usize {
        let n = idx.len();
        let total = self.stats(idx);
        let parent = total.weighted_impurity(n as f64);
        let id = self.nodes.len();
        self.nodes.push(Node::Leaf(total.leaf_value(n as f64)));

        if depth >= self.params.max_depth || n < self.params.min_samples_split || parent <= 1e-12 {
            return id;
        }
        let Some((feature, threshold)) = self.best_split(idx, &total, parent) else {
            return id;
        };

        // Partition in place: left side first.
        let mut split = 0;
        for i in 0..n {
            if self.x[idx[i] * self.d + feature] <= threshold {
                idx.swap(i, split);
                split += 1;
            }
        }
        let (left_idx, right_idx) = idx.split_at_mut(split);
        let left = self.build(left_idx, depth + 1);
        let right = self.build(right_idx, depth + 1);
        self.nodes[id] = Node::Split {
            feature,
            threshold,
            left,
            right,
        };
        id
    }

    /// Exhaustive search over features and midpoints between consecutive
    /// distinct values, sweeping sorted samples with running statistics.
    fn best_split(&self, idx: &[usize], total: &Stats, parent: f64) -> Option<(usize, f32)> {
        let n = idx.len();
        let min_leaf = self.params.min_samples_leaf.max(1);
        let mut best: Option<(f64, usize, f32)> = None;
        let mut order = idx.to_vec();
        for f in 0..self.d {
            let value = |i: usize| self.x[i * self.d + f];
            order.sort_by(|&a, &b| value(a).total_cmp(&value(b)));
            let mut left = Stats::empty(self.task);
            let mut right = total.clone();
            for k in 0..n - 1 {
                let i = order[k];
                left.add(self.y[i], 1.0);
                right.add(self.y[i], -1.0);
                let (nl, nr) = (k + 1, n - k - 1);
                let (v, next) = (value(i), value(order[k + 1]));
                if v == next || nl < min_leaf || nr < min_leaf {
                    continue;
                }
                let cost = left.weighted_impurity(nl as f64) + right.weighted_impurity(nr as f64);
                if cost < parent - 1e-12 && best.is_none_or(|(c, _, _)| cost < c) {
                    best = Some((cost, f, v + (next - v) / 2.0));
                }
            }
        }
        best.map(|(_, f, t)| (f, t))
    }
}

impl Tree {
    fn fit(x: &Tensor, y: &[f32], task: Task, params: Params) -> Self {
        let (n, d) = dims(x, "decision tree");
        assert_eq!(y.len(), n, "x and y have different sample counts");
        assert!(n > 0, "cannot fit a tree on zero samples");
        let mut builder = Builder {
            x: x.data(),
            y,
            d,
            task,
            params,
            nodes: Vec::new(),
        };
        let mut idx: Vec<usize> = (0..n).collect();
        builder.build(&mut idx, 0);
        Tree {
            nodes: builder.nodes,
            features: d,
        }
    }

    fn leaf<'a>(&'a self, row: &[f32]) -> &'a [f32] {
        let mut node = 0;
        loop {
            match &self.nodes[node] {
                Node::Leaf(v) => return v,
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    node = if row[*feature] <= *threshold {
                        *left
                    } else {
                        *right
                    }
                }
            }
        }
    }

    fn rows<'a>(&self, x: &'a Tensor) -> std::slice::ChunksExact<'a, f32> {
        let (_, d) = dims(x, "decision tree");
        assert_eq!(
            d, self.features,
            "model was fitted on {} features",
            self.features
        );
        x.data().chunks_exact(d)
    }

    fn depth(&self) -> usize {
        fn go(nodes: &[Node], i: usize) -> usize {
            match &nodes[i] {
                Node::Leaf(_) => 0,
                Node::Split { left, right, .. } => 1 + go(nodes, *left).max(go(nodes, *right)),
            }
        }
        go(&self.nodes, 0)
    }
}

macro_rules! tree_params {
    () => {
        /// Maximum depth (unlimited by default).
        pub fn max_depth(mut self, depth: usize) -> Self {
            self.params.max_depth = depth;
            self
        }

        /// Minimum samples required to split a node (default 2).
        pub fn min_samples_split(mut self, n: usize) -> Self {
            self.params.min_samples_split = n;
            self
        }

        /// Minimum samples in each child (default 1).
        pub fn min_samples_leaf(mut self, n: usize) -> Self {
            self.params.min_samples_leaf = n;
            self
        }

        /// Depth of the fitted tree.
        pub fn depth(&self) -> usize {
            self.tree.as_ref().expect("model is not fitted").depth()
        }
    };
}

/// A classification tree using Gini impurity.
#[derive(Clone, Debug, Default)]
pub struct DecisionTreeClassifier {
    params: Params,
    tree: Option<Tree>,
    classes: usize,
}

impl DecisionTreeClassifier {
    /// An unconstrained tree (grows until leaves are pure).
    pub fn new() -> Self {
        Self::default()
    }

    tree_params!();

    /// Fits on `x` (`[n, d]`) with class labels.
    pub fn fit(mut self, x: &Tensor, labels: &[usize]) -> Self {
        self.classes = labels.iter().max().map_or(1, |&m| m + 1);
        let y: Vec<f32> = labels.iter().map(|&l| l as f32).collect();
        self.tree = Some(Tree::fit(
            x,
            &y,
            Task::Classification(self.classes),
            self.params,
        ));
        self
    }

    /// Class probabilities at each sample's leaf, `[n, classes]`.
    pub fn predict_proba(&self, x: &Tensor) -> Tensor {
        let tree = self.tree.as_ref().expect("model is not fitted");
        let data: Vec<f32> = tree.rows(x).flat_map(|r| tree.leaf(r).to_vec()).collect();
        Tensor::new(data, &[x.shape()[0], self.classes])
    }

    /// Majority class at each sample's leaf.
    pub fn predict(&self, x: &Tensor) -> Vec<usize> {
        self.predict_proba(x).argmax_axis(-1)
    }
}

/// A regression tree minimizing squared error.
#[derive(Clone, Debug, Default)]
pub struct DecisionTreeRegressor {
    params: Params,
    tree: Option<Tree>,
}

impl DecisionTreeRegressor {
    /// An unconstrained tree.
    pub fn new() -> Self {
        Self::default()
    }

    tree_params!();

    /// Fits on `x` (`[n, d]`) with targets `y` (`[n]`).
    pub fn fit(mut self, x: &Tensor, y: &Tensor) -> Self {
        assert_eq!(y.ndim(), 1, "regression targets must be 1-d");
        self.tree = Some(Tree::fit(x, y.data(), Task::Regression, self.params));
        self
    }

    /// Mean target at each sample's leaf, `[n]`.
    pub fn predict(&self, x: &Tensor) -> Tensor {
        let tree = self.tree.as_ref().expect("model is not fitted");
        let data: Vec<f32> = tree.rows(x).map(|r| tree.leaf(r)[0]).collect();
        Tensor::vector(&data)
    }
}
