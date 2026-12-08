use ferron_tensor::Tensor;

use crate::{dims, squared_distances};

/// k-nearest-neighbour classifier (Euclidean distance, majority vote; ties
/// go to the class of the nearest tied neighbour).
#[derive(Clone, Debug)]
pub struct KNeighborsClassifier {
    k: usize,
    x: Option<Tensor>,
    labels: Vec<usize>,
}

impl KNeighborsClassifier {
    /// Votes among the `k` nearest training samples.
    pub fn new(k: usize) -> Self {
        assert!(k > 0, "k must be positive");
        Self {
            k,
            x: None,
            labels: Vec::new(),
        }
    }

    /// Memorizes the training set.
    pub fn fit(mut self, x: &Tensor, labels: &[usize]) -> Self {
        let (n, _) = dims(x, "KNeighborsClassifier");
        assert_eq!(labels.len(), n, "x and labels have different sample counts");
        self.x = Some(x.clone());
        self.labels = labels.to_vec();
        self
    }

    /// Predicted class for each row of `x`.
    pub fn predict(&self, x: &Tensor) -> Vec<usize> {
        let train = self.x.as_ref().expect("model is not fitted");
        let dist = squared_distances(x, train);
        let m = train.shape()[0];
        let k = self.k.min(m);
        let classes = self.labels.iter().max().map_or(1, |&c| c + 1);
        dist.data()
            .chunks(m)
            .map(|row| {
                let mut order: Vec<usize> = (0..m).collect();
                order.select_nth_unstable_by(k - 1, |&a, &b| row[a].total_cmp(&row[b]));
                let mut nearest = order[..k].to_vec();
                nearest.sort_by(|&a, &b| row[a].total_cmp(&row[b]));
                let mut votes = vec![0usize; classes];
                for &i in &nearest {
                    votes[self.labels[i]] += 1;
                }
                let top = *votes.iter().max().expect("at least one class");
                // first (i.e. nearest) neighbour whose class has the top vote
                nearest
                    .iter()
                    .map(|&i| self.labels[i])
                    .find(|&c| votes[c] == top)
                    .expect("a winning class exists")
            })
            .collect()
    }
}
