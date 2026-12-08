//! Recording metrics during training.

use std::path::Path;

use crate::{LineChart, Scalar};

/// Named metric series recorded during training, e.g. `"train loss"` per
/// epoch. Keeps metrics in the order first logged and round-trips through
/// CSV (`metric,step,value`), so runs can be saved and plotted later.
///
/// ```
/// use ferron_plot::History;
///
/// let mut h = History::new();
/// for epoch in 1..=3 {
///     h.log("train loss", epoch, 1.0 / epoch as f64);
/// }
/// assert_eq!(h.last("train loss"), Some(1.0 / 3.0));
/// let again = History::from_csv(&h.to_csv()).unwrap();
/// assert_eq!(again, h);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    metrics: Vec<(String, Vec<(f64, f64)>)>,
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `value` for `metric` at `step` (epoch, iteration, …).
    pub fn log<S: Scalar, V: Scalar>(&mut self, metric: &str, step: S, value: V) {
        let point = (step.to_f64(), value.to_f64());
        match self.metrics.iter_mut().find(|(n, _)| n == metric) {
            Some((_, pts)) => pts.push(point),
            None => self.metrics.push((metric.to_string(), vec![point])),
        }
    }

    /// Metric names in the order first logged.
    pub fn metrics(&self) -> impl Iterator<Item = &str> {
        self.metrics.iter().map(|(n, _)| n.as_str())
    }

    /// All `(step, value)` points of `metric`.
    pub fn get(&self, metric: &str) -> Option<&[(f64, f64)]> {
        self.metrics
            .iter()
            .find(|(n, _)| n == metric)
            .map(|(_, p)| p.as_slice())
    }

    /// The most recent value of `metric`.
    pub fn last(&self, metric: &str) -> Option<f64> {
        self.get(metric).and_then(|p| p.last()).map(|p| p.1)
    }

    /// A line chart of the given metrics (one series each).
    ///
    /// # Panics
    /// If a metric was never logged.
    pub fn chart(&self, title: impl Into<String>, metrics: &[&str]) -> LineChart {
        metrics.iter().fold(LineChart::new(title), |chart, &m| {
            let pts = self
                .get(m)
                .unwrap_or_else(|| panic!("History::chart: no metric named {m:?}"));
            chart.series(m, pts.iter().copied())
        })
    }

    /// CSV with header `metric,step,value`, one row per point.
    pub fn to_csv(&self) -> String {
        let mut out = String::from("metric,step,value\n");
        for (name, pts) in &self.metrics {
            let name = quote(name);
            for (s, v) in pts {
                out += &format!("{name},{s},{v}\n");
            }
        }
        out
    }

    /// Parse the format written by [`to_csv`](Self::to_csv).
    pub fn from_csv(text: &str) -> Result<History, String> {
        let mut lines = text.lines().enumerate();
        match lines.next() {
            Some((_, h)) if h.trim() == "metric,step,value" => {}
            _ => return Err("expected header `metric,step,value`".into()),
        }
        let mut h = History::new();
        for (i, line) in lines {
            if line.trim().is_empty() {
                continue;
            }
            let fields = split_csv(line).map_err(|e| format!("line {}: {e}", i + 1))?;
            let [name, step, value] = fields.as_slice() else {
                return Err(format!("line {}: expected 3 fields", i + 1));
            };
            let num = |s: &str| {
                s.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("line {}: bad number {s:?}", i + 1))
            };
            h.log(name, num(step)?, num(value)?);
        }
        Ok(h)
    }

    pub fn save_csv(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_csv())
    }

    pub fn load_csv(path: impl AsRef<Path>) -> std::io::Result<History> {
        let text = std::fs::read_to_string(path)?;
        History::from_csv(&text).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

fn quote(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn split_csv(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            ('"', true) => quoted = false,
            ('"', false) if cur.is_empty() => quoted = true,
            (',', false) => fields.push(std::mem::take(&mut cur)),
            (c, _) => cur.push(c),
        }
    }
    if quoted {
        return Err("unterminated quote".into());
    }
    fields.push(cur);
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_round_trip_with_awkward_names() {
        let mut h = History::new();
        h.log("loss, \"train\"", 1, 0.5f32);
        h.log("acc", 1, 0.9);
        h.log("loss, \"train\"", 2, 0.25);
        let back = History::from_csv(&h.to_csv()).unwrap();
        assert_eq!(back, h);
        assert_eq!(back.metrics().collect::<Vec<_>>(), ["loss, \"train\"", "acc"]);
    }

    #[test]
    fn rejects_malformed_csv() {
        assert!(History::from_csv("a,b\n").is_err());
        assert!(History::from_csv("metric,step,value\nx,1\n").is_err());
        assert!(History::from_csv("metric,step,value\nx,1,abc\n").is_err());
        assert!(History::from_csv("metric,step,value\n\"x,1,2\n").is_err());
    }

    #[test]
    fn non_finite_values_survive() {
        let mut h = History::new();
        h.log("loss", 1, f64::NAN);
        h.log("loss", 2, f64::INFINITY);
        let back = History::from_csv(&h.to_csv()).unwrap();
        assert!(back.get("loss").unwrap()[0].1.is_nan());
        assert_eq!(back.last("loss"), Some(f64::INFINITY));
    }
}
