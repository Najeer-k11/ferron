//! Heatmaps, including confusion matrices.

use std::path::Path;

use crate::Scalar;
use crate::frame::{Body, Head, standalone_svg};
use crate::scale::{Format, format_value, text_width};
use crate::style::{SEQ_STEPS, Theme};
use crate::util::{esc, json_str, px};

/// A grid of values colored on a single-hue sequential scale.
///
/// ```
/// use ferron_plot::Heatmap;
///
/// let cm = vec![vec![50, 2], vec![5, 43]];
/// let svg = Heatmap::confusion_matrix("Confusion matrix", &cm, &["cat", "dog"])
///     .to_svg(Default::default());
/// assert!(svg.contains("cat"));
/// ```
#[derive(Clone, Debug)]
pub struct Heatmap {
    title: String,
    subtitle: Option<String>,
    values: Vec<Vec<f64>>,
    row_labels: Vec<String>,
    col_labels: Vec<String>,
    row_title: Option<String>,
    col_title: Option<String>,
    normalize_rows: bool,
    annotate: bool,
    format: Format,
}

impl Heatmap {
    /// A heatmap of `values` (row-major, all rows the same length).
    pub fn new<V: Scalar>(title: impl Into<String>, values: &[Vec<V>]) -> Self {
        let cols = values.first().map_or(0, Vec::len);
        assert!(
            values.iter().all(|r| r.len() == cols),
            "heatmap rows must all have the same length"
        );
        Heatmap {
            title: title.into(),
            subtitle: None,
            values: values
                .iter()
                .map(|r| r.iter().map(|&v| v.to_f64()).collect())
                .collect(),
            row_labels: (0..values.len()).map(|i| i.to_string()).collect(),
            col_labels: (0..cols).map(|i| i.to_string()).collect(),
            row_title: None,
            col_title: None,
            normalize_rows: false,
            annotate: true,
            format: Format::Number,
        }
    }

    /// A confusion matrix (rows = true class, columns = predicted class, as
    /// returned by `ferron_ml::metrics::confusion_matrix`). Cells are shaded
    /// by their share of the row, so rare classes read as clearly as common ones.
    pub fn confusion_matrix<L: ToString>(
        title: impl Into<String>,
        counts: &[Vec<usize>],
        class_names: &[L],
    ) -> Self {
        assert_eq!(counts.len(), class_names.len(), "one class name per row");
        let names: Vec<String> = class_names.iter().map(ToString::to_string).collect();
        Heatmap::new(title, counts)
            .labels(names.clone(), names)
            .axis_titles("True", "Predicted")
            .normalize_rows(true)
    }

    pub fn subtitle(mut self, text: impl Into<String>) -> Self {
        self.subtitle = Some(text.into());
        self
    }

    pub fn labels(mut self, rows: Vec<String>, cols: Vec<String>) -> Self {
        assert_eq!(rows.len(), self.values.len(), "one label per row");
        assert_eq!(cols.len(), self.col_labels.len(), "one label per column");
        self.row_labels = rows;
        self.col_labels = cols;
        self
    }

    /// Names for the row and column dimensions (e.g. "True", "Predicted").
    pub fn axis_titles(mut self, rows: impl Into<String>, cols: impl Into<String>) -> Self {
        self.row_title = Some(rows.into());
        self.col_title = Some(cols.into());
        self
    }

    /// Shade each cell by its share of the row total instead of its raw value.
    pub fn normalize_rows(mut self, on: bool) -> Self {
        self.normalize_rows = on;
        self
    }

    /// Print non-zero values inside cells large enough to hold them (default on).
    pub fn annotate(mut self, on: bool) -> Self {
        self.annotate = on;
        self
    }

    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    pub fn to_svg(&self, theme: Theme) -> String {
        let (width, _) = self.size();
        standalone_svg(&self.head(), theme, width, |y0| self.body(y0))
    }

    pub fn save_svg(&self, path: impl AsRef<Path>, theme: Theme) -> std::io::Result<()> {
        std::fs::write(path, self.to_svg(theme))
    }

    pub(crate) fn head(&self) -> Head<'_> {
        Head {
            title: &self.title,
            subtitle: self.subtitle.as_deref(),
            legend: Vec::new(),
        }
    }

    fn cell_size(&self) -> f64 {
        let n = self.values.len().max(self.col_labels.len()).max(1);
        (480.0 / n as f64).floor().clamp(12.0, 44.0)
    }

    /// Shade in [0, 1] for every cell.
    fn shades(&self) -> Vec<Vec<f64>> {
        if self.normalize_rows {
            return self
                .values
                .iter()
                .map(|r| {
                    let sum: f64 = r.iter().filter(|v| v.is_finite()).sum();
                    r.iter().map(|&v| if sum > 0.0 { v / sum } else { 0.0 }).collect()
                })
                .collect();
        }
        let finite = self.values.iter().flatten().filter(|v| v.is_finite());
        let lo = finite.clone().copied().fold(f64::INFINITY, f64::min);
        let hi = finite.copied().fold(f64::NEG_INFINITY, f64::max);
        self.values
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&v| if hi > lo && v.is_finite() { (v - lo) / (hi - lo) } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    fn scale_ends(&self) -> (String, String) {
        if self.normalize_rows {
            return ("0%".into(), "100%".into());
        }
        let finite = self.values.iter().flatten().filter(|v| v.is_finite());
        let lo = finite.clone().copied().fold(f64::INFINITY, f64::min);
        let hi = finite.copied().fold(f64::NEG_INFINITY, f64::max);
        (format_value(lo, self.format), format_value(hi, self.format))
    }

    fn left(&self) -> f64 {
        let label_w = self
            .row_labels
            .iter()
            .map(|l| text_width(l, 11.0))
            .fold(0.0, f64::max);
        (if self.row_title.is_some() { 22.0 } else { 0.0 }) + label_w + 8.0
    }

    /// Column labels are rotated when they don't fit under their cell.
    fn rotate_cols(&self) -> bool {
        let s = self.cell_size();
        self.col_labels.iter().any(|l| text_width(l, 11.0) > s - 4.0)
    }

    fn size(&self) -> (f64, f64) {
        let s = self.cell_size();
        let grid_w = s * self.col_labels.len() as f64;
        let (lo, hi) = self.scale_ends();
        let legend_w = 14.0 + 6.0 + text_width(&lo, 11.0).max(text_width(&hi, 11.0));
        let width = self.left() + grid_w + 24.0 + legend_w.max(text_width(self.caption(), 11.0));
        let band = if self.rotate_cols() {
            self.col_labels
                .iter()
                .map(|l| text_width(l, 11.0))
                .fold(0.0, f64::max)
                + 12.0
        } else {
            24.0
        };
        let grid_h = s * self.values.len() as f64;
        let below = band + if self.col_title.is_some() { 22.0 } else { 0.0 };
        // The scale legend (plus its "none" swatch) may outgrow a short grid.
        let height = 8.0 + (grid_h + below).max(grid_h.clamp(60.0, 200.0) + 26.0);
        (width.ceil(), height.ceil())
    }

    fn caption(&self) -> &str {
        if self.normalize_rows { "Share of row" } else { "Value" }
    }

    pub(crate) fn body(&self, y0: f64) -> Body {
        let s = self.cell_size();
        let (rows, cols) = (self.values.len(), self.col_labels.len());
        let (width, height) = self.size();
        let gx = self.left();
        let gy = y0 + 8.0;
        let grid_w = s * cols as f64;
        let grid_h = s * rows as f64;
        let shades = self.shades();
        let row_title = self.row_title.as_deref().unwrap_or("Row");
        let col_title = self.col_title.as_deref().unwrap_or("Column");
        let mut svg = String::new();
        let mut cells = Vec::with_capacity(rows * cols);
        // With no negative values, zero means "none" and gets a neutral fill.
        let zero_is_empty = self.values.iter().flatten().all(|&v| v >= 0.0 || v.is_nan());

        for (i, row) in self.values.iter().enumerate() {
            let y = gy + i as f64 * s;
            svg += &format!(
                "<text class=\"fp-tick\" x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
                px(gx - 8.0),
                px(y + s / 2.0 + 4.0),
                esc(&self.row_labels[i])
            );
            let row_sum: f64 = row.iter().filter(|v| v.is_finite()).sum();
            for (j, &v) in row.iter().enumerate() {
                let x = gx + j as f64 * s;
                let k = (shades[i][j].clamp(0.0, 1.0) * (SEQ_STEPS - 1) as f64).round() as usize;
                let fill = if v == 0.0 && zero_is_empty { "qz".to_string() } else { format!("q{k}") };
                // 1px inset on each side leaves the 2px surface gap between cells.
                svg += &format!(
                    "<rect class=\"fp-{fill}\" data-c=\"{}\" x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"2\"/>",
                    i * cols + j,
                    px(x + 1.0),
                    px(y + 1.0),
                    px(s - 2.0),
                    px(s - 2.0)
                );
                let value = format_value(v, self.format);
                if self.annotate && v != 0.0 && s >= 20.0 && text_width(&value, 11.0) + 6.0 <= s - 2.0 {
                    svg += &format!(
                        "<text class=\"fp-cell fp-qi{k}\" x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                        px(x + s / 2.0),
                        px(y + s / 2.0 + 4.0),
                        esc(&value)
                    );
                }
                let detail = if self.normalize_rows && row_sum > 0.0 {
                    format!("{} of row", format_value(v / row_sum, Format::Percent))
                } else {
                    String::new()
                };
                cells.push(format!(
                    "[{},{},{}]",
                    json_str(&value),
                    json_str(&format!(
                        "{row_title} {} → {col_title} {}",
                        self.row_labels[i], self.col_labels[j]
                    )),
                    json_str(&detail)
                ));
            }
        }

        // Column labels and axis titles.
        let rotate = self.rotate_cols();
        let label_y = gy + grid_h + 16.0;
        for (j, label) in self.col_labels.iter().enumerate() {
            let cx = gx + j as f64 * s + s / 2.0;
            svg += &if rotate {
                format!(
                    "<text class=\"fp-tick\" transform=\"translate({} {}) rotate(-90)\" text-anchor=\"end\">{}</text>",
                    px(cx + 4.0),
                    px(gy + grid_h + 8.0),
                    esc(label)
                )
            } else {
                format!(
                    "<text class=\"fp-tick\" x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                    px(cx),
                    px(label_y),
                    esc(label)
                )
            };
        }
        if let Some(t) = &self.col_title {
            svg += &format!(
                "<text class=\"fp-at\" x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                px(gx + grid_w / 2.0),
                px(y0 + height - 4.0),
                esc(t)
            );
        }
        if let Some(t) = &self.row_title {
            svg += &format!(
                "<text class=\"fp-at\" transform=\"translate(12 {}) rotate(-90)\" text-anchor=\"middle\">{}</text>",
                px(gy + grid_h / 2.0),
                esc(t)
            );
        }

        // Scale legend: the ramp from least (bottom) to most (top).
        let lx = gx + grid_w + 24.0;
        let lh = grid_h.clamp(60.0, 200.0) - 18.0;
        let ltop = gy + 18.0;
        svg += &format!(
            "<text class=\"fp-tick\" x=\"{}\" y=\"{}\">{}</text>",
            px(lx),
            px(gy + 8.0),
            self.caption()
        );
        let band = lh / SEQ_STEPS as f64;
        for k in 0..SEQ_STEPS {
            let y = ltop + lh - (k + 1) as f64 * band;
            svg += &format!(
                "<rect class=\"fp-q{k}\" x=\"{}\" y=\"{}\" width=\"14\" height=\"{}\"/>",
                px(lx),
                px(y),
                px(band + 0.3)
            );
        }
        let (lo, hi) = self.scale_ends();
        svg += &format!(
            "<text class=\"fp-tick\" x=\"{}\" y=\"{}\">{}</text><text class=\"fp-tick\" x=\"{}\" y=\"{}\">{}</text>",
            px(lx + 20.0),
            px(ltop + 8.0),
            esc(&hi),
            px(lx + 20.0),
            px(ltop + lh),
            esc(&lo)
        );

        if zero_is_empty && self.values.iter().flatten().any(|&v| v == 0.0) {
            let y = ltop + lh + 12.0;
            svg += &format!(
                "<rect class=\"fp-qz\" x=\"{}\" y=\"{}\" width=\"14\" height=\"10\" rx=\"2\"/>\
                 <text class=\"fp-tick\" x=\"{}\" y=\"{}\">none</text>",
                px(lx),
                px(y),
                px(lx + 20.0),
                px(y + 9.0)
            );
        }

        let json = format!(
            "{{\"kind\":\"heat\",\"gx\":{},\"gy\":{},\"s\":{},\"rows\":{rows},\"cols\":{cols},\"cells\":[{}]}}",
            px(gx),
            px(gy),
            px(s),
            cells.join(",")
        );

        let mut table = format!(
            "<table><thead><tr><th scope=\"col\">{} \\ {}</th>",
            esc(row_title),
            esc(col_title)
        );
        for c in &self.col_labels {
            table += &format!("<th scope=\"col\">{}</th>", esc(c));
        }
        table += "</tr></thead><tbody>";
        for (i, row) in self.values.iter().enumerate() {
            table += &format!("<tr><th scope=\"row\">{}</th>", esc(&self.row_labels[i]));
            for &v in row {
                table += &format!("<td>{}</td>", format_value(v, self.format));
            }
            table += "</tr>";
        }
        table += "</tbody></table>";

        Body {
            width,
            height: y0 + height,
            svg,
            json,
            table,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_matrix_cells_and_labels() {
        let cm = vec![vec![8, 2, 0], vec![1, 9, 0], vec![0, 0, 10]];
        let h = Heatmap::confusion_matrix("cm", &cm, &["a", "b", "c"]);
        let body = h.body(0.0);
        assert_eq!(body.svg.matches("data-c=").count(), 9);
        // Zero cells carry no printed value; the five non-zero cells do.
        assert_eq!(body.svg.matches("class=\"fp-cell").count(), 5);
        // A full row (10 of 10) gets the darkest step.
        assert!(body.svg.contains(&format!("class=\"fp-q{}\" data-c=\"8\"", SEQ_STEPS - 1)));
        assert!(body.json.contains("True c → Predicted c"));
        assert!(body.json.contains("100% of row"));
    }

    #[test]
    fn raw_values_span_the_ramp() {
        let h = Heatmap::new("t", &[vec![0.0, 5.0], vec![10.0, 2.5]]);
        let body = h.body(0.0);
        assert!(body.svg.contains("class=\"fp-qz\" data-c=\"0\""));
        let signed = Heatmap::new("t", &[vec![-1.0, 0.0]]).body(0.0);
        assert!(signed.svg.contains("class=\"fp-q0\" data-c=\"0\""));
        assert!(body.svg.contains(&format!("class=\"fp-q{}\" data-c=\"2\"", SEQ_STEPS - 1)));
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn ragged_rows_rejected() {
        Heatmap::new("t", &[vec![1.0, 2.0], vec![3.0]]);
    }
}
