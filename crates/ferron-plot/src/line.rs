//! Multi-series line charts (loss and accuracy curves).

use std::path::Path;

use crate::Scalar;
use crate::frame::{Body, Head, standalone_svg};
use crate::scale::{Format, Scale, format_value, text_width};
use crate::style::{MAX_SERIES, Theme};
use crate::util::{esc, json_str, px};

const WIDTH: f64 = 720.0;
const PLOT_H: f64 = 260.0;
/// Hover snapping positions kept per chart; longer runs are thinned evenly.
const MAX_HOVER_COLS: usize = 2000;

#[derive(Clone, Debug)]
struct Series {
    name: String,
    points: Vec<(f64, f64)>,
}

/// A line chart with up to eight series sharing one x and one y axis.
///
/// ```
/// use ferron_plot::{Format, LineChart};
///
/// let svg = LineChart::new("Accuracy")
///     .x_label("Epoch")
///     .format(Format::Percent)
///     .series("train", [(1, 0.81), (2, 0.90), (3, 0.93)])
///     .series("test", [(1, 0.80), (2, 0.88), (3, 0.90)])
///     .to_svg(Default::default());
/// assert!(svg.starts_with("<svg"));
/// ```
#[derive(Clone, Debug)]
pub struct LineChart {
    title: String,
    subtitle: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
    series: Vec<Series>,
    format: Format,
    log_y: bool,
    y_range: Option<(f64, f64)>,
}

impl LineChart {
    pub fn new(title: impl Into<String>) -> Self {
        LineChart {
            title: title.into(),
            subtitle: None,
            x_label: None,
            y_label: None,
            series: Vec::new(),
            format: Format::Number,
            log_y: false,
            y_range: None,
        }
    }

    pub fn subtitle(mut self, text: impl Into<String>) -> Self {
        self.subtitle = Some(text.into());
        self
    }

    pub fn x_label(mut self, text: impl Into<String>) -> Self {
        self.x_label = Some(text.into());
        self
    }

    pub fn y_label(mut self, text: impl Into<String>) -> Self {
        self.y_label = Some(text.into());
        self
    }

    /// How y values are written (axis ticks, labels, tooltips, table).
    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    /// Logarithmic y axis — useful for losses spanning several decades.
    /// Points with y ≤ 0 are left out.
    pub fn log_y(mut self) -> Self {
        self.log_y = true;
        self
    }

    /// Fix the y axis to `[lo, hi]` instead of fitting the data.
    pub fn y_range(mut self, lo: f64, hi: f64) -> Self {
        assert!(hi > lo, "y_range: hi must exceed lo");
        self.y_range = Some((lo, hi));
        self
    }

    /// Add a series of `(x, y)` points. Non-finite y values break the line.
    ///
    /// # Panics
    /// When adding a ninth series: past eight, colors stop being reliably
    /// distinguishable — split the chart or combine series instead.
    pub fn series<X: Scalar, Y: Scalar>(
        mut self,
        name: impl Into<String>,
        points: impl IntoIterator<Item = (X, Y)>,
    ) -> Self {
        assert!(
            self.series.len() < MAX_SERIES,
            "a line chart holds at most {MAX_SERIES} series; split it into several charts"
        );
        self.series.push(Series {
            name: name.into(),
            points: points
                .into_iter()
                .map(|(x, y)| (x.to_f64(), y.to_f64()))
                .collect(),
        });
        self
    }

    /// Add a series whose x values are 1, 2, 3, …
    pub fn values<Y: Scalar>(
        self,
        name: impl Into<String>,
        ys: impl IntoIterator<Item = Y>,
    ) -> Self {
        self.series(name, ys.into_iter().enumerate().map(|(i, y)| (i + 1, y)))
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    /// A standalone SVG document.
    pub fn to_svg(&self, theme: Theme) -> String {
        let layout = self.layout();
        let head = self.head(&layout);
        standalone_svg(&head, theme, WIDTH, |y0| self.body(&layout, y0))
    }

    /// Write [`to_svg`](Self::to_svg) to `path`.
    pub fn save_svg(&self, path: impl AsRef<Path>, theme: Theme) -> std::io::Result<()> {
        std::fs::write(path, self.to_svg(theme))
    }

    pub(crate) fn head(&self, layout: &Layout) -> Head<'_> {
        let legend = if self.series.len() >= 2 && !layout.direct {
            self.series
                .iter()
                .enumerate()
                .map(|(i, s)| (s.name.as_str(), i + 1))
                .collect()
        } else {
            Vec::new()
        };
        Head {
            title: &self.title,
            subtitle: self.subtitle.as_deref(),
            legend,
        }
    }

    pub(crate) fn layout(&self) -> Layout {
        let y_ok = |y: f64| y.is_finite() && (!self.log_y || y > 0.0);
        let (mut x_lo, mut x_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y_lo, mut y_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut integer_x = true;
        for s in &self.series {
            for &(x, y) in &s.points {
                if !x.is_finite() || !y_ok(y) {
                    continue;
                }
                x_lo = x_lo.min(x);
                x_hi = x_hi.max(x);
                y_lo = y_lo.min(y);
                y_hi = y_hi.max(y);
                integer_x &= x.fract() == 0.0;
            }
        }
        if !x_lo.is_finite() {
            (x_lo, x_hi, y_lo, y_hi) = (0.0, 1.0, if self.log_y { 0.1 } else { 0.0 }, 1.0);
        }
        let y = match (self.y_range, self.log_y) {
            (Some((lo, hi)), false) => Scale::linear(lo, hi, 5, false, false),
            (Some((lo, hi)), true) => Scale::log(lo.max(f64::MIN_POSITIVE), hi),
            (None, true) => Scale::log(y_lo, y_hi),
            (None, false) => Scale::linear(y_lo, y_hi, 5, true, false),
        };
        let x = Scale::linear(x_lo, x_hi, 8, false, integer_x);

        let y_px = |v: f64| PLOT_H - y.unit(v).clamp(0.0, 1.0) * PLOT_H;

        // Last plotted point of each series.
        let ends: Vec<Option<(f64, f64)>> = self
            .series
            .iter()
            .map(|s| {
                s.points
                    .iter()
                    .rev()
                    .find(|&&(px, py)| px.is_finite() && y_ok(py))
                    .copied()
            })
            .collect();

        // Direct end labels replace the legend when there are few series,
        // all ending at the right edge, far enough apart not to collide.
        let n = self.series.len();
        let mut direct = (1..=4).contains(&n) && ends.iter().all(|e| matches!(e, Some((ex, _)) if *ex == x_hi));
        if direct {
            let ys: Vec<f64> = ends.iter().flatten().map(|&(_, ey)| y_px(ey)).collect();
            for i in 0..ys.len() {
                for j in i + 1..ys.len() {
                    if (ys[i] - ys[j]).abs() < 18.0 {
                        direct = false;
                    }
                }
            }
        }
        let labels: Vec<(String, String)> = self
            .series
            .iter()
            .zip(&ends)
            .map(|(s, e)| {
                let value = e.map(|(_, ey)| format_value(ey, self.format)).unwrap_or_default();
                let name = if n == 1 { String::new() } else { s.name.clone() };
                (name, value)
            })
            .collect();

        let tick_w = y
            .ticks
            .iter()
            .map(|&t| text_width(&y.tick_label(t, self.format), 11.0))
            .fold(0.0, f64::max);
        let left = if self.y_label.is_some() { 22.0 } else { 0.0 } + tick_w + 10.0;
        let right = if direct {
            labels
                .iter()
                .map(|(name, value)| {
                    let gap = if name.is_empty() { 0.0 } else { 6.0 };
                    text_width(name, 12.0) + gap + text_width(value, 12.0)
                })
                .fold(0.0, f64::max)
                + 16.0
        } else {
            let last = x.ticks.last().map(|&t| x.tick_label(t, Format::Number));
            (last.map_or(0.0, |l| text_width(&l, 11.0)) / 2.0 + 4.0).max(12.0)
        };
        Layout {
            x,
            y,
            left,
            right: WIDTH - right,
            direct,
            labels,
        }
    }

    pub(crate) fn body(&self, l: &Layout, y0: f64) -> Body {
        let top = y0 + 10.0;
        let bottom = top + PLOT_H;
        let plot_w = l.right - l.left;
        let xp = |v: f64| l.left + l.x.unit(v) * plot_w;
        let yp = |v: f64| bottom - l.y.unit(v).clamp(0.0, 1.0) * PLOT_H;
        let accepted = |y: f64| l.y.accepts(y);
        let mut s = String::new();

        // Gridlines and y ticks; the bottom tick sits on the baseline.
        for &t in &l.y.ticks {
            let y = yp(t).round() + 0.5;
            if (yp(t) - bottom).abs() > 0.5 {
                s += &format!(
                    "<line class=\"fp-grid\" x1=\"{}\" x2=\"{}\" y1=\"{y}\" y2=\"{y}\"/>",
                    px(l.left),
                    px(l.right)
                );
            }
            s += &format!(
                "<text class=\"fp-tick\" x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
                px(l.left - 8.0),
                px(yp(t) + 4.0),
                esc(&l.y.tick_label(t, self.format))
            );
        }
        let base = bottom.round() + 0.5;
        s += &format!(
            "<line class=\"fp-axis\" x1=\"{}\" x2=\"{}\" y1=\"{base}\" y2=\"{base}\"/>",
            px(l.left),
            px(l.right)
        );

        // X tick labels, dropping any that would collide with the previous one.
        let mut last_end = f64::NEG_INFINITY;
        for &t in &l.x.ticks {
            let label = l.x.tick_label(t, Format::Number);
            let w = text_width(&label, 11.0);
            let x = xp(t);
            if x - w / 2.0 < last_end + 8.0 {
                continue;
            }
            last_end = x + w / 2.0;
            s += &format!(
                "<text class=\"fp-tick\" x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                px(x),
                px(bottom + 18.0),
                esc(&label)
            );
        }
        let mut height = bottom + 26.0;
        if let Some(label) = &self.x_label {
            s += &format!(
                "<text class=\"fp-at\" x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                px((l.left + l.right) / 2.0),
                px(bottom + 40.0),
                esc(label)
            );
            height = bottom + 46.0;
        }
        if let Some(label) = &self.y_label {
            s += &format!(
                "<text class=\"fp-at\" transform=\"translate(12 {}) rotate(-90)\" text-anchor=\"middle\">{}</text>",
                px((top + bottom) / 2.0),
                esc(label)
            );
        }

        // Lines, broken at missing values.
        for (i, series) in self.series.iter().enumerate() {
            let mut d = String::new();
            let mut pen_down = false;
            for &(x, y) in &series.points {
                if !x.is_finite() || !accepted(y) {
                    pen_down = false;
                    continue;
                }
                d += if pen_down { "L" } else { "M" };
                d += &format!("{},{}", px(xp(x)), px(yp(y)));
                pen_down = true;
            }
            if !d.is_empty() {
                s += &format!("<path class=\"fp-l fp-s{}\" d=\"{d}\"/>", i + 1);
            }
        }
        // End markers (drawn after all lines so their rings sit on top), then labels.
        for (i, series) in self.series.iter().enumerate() {
            let end = series
                .points
                .iter()
                .rev()
                .find(|&&(x, y)| x.is_finite() && accepted(y));
            if let Some(&(x, y)) = end {
                s += &format!(
                    "<circle class=\"fp-d{}\" cx=\"{}\" cy=\"{}\" r=\"4\"/>",
                    i + 1,
                    px(xp(x)),
                    px(yp(y))
                );
                if l.direct {
                    let (name, value) = &l.labels[i];
                    let name_part = if name.is_empty() {
                        String::new()
                    } else {
                        format!("<tspan class=\"fp-dn\">{} </tspan>", esc(name))
                    };
                    s += &format!(
                        "<text x=\"{}\" y=\"{}\">{name_part}<tspan class=\"fp-dv\">{}</tspan></text>",
                        px(xp(x) + 10.0),
                        px(yp(y) + 4.0),
                        esc(value)
                    );
                }
            }
        }
        s += "<g class=\"fp-hover\"></g>";

        // Hover data: one column per distinct x, listing every series there.
        let mut xs: Vec<f64> = self
            .series
            .iter()
            .flat_map(|s| s.points.iter().filter(|p| p.0.is_finite() && accepted(p.1)).map(|p| p.0))
            .collect();
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        let lookup = |series: &Series, x: f64| {
            series
                .points
                .iter()
                .rev()
                .find(|p| p.0 == x && accepted(p.1))
                .map(|p| p.1)
        };
        let x_name = self.x_label.as_deref().unwrap_or("x");
        let stride = xs.len().div_ceil(MAX_HOVER_COLS).max(1);
        let mut cols = Vec::new();
        for (k, &x) in xs.iter().enumerate() {
            if k % stride != 0 && k != xs.len() - 1 {
                continue;
            }
            let rows: Vec<String> = self
                .series
                .iter()
                .enumerate()
                .filter_map(|(i, sr)| {
                    lookup(sr, x).map(|y| {
                        format!("[{i},{},{}]", px(yp(y)), json_str(&format_value(y, self.format)))
                    })
                })
                .collect();
            cols.push(format!(
                "[{},{},[{}]]",
                px(xp(x)),
                json_str(&format!("{x_name} {}", format_value(x, Format::Number))),
                rows.join(",")
            ));
        }
        let names: Vec<String> = self.series.iter().map(|s| json_str(&s.name)).collect();
        let json = format!(
            "{{\"kind\":\"line\",\"top\":{},\"bottom\":{},\"series\":[{}],\"cols\":[{}]}}",
            px(top),
            px(bottom),
            names.join(","),
            cols.join(",")
        );

        // Table view: every value, one row per x.
        let mut table = format!("<table><thead><tr><th scope=\"col\">{}</th>", esc(x_name));
        for sr in &self.series {
            table += &format!("<th scope=\"col\">{}</th>", esc(&sr.name));
        }
        table += "</tr></thead><tbody>";
        for &x in &xs {
            table += &format!("<tr><th scope=\"row\">{}</th>", format_value(x, Format::Number));
            for sr in &self.series {
                let cell = lookup(sr, x).map(|y| format_value(y, self.format)).unwrap_or_default();
                table += &format!("<td>{cell}</td>");
            }
            table += "</tr>";
        }
        table += "</tbody></table>";

        Body {
            width: WIDTH,
            height,
            svg: s,
            json,
            table,
        }
    }
}

/// Scales and margins, decided before drawing.
pub(crate) struct Layout {
    x: Scale,
    y: Scale,
    left: f64,
    right: f64,
    direct: bool,
    labels: Vec<(String, String)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curves() -> LineChart {
        LineChart::new("Loss")
            .x_label("Epoch")
            .series("train", [(1, 2.3), (2, 0.9), (3, 0.4)])
            .series("test", [(1, 2.2), (2, 1.1), (3, 0.7)])
    }

    #[test]
    fn renders_well_formed_svg() {
        let svg = curves().to_svg(Theme::Light);
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert_eq!(svg.matches("<path class=\"fp-l").count(), 2);
        assert_eq!(svg.matches("<circle").count(), 2);
    }

    #[test]
    fn far_apart_ends_get_direct_labels_instead_of_legend() {
        let c = curves();
        let l = c.layout();
        assert!(l.direct);
        assert!(c.head(&l).legend.is_empty());
    }

    #[test]
    fn converging_ends_fall_back_to_legend() {
        let c = LineChart::new("Loss")
            .series("a", [(1, 1.0), (2, 0.50)])
            .series("b", [(1, 0.9), (2, 0.51)]);
        let l = c.layout();
        assert!(!l.direct);
        assert_eq!(c.head(&l).legend.len(), 2);
    }

    #[test]
    fn missing_values_break_the_line() {
        let svg = LineChart::new("t")
            .values("a", [1.0, f64::NAN, 3.0, 4.0])
            .to_svg(Theme::Light);
        let d = svg.split("d=\"").nth(1).unwrap();
        assert_eq!(d.split('"').next().unwrap().matches('M').count(), 2);
    }

    #[test]
    fn labels_are_escaped() {
        let svg = LineChart::new("<b>")
            .values("x&y", [1.0, 2.0])
            .values("z", [5.0, 0.0])
            .to_svg(Theme::Dark);
        assert!(svg.contains("&lt;b&gt;") && svg.contains("x&amp;y"));
        assert!(!svg.contains("<b>"));
    }

    #[test]
    fn log_axis_skips_nonpositive_points() {
        let c = LineChart::new("t").values("a", [1.0, 0.0, 0.01]).log_y();
        let body = c.body(&c.layout(), 0.0);
        assert_eq!(body.svg.matches('M').count(), 2);
    }

    #[test]
    #[should_panic(expected = "at most 8 series")]
    fn ninth_series_is_rejected() {
        let mut c = LineChart::new("t");
        for i in 0..9 {
            c = c.values(format!("s{i}"), [1.0]);
        }
    }
}
