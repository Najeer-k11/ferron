//! What every chart renders to, and the standalone-SVG wrapper around it.

use crate::scale::text_width;
use crate::style::{Theme, svg_css};
use crate::util::{esc, px};

/// A rendered chart body: plot SVG elements plus the data the HTML report
/// needs for its hover layer and table view.
pub(crate) struct Body {
    pub width: f64,
    pub height: f64,
    /// SVG elements (no `<svg>` wrapper), positioned from y = `y0`.
    pub svg: String,
    /// JSON object driving the hover layer.
    pub json: String,
    /// `<table>` with every plotted value.
    pub table: String,
}

/// Title, subtitle and legend shared by all charts.
pub(crate) struct Head<'a> {
    pub title: &'a str,
    pub subtitle: Option<&'a str>,
    /// Series names with their palette slot (1-based) — empty for no legend.
    pub legend: Vec<(&'a str, usize)>,
}

/// Header drawn inside a standalone SVG; returns (elements, height).
fn svg_header(head: &Head, width: f64) -> (String, f64) {
    let mut s = format!(
        "<text class=\"fp-title\" x=\"0\" y=\"16\">{}</text>",
        esc(head.title)
    );
    let mut y = 16.0;
    if let Some(sub) = head.subtitle {
        y += 20.0;
        s += &format!("<text class=\"fp-sub\" x=\"0\" y=\"{}\">{}</text>", px(y), esc(sub));
    }
    if !head.legend.is_empty() {
        y += 24.0;
        let mut x = 0.0;
        for (name, slot) in &head.legend {
            let w = 22.0 + text_width(name, 12.0) + 18.0;
            if x > 0.0 && x + w > width {
                x = 0.0;
                y += 20.0;
            }
            s += &format!(
                "<line class=\"fp-l fp-s{slot}\" x1=\"{}\" x2=\"{}\" y1=\"{}\" y2=\"{}\"/>\
                 <text class=\"fp-dn\" x=\"{}\" y=\"{}\">{}</text>",
                px(x + 1.0),
                px(x + 15.0),
                px(y - 4.0),
                px(y - 4.0),
                px(x + 22.0),
                px(y),
                esc(name)
            );
            x += w;
        }
    }
    (s, y + 8.0)
}

/// A complete SVG document: background, header and body, with fixed colors.
pub(crate) fn standalone_svg(
    head: &Head,
    theme: Theme,
    width: f64,
    render: impl FnOnce(f64) -> Body,
) -> String {
    const PAD: f64 = 20.0;
    let (header, header_h) = svg_header(head, width);
    let body = render(header_h);
    let (w, h) = (body.width + 2.0 * PAD, body.height + 2.0 * PAD);
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\" \
         role=\"img\" aria-label=\"{label}\">\
         <style>{css}</style>\
         <rect class=\"fp-bg\" width=\"{w}\" height=\"{h}\"/>\
         <g transform=\"translate({PAD} {PAD})\">{header}{svg}</g></svg>\n",
        w = px(w),
        h = px(h),
        label = esc(head.title),
        css = svg_css(theme),
        svg = body.svg,
    )
}
