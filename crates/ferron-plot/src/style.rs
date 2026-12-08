//! Colors and CSS. Every chart is drawn with CSS classes; the colors behind
//! them come either from fixed hex values (standalone SVG) or from CSS
//! custom properties that switch between light and dark mode (HTML report).

/// Color scheme for a standalone SVG. HTML reports follow the viewer's
/// light/dark setting instead and offer a toggle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Theme {
    #[default]
    Light,
    Dark,
}

/// Maximum number of series on one chart: the categorical palette has eight
/// validated hues and a ninth is never generated.
pub const MAX_SERIES: usize = 8;

struct Colors {
    surface: &'static str,
    page: &'static str,
    ink: &'static str,
    ink2: &'static str,
    grid: &'static str,
    axis: &'static str,
    border: &'static str,
    series: [&'static str; MAX_SERIES],
}

const LIGHT: Colors = Colors {
    surface: "#ffffff",
    page: "#f9f9f9",
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    border: "rgba(11,11,11,0.10)",
    series: [
        "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
    ],
};

const DARK: Colors = Colors {
    surface: "#191919",
    page: "#0b0b0b",
    ink: "#efefef",
    ink2: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    border: "rgba(255,255,255,0.10)",
    series: [
        "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
    ],
};

/// Sequential blue ramp, steps 100 → 700 (light → dark).
const RAMP: [&str; 13] = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
    "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
];

/// Number of quantized steps used for sequential (magnitude) fills.
pub(crate) const SEQ_STEPS: usize = RAMP.len();

/// Ramp step for magnitude index `k` (0 = least). Low values recede toward
/// the surface: light steps on a light surface, dark steps on a dark one.
fn seq(theme: Theme, k: usize) -> &'static str {
    match theme {
        Theme::Light => RAMP[k],
        Theme::Dark => RAMP[SEQ_STEPS - 1 - k],
    }
}

/// White or near-black, whichever contrasts more with the fill `hex`.
fn ink_on(hex: &str) -> &'static str {
    let channel = |i: usize| {
        let c = u8::from_str_radix(&hex[i..i + 2], 16).unwrap_or(0) as f64 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let l = 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
    let near_black = 0.2126 * 0.0034 + 0.7152 * 0.0034 + 0.0722 * 0.0034; // #0b0b0b
    let vs_white = 1.05 / (l + 0.05);
    let vs_black = (l + 0.05) / (near_black + 0.05);
    if vs_white >= vs_black { "#ffffff" } else { "#0b0b0b" }
}

/// `(name, value)` for every color role in `theme`.
fn roles(theme: Theme) -> Vec<(String, String)> {
    let c = match theme {
        Theme::Light => &LIGHT,
        Theme::Dark => &DARK,
    };
    let mut v: Vec<(String, String)> = [
        ("surface", c.surface),
        ("page", c.page),
        ("ink", c.ink),
        ("ink2", c.ink2),
        ("grid", c.grid),
        ("axis", c.axis),
        ("border", c.border),
    ]
    .iter()
    .map(|(n, h)| (n.to_string(), h.to_string()))
    .collect();
    for (i, h) in c.series.iter().enumerate() {
        v.push((format!("s{}", i + 1), h.to_string()));
    }
    // Exactly-zero cells get the neutral gray that reads as "nothing".
    let zero = match theme {
        Theme::Light => "#efefef",
        Theme::Dark => "#383838",
    };
    v.push(("qz".into(), zero.into()));
    for k in 0..SEQ_STEPS {
        let fill = seq(theme, k);
        v.push((format!("q{k}"), fill.to_string()));
        v.push((format!("qi{k}"), ink_on(fill).to_string()));
    }
    v
}

const FONT: &str = "system-ui,-apple-system,\"Segoe UI\",sans-serif";

/// Chart class rules, with `color(role)` supplying each color.
fn chart_rules(color: &dyn Fn(&str) -> String) -> String {
    let mut s = format!(
        "text{{font-family:{FONT}}}\
         .fp-bg{{fill:{surface}}}\
         .fp-grid{{stroke:{grid};stroke-width:1}}\
         .fp-axis{{stroke:{axis};stroke-width:1}}\
         .fp-tick{{fill:{ink2};font-size:11px;font-variant-numeric:tabular-nums}}\
         .fp-at{{fill:{ink2};font-size:12px}}\
         .fp-title{{fill:{ink};font-size:16px;font-weight:600}}\
         .fp-sub{{fill:{ink2};font-size:12px}}\
         .fp-dn{{fill:{ink2};font-size:12px}}\
         .fp-dv{{fill:{ink};font-size:12px;font-weight:600;font-variant-numeric:tabular-nums}}\
         .fp-l{{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}}\
         .fp-cross{{stroke:{ink2};stroke-width:1}}\
         .fp-hot{{stroke:{ink};stroke-width:2}}\
         .fp-cell{{font-size:11px;font-variant-numeric:tabular-nums}}",
        surface = color("surface"),
        grid = color("grid"),
        axis = color("axis"),
        ink = color("ink"),
        ink2 = color("ink2"),
    );
    for i in 1..=MAX_SERIES {
        let c = color(&format!("s{i}"));
        s += &format!(
            ".fp-s{i}{{stroke:{c}}}.fp-d{i}{{fill:{c};stroke:{surface};stroke-width:2}}",
            surface = color("surface")
        );
    }
    s += &format!(".fp-qz{{fill:{}}}", color("qz"));
    for k in 0..SEQ_STEPS {
        s += &format!(
            ".fp-q{k}{{fill:{}}}.fp-qi{k}{{fill:{}}}",
            color(&format!("q{k}")),
            color(&format!("qi{k}"))
        );
    }
    s
}

/// `<style>` content for a standalone SVG with fixed colors.
pub(crate) fn svg_css(theme: Theme) -> String {
    let r = roles(theme);
    chart_rules(&|name| {
        r.iter()
            .find(|(n, _)| n == name)
            .map(|(_, h)| h.clone())
            .unwrap_or_default()
    })
}

fn vars(theme: Theme) -> String {
    roles(theme)
        .iter()
        .map(|(n, h)| format!("--fp-{n}:{h};"))
        .collect()
}

/// Full stylesheet for an HTML report: theme variables (OS setting, overridable
/// by `data-theme` on the root element), chart classes and page chrome.
pub(crate) fn html_css() -> String {
    let light = vars(Theme::Light);
    let dark = vars(Theme::Dark);
    let rules = chart_rules(&|name| format!("var(--fp-{name})"));
    format!(
        "*{{box-sizing:border-box}}\
         .fp-root{{color-scheme:light;{light}}}\
         @media (prefers-color-scheme:dark){{:root:where(:not([data-theme=\"light\"])) .fp-root{{color-scheme:dark;{dark}}}}}\
         :root[data-theme=\"dark\"] .fp-root{{color-scheme:dark;{dark}}}\
         {rules}\
         body.fp-root{{margin:0;background:var(--fp-page);color:var(--fp-ink);font-family:{FONT};font-size:14px}}\
         .fp-head{{max-width:800px;margin:0 auto;padding:24px 16px 8px;display:flex;align-items:center;gap:16px}}\
         .fp-head h1{{font-size:20px;font-weight:600;margin:0;flex:1}}\
         .fp-head button{{font:inherit;font-size:13px;color:var(--fp-ink2);background:var(--fp-surface);border:1px solid var(--fp-border);border-radius:8px;padding:6px 12px;cursor:pointer}}\
         main{{max-width:800px;margin:0 auto;padding:8px 16px 32px;display:flex;flex-direction:column;gap:16px}}\
         .fp-card{{margin:0;background:var(--fp-surface);border:1px solid var(--fp-border);border-radius:12px;padding:20px}}\
         .fp-card h2{{font-size:16px;font-weight:600;margin:0}}\
         .fp-card .fp-subtitle{{color:var(--fp-ink2);font-size:13px;margin:4px 0 0}}\
         .fp-legend{{display:flex;flex-wrap:wrap;gap:6px 16px;margin:12px 0 0;padding:0;list-style:none;color:var(--fp-ink2);font-size:12px}}\
         .fp-legend li{{display:flex;align-items:center;gap:6px}}\
         .fp-wrap{{position:relative;margin-top:8px}}\
         .fp-wrap svg.fp-plot{{display:block;max-width:100%;height:auto;overflow:visible}}\
         .fp-wrap svg.fp-plot:focus{{outline:none}}\
         .fp-wrap svg.fp-plot:focus-visible{{outline:2px solid var(--fp-s1);outline-offset:4px;border-radius:4px}}\
         .fp-tip{{position:absolute;pointer-events:none;background:var(--fp-surface);border:1px solid var(--fp-border);border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,0.12);padding:8px 10px;font-size:12px;min-width:120px;white-space:nowrap;z-index:2}}\
         .fp-tip-head{{color:var(--fp-ink2);margin-bottom:4px}}\
         .fp-tip-row{{display:flex;align-items:center;gap:8px;line-height:20px}}\
         .fp-tip-row strong{{color:var(--fp-ink);font-weight:600;font-variant-numeric:tabular-nums}}\
         .fp-tip-row span{{color:var(--fp-ink2)}}\
         details.fp-table{{margin-top:12px;font-size:13px}}\
         details.fp-table summary{{color:var(--fp-ink2);cursor:pointer}}\
         .fp-scroll{{max-height:320px;overflow:auto;margin-top:8px}}\
         .fp-scroll table{{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}}\
         .fp-scroll th,.fp-scroll td{{padding:4px 10px;text-align:right;border-bottom:1px solid var(--fp-grid)}}\
         .fp-scroll th{{color:var(--fp-ink2);font-weight:600;position:sticky;top:0;background:var(--fp-surface)}}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink_on_picks_contrasting_text() {
        assert_eq!(ink_on("#cce3fd"), "#0b0b0b");
        assert_eq!(ink_on("#0e3d7e"), "#ffffff");
    }

    #[test]
    fn dark_ramp_recedes_toward_dark_surface() {
        assert_eq!(seq(Theme::Light, 0), "#cce3fd");
        assert_eq!(seq(Theme::Dark, 0), "#0e3d7e");
    }
}
