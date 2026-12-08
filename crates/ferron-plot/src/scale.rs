//! Axis scales, tick placement and number formatting.

/// How values on the y axis (and in tooltips, labels, tables) are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Format {
    /// Plain numbers: `0.0312`, `97.25`, `12,345`.
    #[default]
    Number,
    /// Fractions shown as percentages: `0.9725` → `97.25%`.
    Percent,
}

/// A 1-2-5 step that splits `span` into roughly `target` intervals.
pub(crate) fn nice_step(span: f64, target: usize) -> f64 {
    let raw = span / target.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = if norm < 1.5 {
        1.0
    } else if norm < 3.0 {
        2.0
    } else if norm < 7.0 {
        5.0
    } else {
        10.0
    };
    step * mag
}

/// A continuous scale mapping data values to pixels.
#[derive(Clone, Debug)]
pub(crate) struct Scale {
    pub lo: f64,
    pub hi: f64,
    pub log: bool,
    pub ticks: Vec<f64>,
    /// Tick spacing in data units (linear scales; used to pick decimals).
    pub step: f64,
}

impl Scale {
    /// Linear scale over `[lo, hi]`. With `extend`, the ends are rounded out
    /// to whole ticks (y axes); otherwise the domain is the data extent and
    /// ticks fall inside it (x axes).
    pub fn linear(mut lo: f64, mut hi: f64, target: usize, extend: bool, integer: bool) -> Scale {
        if hi <= lo || hi.is_nan() || lo.is_nan() {
            let pad = if lo == 0.0 { 1.0 } else { lo.abs() * 0.1 };
            lo -= pad;
            hi += pad;
        }
        let mut step = nice_step(hi - lo, target);
        if integer && step < 1.0 {
            step = 1.0;
        }
        if extend {
            lo = (lo / step).floor() * step;
            hi = (hi / step).ceil() * step;
        }
        let first = (lo / step - 1e-9).ceil() as i64;
        let last = (hi / step + 1e-9).floor() as i64;
        let ticks = (first..=last).map(|i| i as f64 * step).collect();
        Scale { lo, hi, log: false, ticks, step }
    }

    /// Base-10 log scale covering `[lo, hi]` (both > 0). Ticks are 1-2-5,
    /// 1-3 or powers of ten depending on the span, and the domain ends at
    /// the nearest tick outside the data.
    pub fn log(lo: f64, hi: f64) -> Scale {
        let a = lo.log10().floor();
        let mut b = hi.log10().ceil();
        if b <= a {
            b = a + 1.0;
        }
        let mults: &[f64] = match (b - a) as i64 {
            0..=3 => &[1.0, 2.0, 5.0],
            4..=5 => &[1.0, 3.0],
            _ => &[1.0],
        };
        let mut candidates = Vec::new();
        for e in a as i32..=b as i32 {
            for &m in mults {
                candidates.push(m * 10f64.powi(e));
            }
        }
        let tol = 1.0 + 1e-9;
        let d_lo = candidates
            .iter()
            .copied()
            .filter(|&t| t <= lo * tol)
            .fold(10f64.powf(a), f64::max);
        let d_hi = candidates
            .iter()
            .copied()
            .filter(|&t| t * tol >= hi)
            .fold(10f64.powf(b), f64::min);
        let d_hi = if d_hi <= d_lo { d_lo * 10.0 } else { d_hi };
        let ticks = candidates
            .into_iter()
            .filter(|&t| t * tol >= d_lo && t <= d_hi * tol)
            .collect();
        Scale {
            lo: d_lo,
            hi: d_hi,
            log: true,
            ticks,
            step: 0.0,
        }
    }

    /// Position of `v` in `[0, 1]` along the domain.
    pub fn unit(&self, v: f64) -> f64 {
        if self.log {
            (v.log10() - self.lo.log10()) / (self.hi.log10() - self.lo.log10())
        } else {
            (v - self.lo) / (self.hi - self.lo)
        }
    }

    /// Whether `v` can be placed on this scale.
    pub fn accepts(&self, v: f64) -> bool {
        v.is_finite() && (!self.log || v > 0.0)
    }

    /// Tick label text.
    pub fn tick_label(&self, v: f64, fmt: Format) -> String {
        if self.log {
            return format_value(v, fmt);
        }
        let compact = self.ticks.iter().any(|t| t.abs() >= 10_000.0);
        match fmt {
            Format::Percent => format!("{}%", fixed(v * 100.0, decimals_for(self.step * 100.0))),
            Format::Number if compact => compact_number(v),
            Format::Number => fixed(v, decimals_for(self.step)),
        }
    }
}

/// Decimals needed to write multiples of `step` exactly.
fn decimals_for(step: f64) -> usize {
    if step >= 1.0 || step <= 0.0 {
        0
    } else {
        ((-step.log10()) - 1e-9).ceil().clamp(0.0, 10.0) as usize
    }
}

/// `v` with `decimals` places; integers get thousands separators.
fn fixed(v: f64, decimals: usize) -> String {
    let s = format!("{:.*}", decimals, v);
    let (int, frac) = match s.split_once('.') {
        Some((i, f)) => (i.to_string(), Some(f.to_string())),
        None => (s, None),
    };
    let (sign, digits) = match int.strip_prefix('-') {
        Some(d) => ("-", d.to_string()),
        None => ("", int),
    };
    let sign = if digits.chars().all(|c| c == '0') && frac.as_deref().is_none_or(|f| f.chars().all(|c| c == '0')) {
        ""
    } else {
        sign
    };
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    match frac {
        Some(f) => format!("{sign}{grouped}.{f}"),
        None => format!("{sign}{grouped}"),
    }
}

/// `12K`, `1.5M` — for axes that reach 10,000.
fn compact_number(v: f64) -> String {
    let a = v.abs();
    let (div, suffix) = if a >= 1e9 {
        (1e9, "B")
    } else if a >= 1e6 {
        (1e6, "M")
    } else if a >= 1e3 {
        (1e3, "K")
    } else {
        return fixed(v, 0);
    };
    let s = format!("{:.1}", v / div);
    format!("{}{suffix}", s.trim_end_matches('0').trim_end_matches('.'))
}

/// A value for labels, tooltips and tables: about four significant digits.
pub fn format_value(v: f64, fmt: Format) -> String {
    if !v.is_finite() {
        return "–".into();
    }
    match fmt {
        Format::Percent => format!("{}%", significant(v * 100.0)),
        Format::Number => significant(v),
    }
}

fn significant(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    if a >= 10_000.0 {
        return fixed(v, 0);
    }
    if a < 1e-4 {
        return format!("{v:.2e}");
    }
    let decimals = (3.0 - a.log10().floor()).clamp(0.0, 10.0) as usize;
    let s = fixed(v, decimals);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// Rough rendered width in px of `text` at `size` px in the system sans.
pub(crate) fn text_width(text: &str, size: f64) -> f64 {
    text.chars().count() as f64 * size * 0.6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_steps() {
        assert_eq!(nice_step(10.0, 5), 2.0);
        assert_eq!(nice_step(1.0, 5), 0.2);
        assert_eq!(nice_step(700.0, 5), 100.0);
    }

    #[test]
    fn linear_extended_scale() {
        let s = Scale::linear(0.13, 2.31, 5, true, false);
        assert_eq!(s.lo, 0.0);
        assert!((s.hi - 2.5).abs() < 1e-12);
        assert_eq!(s.ticks.len(), 6);
        assert_eq!(s.tick_label(0.5, Format::Number), "0.5");
        assert_eq!(s.tick_label(2.0, Format::Number), "2.0");
    }

    #[test]
    fn integer_x_scale_keeps_data_extent() {
        let s = Scale::linear(1.0, 3.0, 8, false, true);
        assert_eq!((s.lo, s.hi), (1.0, 3.0));
        assert_eq!(s.ticks, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn log_scale_ticks() {
        let s = Scale::log(0.0093, 0.95);
        assert_eq!((s.lo, s.hi), (0.005, 1.0));
        assert_eq!(s.ticks.len(), 8);
        assert!((s.unit(0.1) - (0.1f64 / 0.005).log10() / 200f64.log10()).abs() < 1e-12);
        let wide = Scale::log(1e-6, 3.0);
        assert_eq!((wide.lo, wide.hi), (1e-6, 10.0));
        assert_eq!(wide.ticks.len(), 8); // powers of ten only
    }

    #[test]
    fn formatting() {
        assert_eq!(format_value(0.031234, Format::Number), "0.03123");
        assert_eq!(format_value(97.25, Format::Number), "97.25");
        assert_eq!(format_value(12345.6, Format::Number), "12,346");
        assert_eq!(format_value(0.9725, Format::Percent), "97.25%");
        assert_eq!(format_value(f64::NAN, Format::Number), "–");
        assert_eq!(compact_number(20_000.0), "20K");
        assert_eq!(compact_number(1_500_000.0), "1.5M");
        assert_eq!(fixed(-0.0, 1), "0.0");
        assert_eq!(fixed(1234567.0, 0), "1,234,567");
        let p = Scale::linear(0.9, 1.0, 5, true, false);
        assert_eq!(p.tick_label(0.92, Format::Percent), "92%");
    }
}
