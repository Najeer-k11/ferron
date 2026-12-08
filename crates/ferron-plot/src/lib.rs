//! # ferron-plot
//!
//! Charts for training runs, written from scratch with no dependencies:
//!
//! - [`History`] records metrics while you train and saves them as CSV.
//! - [`LineChart`] draws loss/accuracy curves; [`Heatmap`] draws confusion
//!   matrices and other grids.
//! - Each chart renders to a standalone SVG ([`Theme`] picks light or dark),
//!   or goes into a [`Report`]: one self-contained HTML file with hover
//!   readouts, keyboard access, table views and automatic dark mode.
//!
//! ```no_run
//! use ferron_plot::{Format, Heatmap, History, Report};
//!
//! let mut h = History::new();
//! for epoch in 1..=10 {
//!     let (train_loss, test_loss, acc) = (1.0 / epoch as f64, 1.2 / epoch as f64, 0.9);
//!     h.log("train", epoch, train_loss);
//!     h.log("test", epoch, test_loss);
//!     h.log("accuracy", epoch, acc);
//! }
//! let cm = vec![vec![48, 2], vec![3, 47]];
//! Report::new("My run")
//!     .chart(h.chart("Loss", &["train", "test"]).x_label("Epoch"))
//!     .chart(h.chart("Test accuracy", &["accuracy"]).x_label("Epoch").format(Format::Percent))
//!     .chart(Heatmap::confusion_matrix("Confusion matrix", &cm, &["no", "yes"]))
//!     .save("run.html")?;
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! Colors come from a palette checked for color-vision deficiencies; series
//! keep their color in fixed order and a chart holds at most eight. Two
//! measures with different units (loss and accuracy) belong in two charts,
//! never on a shared plot with two y axes.

mod frame;
mod heatmap;
mod history;
mod line;
mod report;
mod scale;
mod style;
mod util;

pub use heatmap::Heatmap;
pub use history::History;
pub use line::LineChart;
pub use report::{Chart, Report};
pub use scale::{Format, format_value};
pub use style::{MAX_SERIES, Theme};

/// Numbers that can be plotted: every primitive integer and float type.
pub trait Scalar: Copy {
    fn to_f64(self) -> f64;
}

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}

scalar!(f32, f64, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
