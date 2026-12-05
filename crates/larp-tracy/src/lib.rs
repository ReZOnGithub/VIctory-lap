//! Stand-in for larp's `larp-tracy` (gamingwithhomie/larp, GPL-3.0-or-later),
//! which `larp-shader` names for its profiler zones: here a zone records
//! nothing, so the translator crate is taken as it is.

/// A zone that records nothing.
pub struct Zone;

impl Zone {
    /// The zone of a build without a profiler.
    #[inline(always)]
    pub fn off() -> Zone {
        Zone
    }
}

#[doc(hidden)]
pub fn __unused(_: std::fmt::Arguments<'_>) {}

/// A [`Zone`] named `$name`, with an optional text in `format!` form.
#[macro_export]
macro_rules! zone {
    ($name:literal) => {
        $crate::Zone::off()
    };
    ($name:literal, $($text:tt)+) => {{
        if false {
            $crate::__unused(format_args!($($text)+));
        }
        $crate::Zone::off()
    }};
}

/// [`zone!`] in a path that runs thousands of times a frame.
#[macro_export]
macro_rules! zone_fine {
    ($($any:tt)+) => {
        $crate::zone!($($any)+)
    };
}
