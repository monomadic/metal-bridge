//! Opt-in wall-time accounting by named span, for finding where a port spends
//! its time. Off by default: a disabled span costs one atomic load. Spans only
//! read the clock, so enabling them changes no output value.
//!
//! Spans nest, and every span adds its whole duration to its own name, so a
//! caller's span includes the bridge spans (`bridge.feed`, `bridge.run`,
//! `bridge.read`) that ran inside it. Totals are process-wide.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);
static TOTALS: Mutex<BTreeMap<&'static str, (Duration, u64)>> = Mutex::new(BTreeMap::new());

/// Turn accounting on or off for the whole process.
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Times from creation to drop when accounting is on.
pub struct Span(Option<(&'static str, Instant)>);

/// Start a span; bind it to a name (`let _span = ...`) so it lasts the scope.
pub fn span(name: &'static str) -> Span {
    Span(
        ENABLED
            .load(Ordering::Relaxed)
            .then(|| (name, Instant::now())),
    )
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((name, start)) = self.0.take() {
            let elapsed = start.elapsed();
            let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
            let entry = totals.entry(name).or_default();
            entry.0 += elapsed;
            entry.1 += 1;
        }
    }
}

/// Return `(name, seconds, calls)` for every span since the last call, and reset.
pub fn take() -> Vec<(&'static str, f64, u64)> {
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *totals)
        .into_iter()
        .map(|(name, (time, calls))| (name, time.as_secs_f64(), calls))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spans_count_only_when_enabled() {
        drop(span("profile.test.off"));
        enable(true);
        drop(span("profile.test.on"));
        enable(false);
        let totals = take();
        assert!(totals.iter().any(|t| t.0 == "profile.test.on" && t.2 == 1));
        assert!(!totals.iter().any(|t| t.0 == "profile.test.off"));
    }
}
