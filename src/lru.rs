//! A small least-recently-used map for the crate's caches.
//!
//! Lookups and inserts are O(1); eviction scans for the oldest entry, which
//! is negligible beside building a graph or compiling a kernel, the work a
//! miss already costs. Caching only decides *whether* something is rebuilt,
//! never what is built, so eviction changes no output value.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use std::collections::HashMap;

pub(crate) struct Lru<V> {
    capacity: usize,
    tick: u64,
    entries: HashMap<String, (V, u64)>,
}

impl<V: Clone> Lru<V> {
    /// A cache of at most `capacity` entries (at least one).
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::new(),
        }
    }

    fn next(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// The value for `key`, marked as most recently used.
    pub(crate) fn get(&mut self, key: &str) -> Option<V> {
        let tick = self.next();
        self.entries.get_mut(key).map(|(value, used)| {
            *used = tick;
            value.clone()
        })
    }

    /// Insert `value` under `key` unless the key is already present, evicting
    /// the least recently used entry if full. Returns the value now cached,
    /// so racing builders all end up with the first one inserted.
    pub(crate) fn insert(&mut self, key: &str, value: V) -> V {
        if let Some(existing) = self.get(key) {
            return existing;
        }
        if self.entries.len() >= self.capacity {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone())
            {
                self.entries.remove(&oldest);
            }
        }
        let tick = self.next();
        self.entries.insert(key.to_owned(), (value.clone(), tick));
        value
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::Lru;

    #[test]
    fn evicts_least_recently_used() {
        let mut cache = Lru::new(2);
        cache.insert("a", 1);
        cache.insert("b", 2);
        assert_eq!(cache.get("a"), Some(1)); // "b" is now the oldest
        cache.insert("c", 3);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("a"), Some(1));
        assert_eq!(cache.get("c"), Some(3));
    }

    #[test]
    fn first_insert_wins() {
        let mut cache = Lru::new(1);
        assert_eq!(cache.insert("k", 1), 1);
        assert_eq!(cache.insert("k", 2), 1);
        assert_eq!(Lru::<u8>::new(0).capacity, 1);
    }
}
