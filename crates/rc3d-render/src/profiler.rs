use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

/// Number of staging slots used for asynchronous GPU timestamp readback.
/// Two render passes can submit timestamps per frame (main film + overlay);
/// four slots cover normal pipelining without ever stalling the CPU.
const TIMER_STAGING_RING: usize = 4;

struct PendingTimestamps {
    slot: usize,
    labels: Vec<&'static str>,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// GPU timestamp query wrapper — captures wgpu timestamp at begin/end of each pass.
///
/// Readback is asynchronous: the CPU never waits for the GPU to finish a frame.
/// Samples are harvested on a later frame once their staging copy has completed.
pub struct GpuTimer {
    set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    staging_bufs: Vec<wgpu::Buffer>,
    capacity: u32,
    next_slot: u32,
    /// Raw timestamp ticks read back from a completed frame (in GPU clock ticks, not ns).
    /// Multiply by `timestamp_period_ns` to get nanoseconds.
    pub last_timestamps: Vec<u64>,
    /// Labels for the harvested timestamp pairs, in begin() order.
    pub labels: Vec<&'static str>,
    /// GPU timestamp period in nanoseconds (from `queue.get_timestamp_period()`).
    pub timestamp_period_ns: f32,
    /// Labels recorded during the frame currently being encoded.
    frame_labels: Vec<&'static str>,
    /// Staging slot + labels queued by `resolve()`, mapped after submit in `collect()`.
    frame_sample: Option<(usize, Vec<&'static str>)>,
    pending: VecDeque<PendingTimestamps>,
    slot_busy: [bool; TIMER_STAGING_RING],
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, capacity: u32, timestamp_period_ns: f32) -> Self {
        let set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Frame Timer Queries"),
            ty: wgpu::QueryType::Timestamp,
            count: capacity * 2,
        });
        let size = (capacity * 2 * 8) as u64;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Timer Resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_bufs = (0..TIMER_STAGING_RING)
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(match i {
                        0 => "Timer Staging 0",
                        1 => "Timer Staging 1",
                        2 => "Timer Staging 2",
                        _ => "Timer Staging 3",
                    }),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            set,
            resolve_buf,
            staging_bufs,
            capacity,
            next_slot: 0,
            last_timestamps: Vec::new(),
            labels: Vec::new(),
            timestamp_period_ns,
            frame_labels: Vec::new(),
            frame_sample: None,
            pending: VecDeque::with_capacity(TIMER_STAGING_RING),
            slot_busy: [false; TIMER_STAGING_RING],
        }
    }

    /// Begin a timestamp span. Returns `Some(slot)` on success or `None` when at capacity.
    pub fn begin(&mut self, encoder: &mut wgpu::CommandEncoder, label: &'static str) -> Option<u32> {
        let idx = self.next_slot;
        if idx < self.capacity {
            encoder.write_timestamp(&self.set, idx * 2);
            if self.frame_labels.len() <= idx as usize {
                self.frame_labels.push(label);
            } else {
                self.frame_labels[idx as usize] = label;
            }
            self.next_slot += 1;
            Some(idx)
        } else {
            None
        }
    }

    /// End a timestamp span. Pass the `Option<u32>` returned by `begin()`.
    pub fn end(&self, encoder: &mut wgpu::CommandEncoder, idx: Option<u32>) {
        if let Some(idx) = idx {
            if idx < self.capacity {
                encoder.write_timestamp(&self.set, idx * 2 + 1);
            }
        }
    }

    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let count = self.next_slot;
        if count > 0 {
            encoder.resolve_query_set(
                &self.set,
                0..(count * 2),
                &self.resolve_buf,
                0,
            );
            self.frame_labels.truncate(count as usize);
            if let Some(slot) = self.slot_busy.iter().position(|busy| !busy) {
                encoder.copy_buffer_to_buffer(
                    &self.resolve_buf,
                    0,
                    &self.staging_bufs[slot],
                    0,
                    (count * 2 * 8) as u64,
                );
                self.frame_sample = Some((slot, self.frame_labels.clone()));
            } else {
                // All readback slots are still in flight on the GPU. Skipping this
                // sample keeps the CPU non-blocking; diagnostics simply show the
                // last harvested frame until a slot frees up.
                self.frame_sample = None;
            }
        } else {
            self.frame_sample = None;
        }
        self.frame_labels.clear();
        self.next_slot = 0;
    }

    /// Kick asynchronous readback for the just-submitted frame and harvest any
    /// completed samples. Never blocks waiting for the GPU.
    pub fn collect(&mut self, device: &wgpu::Device) {
        if let Some((slot, labels)) = self.frame_sample.take() {
            let slice = self.staging_bufs[slot].slice(..);
            let (tx, rx) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            self.slot_busy[slot] = true;
            self.pending.push_back(PendingTimestamps { slot, labels, rx });
        }

        // Non-blocking poll drives completed map callbacks without waiting on
        // the GPU submission or the presentation queue.
        let _ = device.poll(wgpu::PollType::Poll);

        let mut i = 0;
        while i < self.pending.len() {
            let ready = match self.pending.get(i).map(|p| p.rx.try_recv()) {
                Some(Ok(result)) => Some(Some(result)),
                Some(Err(mpsc::TryRecvError::Disconnected)) => Some(None),
                Some(Err(mpsc::TryRecvError::Empty)) => None,
                None => break,
            };
            let Some(result) = ready else {
                i += 1;
                continue;
            };
            let Some(sample) = self.pending.remove(i) else {
                break;
            };
            let slot = sample.slot;
            if matches!(result, Some(Ok(()))) {
                let slice = self.staging_bufs[slot].slice(..);
                if let Ok(view) = slice.get_mapped_range() {
                    let timestamps: &[u64] = bytemuck::cast_slice(&view);
                    let active_count = (sample.labels.len() * 2).min(timestamps.len());
                    self.last_timestamps = timestamps[..active_count].to_vec();
                    self.labels = sample.labels;
                    drop(view);
                }
                self.staging_bufs[slot].unmap();
            }
            self.slot_busy[slot] = false;
        }
    }
}

/// CPU-side timing span — collects per-frame durations.
#[derive(Default)]
pub struct CpuSpanCollector {
    spans: Vec<(&'static str, f64)>, // (name, duration_ms)
    frame_start: Option<Instant>,
}

impl CpuSpanCollector {
    pub fn begin_frame(&mut self) {
        self.frame_start = Some(Instant::now());
        self.spans.clear();
    }

    pub fn measure<T>(&mut self, label: &'static str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = f();
        let dur_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.spans.push((label, dur_ms));
        result
    }

    pub fn record(&mut self, label: &'static str, duration_ms: f64) {
        self.spans.push((label, duration_ms));
    }

    pub fn spans(&self) -> &[(&'static str, f64)] {
        &self.spans
    }

    pub fn total_ms(&self) -> f64 {
        self.frame_start
            .map(|s| s.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_span_measures_duration() {
        let mut collector = CpuSpanCollector::default();
        collector.begin_frame();
        let result = collector.measure("test_op", || 42);
        assert_eq!(result, 42);
        assert!(collector.total_ms() >= 0.0);
    }

    #[test]
    fn cpu_span_multiple_measures() {
        let mut collector = CpuSpanCollector::default();
        collector.begin_frame();
        collector.measure("op1", || std::thread::sleep(std::time::Duration::from_millis(1)));
        collector.measure("op2", || std::thread::sleep(std::time::Duration::from_millis(1)));
        assert!(collector.spans().len() == 2);
    }
}
