use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SAMPLE_RATE: u32 = 16_000;
const MAX_SECONDS: usize = 60;
const VOICE_ACTIVITY_THRESHOLD: f32 = 0.035;
const LEVEL_HISTORY: usize = 6;
const WARMUP_DURATION: Duration = Duration::from_millis(350);
const CALIBRATION_DURATION: Duration = Duration::from_millis(450);
const NO_SPEECH_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_UTTERANCE: Duration = Duration::from_secs(20);
static NEXT_RECORDING: AtomicU64 = AtomicU64::new(0);
static LOG_LOCK: Mutex<()> = Mutex::new(());
static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureDevice {
    pub id: String,
    pub label: String,
    pub is_default: bool,
}

pub struct VoiceCapture {
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<i16>>>,
    levels: Arc<Mutex<Vec<f32>>>,
    error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<Result<(), String>>>,
    pipewire_child: Option<Child>,
}

impl VoiceCapture {
    pub fn start() -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(Mutex::new(Vec::<i16>::with_capacity(
            SAMPLE_RATE as usize * 8,
        )));
        let levels = Arc::new(Mutex::new(Vec::<f32>::with_capacity(LEVEL_HISTORY + 2)));
        let error = Arc::new(Mutex::new(None::<String>));
        let selected_device = selected_capture_device_id();
        let devices = list_capture_devices();
        let target = resolve_capture_target(selected_device.as_deref(), &devices);
        if cfg!(target_os = "linux")
            && let Some(pw_record) = find_command("pw-record")
        {
            log_debug(format!(
                "capture_start backend=pipewire source={} target={:?} binary={}",
                selected_device.as_deref().unwrap_or("system-default"),
                target,
                pw_record.display()
            ));
            let mut command = Command::new(&pw_record);
            command.args([
                "--raw",
                "--rate",
                "16000",
                "--channels",
                "1",
                "--format",
                "s16",
                "--media-category",
                "Capture",
                "--media-role",
                "Communication",
            ]);
            if let Some(target) = &target {
                command.args(["--target", target]);
            }
            command.arg("-");
            let mut child = command
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|error| {
                    log_event(format!(
                        "capture_start_failed backend=pipewire binary={} error={error}",
                        pw_record.display()
                    ));
                    "Could not start PipeWire microphone capture.".to_owned()
                })?;
            let stdout = child.stdout.take().ok_or_else(|| {
                log_event("capture_start_failed backend=pipewire error=no stdout pipe");
                "Could not read PipeWire microphone input.".to_owned()
            })?;
            let thread_samples = Arc::clone(&samples);
            let thread_levels = Arc::clone(&levels);
            let thread_stop = Arc::clone(&stop);
            let thread_error = Arc::clone(&error);
            let worker = thread::Builder::new()
                .name("pern-pipewire-microphone".to_owned())
                .spawn(move || {
                    pipewire_capture_thread(
                        stdout,
                        thread_stop,
                        thread_samples,
                        thread_levels,
                        thread_error,
                    )
                })
                .map_err(|error| {
                    log_event(format!(
                        "capture_start_failed backend=pipewire stage=capture_thread error={error}"
                    ));
                    "Could not start microphone capture.".to_owned()
                })?;
            return Ok(Self {
                stop,
                samples,
                levels,
                error,
                worker: Some(worker),
                pipewire_child: Some(child),
            });
        }
        log_debug("capture_start backend=cpal reason=pipewire_unavailable");
        let preferred_cpal = selected_device.as_deref().and_then(|id| {
            devices
                .iter()
                .find(|device| device.id == id)
                .map(|device| (device.id.clone(), device.label.clone()))
        });
        let thread_stop = Arc::clone(&stop);
        let thread_samples = Arc::clone(&samples);
        let thread_levels = Arc::clone(&levels);
        let thread_error = Arc::clone(&error);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let worker = thread::Builder::new()
            .name("pern-microphone".to_owned())
            .spawn(move || {
                capture_thread(
                    thread_stop,
                    thread_samples,
                    thread_levels,
                    ready_tx,
                    preferred_cpal,
                    thread_error,
                )
            })
            .map_err(|error| {
                log_event(format!(
                    "capture_start_failed backend=cpal stage=capture_thread error={error}"
                ));
                "Could not start microphone capture.".to_owned()
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => {
                log_debug("capture_started backend=cpal");
                Ok(Self {
                    stop,
                    samples,
                    levels,
                    error,
                    worker: Some(worker),
                    pipewire_child: None,
                })
            }
            Ok(Err(error)) => {
                log_event(format!("capture_start_failed backend=cpal error={error}"));
                let _ = worker.join();
                Err(error)
            }
            Err(error) => {
                log_event(format!(
                    "capture_start_failed backend=cpal stage=ready_channel error={error}"
                ));
                let _ = worker.join();
                Err("Could not initialize microphone capture.".to_owned())
            }
        }
    }

    pub fn wait_for_utterance(&self, cancel: &AtomicBool) -> Result<Option<Vec<i16>>, String> {
        let started = Instant::now();
        while started.elapsed() < WARMUP_DURATION {
            if cancel.load(Ordering::SeqCst) || self.stop.load(Ordering::SeqCst) {
                return Ok(None);
            }
            if let Some(error) = self.take_error()? {
                return Err(error);
            }
            thread::sleep(Duration::from_millis(50));
        }

        // Discard startup pop/transient audio and learn the room noise floor before
        // deciding whether the user is speaking. A fixed threshold makes a loud
        // microphone's ambient hiss look like continuous speech.
        if let Ok(mut samples) = self.samples.lock() {
            samples.clear();
        }
        if let Ok(mut levels) = self.levels.lock() {
            levels.clear();
        }
        let calibration_end = Instant::now() + CALIBRATION_DURATION;
        while Instant::now() < calibration_end {
            if cancel.load(Ordering::SeqCst) || self.stop.load(Ordering::SeqCst) {
                return Ok(None);
            }
            if let Some(error) = self.take_error()? {
                return Err(error);
            }
            thread::sleep(Duration::from_millis(50));
        }
        let calibration_levels = self
            .levels
            .lock()
            .map(|levels| levels.iter().copied().collect::<Vec<_>>())
            .unwrap_or_default();
        let noise_floor = median_level(&calibration_levels);
        let threshold = speech_threshold(noise_floor);
        if let Ok(mut samples) = self.samples.lock() {
            samples.clear();
        }
        if let Ok(mut levels) = self.levels.lock() {
            levels.clear();
        }
        log_debug(format!(
            "capture_calibrated noise_floor={noise_floor:.3} threshold={threshold:.3}"
        ));

        let speech_started = Instant::now();
        let mut heard_speech = false;
        let mut last_voice = speech_started;
        let mut utterance_started = speech_started;
        let mut peak = 0.0f32;
        loop {
            if cancel.load(Ordering::SeqCst) || self.stop.load(Ordering::SeqCst) {
                return Ok(None);
            }
            if let Some(error) = self.take_error()? {
                return Err(error);
            }
            let recent_levels = self
                .levels
                .lock()
                .map(|levels| levels.iter().copied().collect::<Vec<_>>())
                .unwrap_or_default();
            let current_peak = recent_levels.iter().copied().fold(0.0f32, f32::max);
            peak = peak.max(current_peak);
            let current_level = recent_levels.last().copied().unwrap_or(0.0);
            if !heard_speech && has_sustained_voice(&recent_levels, threshold) {
                if let Ok(mut samples) = self.samples.lock() {
                    let pre_roll = SAMPLE_RATE as usize / 2;
                    if samples.len() > pre_roll {
                        let excess = samples.len() - pre_roll;
                        samples.drain(..excess);
                    }
                }
                log_debug(format!(
                    "speech_start level={current_peak:.3} threshold={threshold:.3}"
                ));
                heard_speech = true;
                last_voice = Instant::now();
                utterance_started = last_voice;
            } else if heard_speech && current_level >= threshold {
                last_voice = Instant::now();
            }
            if heard_speech && last_voice.elapsed() >= Duration::from_millis(900) {
                let result = self
                    .samples
                    .lock()
                    .ok()
                    .map(|mut samples| std::mem::take(&mut *samples));
                log_debug(format!(
                    "speech_end samples={}",
                    result.as_ref().map_or(0, Vec::len)
                ));
                return Ok(result);
            }
            if heard_speech && utterance_started.elapsed() >= MAX_UTTERANCE {
                let result = self
                    .samples
                    .lock()
                    .ok()
                    .map(|mut samples| std::mem::take(&mut *samples));
                log_debug(format!(
                    "speech_end reason=max_utterance samples={}",
                    result.as_ref().map_or(0, Vec::len)
                ));
                return Ok(result);
            }
            if !heard_speech && speech_started.elapsed() >= NO_SPEECH_TIMEOUT {
                log_debug(format!(
                    "speech_timeout max_level={peak:.3} threshold={threshold:.3}"
                ));
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(60));
        }
    }

    fn take_error(&self) -> Result<Option<String>, String> {
        let error = self.error.lock().ok().and_then(|mut error| error.take());
        match error {
            Some(error) => Err(error),
            None => Ok(None),
        }
    }
}

impl Drop for VoiceCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            if let Some(child) = self.pipewire_child.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
            let _ = worker.join();
        }
    }
}

fn set_capture_error(slot: &Arc<Mutex<Option<String>>>, message: String) {
    if let Ok(mut error) = slot.lock() {
        if error.is_none() {
            *error = Some(message);
        }
    }
}

fn pipewire_capture_thread(
    mut stdout: impl Read,
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<i16>>>,
    levels: Arc<Mutex<Vec<f32>>>,
    error_slot: Arc<Mutex<Option<String>>>,
) -> Result<(), String> {
    let max_samples = SAMPLE_RATE as usize * MAX_SECONDS;
    let mut bytes = [0u8; 3200];
    let mut last_level_log = Instant::now();
    while !stop.load(Ordering::SeqCst) {
        let count = match stdout.read(&mut bytes) {
            Ok(count) => count,
            Err(_error) if stop.load(Ordering::SeqCst) => return Ok(()),
            Err(error) => {
                log_event(format!(
                    "capture_read_failed backend=pipewire error={error}"
                ));
                let message = format!("PipeWire microphone read failed: {error}");
                set_capture_error(&error_slot, message.clone());
                return Err(message);
            }
        };
        if count == 0 {
            if stop.load(Ordering::SeqCst) {
                return Ok(());
            }
            log_event("capture_stream_closed backend=pipewire");
            let message =
                "PipeWire microphone stream closed. Check the selected microphone.".to_owned();
            set_capture_error(&error_slot, message.clone());
            return Err(message);
        }
        let usable = count & !1;
        let frame = bytes[..usable]
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect::<Vec<_>>();
        if frame.is_empty() {
            continue;
        }
        let sum_sq = frame
            .iter()
            .map(|sample| {
                let sample = *sample as f64 / i16::MAX as f64;
                sample * sample
            })
            .sum::<f64>();
        let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
        if let Ok(mut levels) = levels.lock() {
            levels.push(rms);
            if levels.len() > LEVEL_HISTORY {
                levels.remove(0);
            }
        }
        if last_level_log.elapsed() >= Duration::from_secs(2) {
            log_debug(format!("audio_level rms={rms:.5}"));
            last_level_log = Instant::now();
        }
        if let Ok(mut output) = samples.lock() {
            output.extend(frame);
            if output.len() > max_samples {
                let excess = output.len() - max_samples;
                output.drain(..excess);
            }
        }
    }
    Ok(())
}

fn capture_thread(
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<i16>>>,
    levels: Arc<Mutex<Vec<f32>>>,
    ready_tx: std::sync::mpsc::Sender<Result<(), String>>,
    preferred_device: Option<(String, String)>,
    capture_error: Arc<Mutex<Option<String>>>,
) -> Result<(), String> {
    let host = cpal::default_host();
    let matching_device = preferred_device.as_ref().and_then(|(id, label)| {
        let devices = host.input_devices().ok()?;
        devices.into_iter().find(|device| {
            device.name().ok().is_some_and(|name| {
                name.eq_ignore_ascii_case(id)
                    || name.eq_ignore_ascii_case(label)
                    || name
                        .to_ascii_lowercase()
                        .contains(&label.to_ascii_lowercase())
            })
        })
    });
    let device = matching_device
        .or_else(|| host.default_input_device())
        .ok_or_else(|| "No microphone input device was found.".to_owned());
    let device = match device {
        Ok(device) => {
            log_debug(format!(
                "capture_device backend=cpal name={}",
                device
                    .name()
                    .unwrap_or_else(|error| format!("<unknown: {error}>"))
            ));
            device
        }
        Err(error) => {
            log_event(format!("capture_config_failed backend=cpal error={error}"));
            let _ = ready_tx.send(Err(error.clone()));
            return Err(error);
        }
    };
    let config = match device.default_input_config() {
        Ok(config) => config,
        Err(error) => {
            log_event(format!("capture_config_failed backend=cpal error={error}"));
            let error = format!("Could not read microphone configuration: {error}");
            let _ = ready_tx.send(Err(error.clone()));
            return Err(error);
        }
    };
    let sample_format = config.sample_format();
    let stream_config: cpal::StreamConfig = config.into();
    let max_samples = SAMPLE_RATE as usize * MAX_SECONDS;
    let error_slot = Arc::clone(&capture_error);
    let error_callback = move |error: cpal::StreamError| {
        log_event(format!("capture_stream_error backend=cpal error={error}"));
        set_capture_error(&error_slot, format!("Microphone stream error: {error}"));
        eprintln!("Pern microphone stream: {error}");
    };
    macro_rules! build_stream {
        ($sample:ty, $convert:expr) => {{
            let mut resampler =
                Resampler::new(stream_config.sample_rate.0, stream_config.channels as usize);
            let samples = Arc::clone(&samples);
            let levels = Arc::clone(&levels);
            device.build_input_stream(
                &stream_config,
                move |data: &[$sample], _| {
                    let channels = stream_config.channels.max(1) as usize;
                    let mut mono = Vec::with_capacity(data.len() / channels);
                    let mut sum_sq = 0.0f64;
                    for frame in data.chunks_exact(channels) {
                        let value =
                            frame.iter().copied().map($convert).sum::<f32>() / channels as f32;
                        sum_sq += (value as f64) * (value as f64);
                        mono.push(value);
                    }
                    if mono.is_empty() {
                        return;
                    }
                    if let Ok(mut levels) = levels.lock() {
                        let rms = (sum_sq / mono.len() as f64).sqrt() as f32;
                        levels.push(rms);
                        if levels.len() > LEVEL_HISTORY {
                            levels.remove(0);
                        }
                    }
                    if let Ok(mut output) = samples.lock() {
                        resampler.process(&mono, &mut output, max_samples);
                    }
                },
                error_callback,
                None,
            )
        }};
    }
    let built = match sample_format {
        cpal::SampleFormat::F32 => build_stream!(f32, |sample: f32| sample),
        cpal::SampleFormat::I16 => {
            build_stream!(i16, |sample: i16| sample as f32 / i16::MAX as f32)
        }
        cpal::SampleFormat::U16 => {
            build_stream!(u16, |sample: u16| (sample as f32 - 32768.0) / 32768.0)
        }
        format => {
            log_event(format!(
                "capture_config_failed backend=cpal error=unsupported sample format {format:?}"
            ));
            let error = format!("Unsupported microphone sample format: {format:?}");
            let _ = ready_tx.send(Err(error.clone()));
            return Err(error);
        }
    };
    let input = match built {
        Ok(input) => input,
        Err(error) => {
            log_event(format!("capture_open_failed backend=cpal error={error}"));
            let error = format!("Could not open microphone stream: {error}");
            let _ = ready_tx.send(Err(error.clone()));
            return Err(error);
        }
    };
    if let Err(error) = input.play() {
        log_event(format!("capture_play_failed backend=cpal error={error}"));
        let error = format!("Could not start microphone recording: {error}");
        let _ = ready_tx.send(Err(error.clone()));
        return Err(error);
    }
    let stream = input;
    let _ = ready_tx.send(Ok(()));
    while !stop.load(Ordering::SeqCst) {
        if samples
            .lock()
            .is_ok_and(|samples| samples.len() >= max_samples)
        {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    drop(stream);
    Ok(())
}

struct Resampler {
    ratio: f64,
    phase: f64,
    previous: f32,
}

impl Resampler {
    fn new(input_rate: u32, _channels: usize) -> Self {
        Self {
            ratio: input_rate.max(1) as f64 / SAMPLE_RATE as f64,
            phase: 0.0,
            previous: 0.0,
        }
    }

    fn process(&mut self, input: &[f32], output: &mut Vec<i16>, max_samples: usize) {
        for sample in input {
            while self.phase < 1.0 && output.len() < max_samples {
                let interpolated = self.previous + (*sample - self.previous) * self.phase as f32;
                output.push((interpolated.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
                self.phase += self.ratio;
            }
            self.phase -= 1.0;
            self.previous = *sample;
            if output.len() >= max_samples {
                break;
            }
        }
    }
}

fn microphone_settings_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("pern")
        .join("microphone.json")
}

pub fn selected_capture_device_id() -> Option<String> {
    let text = fs::read_to_string(microphone_settings_path()).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value
        .get("device")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

pub fn save_selected_capture_device(device: Option<&str>) -> Result<(), String> {
    let path = microphone_settings_path();
    let device = device.map(str::trim).filter(|id| !id.is_empty());
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            log_event(format!(
                "microphone_settings_save_failed stage=create_dir directory={} error={error}",
                parent.display()
            ));
            "Could not save the microphone choice.".to_owned()
        })?;
    }
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, json!({ "device": device }).to_string()).map_err(|error| {
        log_event(format!(
            "microphone_settings_save_failed stage=write temporary={} error={error}",
            temporary.display()
        ));
        "Could not save the microphone choice.".to_owned()
    })?;
    fs::rename(&temporary, &path).map_err(|error| {
        log_event(format!(
            "microphone_settings_save_failed stage=rename target={} error={error}",
            path.display()
        ));
        "Could not save the microphone choice.".to_owned()
    })?;
    log_debug(format!(
        "microphone_selected device={}",
        device.unwrap_or("system-default")
    ));
    Ok(())
}

fn default_pipewire_source() -> Option<String> {
    let output = Command::new("pactl")
        .args(["get-default-source"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let name = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!name.is_empty()).then_some(name)
}

pub fn list_capture_devices() -> Vec<CaptureDevice> {
    let Ok(output) = Command::new("pw-dump").output() else {
        log_debug("capture_devices_unavailable reason=pw-dump-missing");
        return Vec::new();
    };
    if !output.status.success() {
        log_debug(format!(
            "capture_devices_unavailable reason=pw-dump-failed status={}",
            output.status
        ));
        return Vec::new();
    }
    let Ok(dump) = serde_json::from_slice::<Value>(&output.stdout) else {
        log_debug("capture_devices_unavailable reason=pw-dump-invalid-json");
        return Vec::new();
    };
    let default_source = default_pipewire_source();
    let devices = parse_capture_devices(&dump, default_source.as_deref());
    log_debug(format!(
        "capture_devices count={} default={:?}",
        devices.len(),
        default_source
    ));
    devices
}

fn parse_capture_devices(dump: &Value, default_source: Option<&str>) -> Vec<CaptureDevice> {
    let Some(nodes) = dump.as_array() else {
        return Vec::new();
    };
    let mut raw = Vec::<(String, String, String, bool)>::new();
    for node in nodes {
        if node.get("type").and_then(Value::as_str) != Some("PipeWire:Interface:Node") {
            continue;
        }
        let Some(props) = node.pointer("/info/props") else {
            continue;
        };
        let media_class = props
            .get("media.class")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !matches!(media_class, "Audio/Source" | "Audio/Source/Virtual") {
            continue;
        }
        let id = props
            .get("node.name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim();
        if id.is_empty() || id.ends_with(".monitor") || id.contains("v4l2") {
            continue;
        }
        if raw.iter().any(|(existing, _, _, _)| existing == id) {
            continue;
        }
        let description = props
            .get("node.description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        let nick = props
            .get("node.nick")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        let label = if !nick.is_empty() {
            nick
        } else if !description.is_empty() {
            description.clone()
        } else {
            id.to_owned()
        };
        let is_default = default_source.is_some_and(|default| default == id);
        raw.push((id.to_owned(), label, description, is_default));
    }
    let mut label_counts = HashMap::<String, usize>::new();
    for (_, label, _, _) in &raw {
        *label_counts.entry(label.clone()).or_default() += 1;
    }
    raw.into_iter()
        .map(|(id, mut label, description, is_default)| {
            if label_counts.get(&label).copied().unwrap_or(0) > 1
                && !description.is_empty()
                && description != label
            {
                label = description;
            }
            CaptureDevice {
                id,
                label,
                is_default,
            }
        })
        .collect()
}

fn resolve_capture_target(selected: Option<&str>, devices: &[CaptureDevice]) -> Option<String> {
    let selected = selected.map(str::trim).filter(|id| !id.is_empty());
    match selected {
        Some(id) if devices.iter().any(|device| device.id == id) => Some(id.to_owned()),
        Some(id) => {
            if !devices.is_empty() {
                log_event(format!(
                    "capture_device_missing selected={id} fallback=system-default"
                ));
            }
            devices
                .iter()
                .find(|device| device.is_default)
                .map(|device| device.id.clone())
        }
        None => devices
            .iter()
            .find(|device| device.is_default)
            .map(|device| device.id.clone()),
    }
}

fn median_level(levels: &[f32]) -> f32 {
    if levels.is_empty() {
        return 0.0;
    }
    let mut sorted = levels.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    sorted[sorted.len() / 2]
}

fn speech_threshold(noise_floor: f32) -> f32 {
    (noise_floor * 2.2).max(VOICE_ACTIVITY_THRESHOLD).min(0.4)
}

fn log_path() -> &'static PathBuf {
    LOG_PATH.get_or_init(|| {
        let data_dir = dirs::data_local_dir().unwrap_or_else(std::env::temp_dir);
        data_dir.join("pern").join("voice.log")
    })
}

fn log_timestamp() -> String {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}.{:03}", duration.as_secs(), duration.subsec_millis())
}

/// Resets the log file for a new application run instead of appending to the
/// previous run's file.
pub fn init_run_log() {
    let path = log_path();
    let _guard = LOG_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(parent) = path.parent()
        && let Err(error) = fs::create_dir_all(parent)
    {
        eprintln!(
            "Pern could not create log directory {}: {error}",
            parent.display()
        );
        return;
    }
    let executable = std::env::current_exe()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|error| format!("<unknown: {error}>"));
    let header = format!(
        "{} run_start pid={} version={} executable={}\n",
        log_timestamp(),
        std::process::id(),
        env!("CARGO_PKG_VERSION"),
        executable
    );
    if let Err(error) = fs::write(path, header) {
        eprintln!("Pern could not reset log file {}: {error}", path.display());
    }
}

pub fn log_debug(event: impl AsRef<str>) {
    static VERBOSE: OnceLock<bool> = OnceLock::new();
    if *VERBOSE.get_or_init(|| {
        std::env::var_os("PERN_VERBOSE_LOG")
            .is_some_and(|value| !matches!(value.to_string_lossy().as_ref(), "" | "0" | "false"))
    }) {
        log_event(event);
    }
}

pub fn log_event(event: impl AsRef<str>) {
    let path = log_path();
    if let Some(parent) = path.parent()
        && let Err(error) = fs::create_dir_all(parent)
    {
        eprintln!(
            "Pern could not create log directory {}: {error}",
            parent.display()
        );
        return;
    }
    let event = event.as_ref().replace(['\n', '\r'], " ");
    let line = format!("{} {event}\n", log_timestamp());
    let _guard = LOG_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let write_result = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut log| log.write_all(line.as_bytes()));
    if let Err(error) = write_result {
        eprintln!(
            "Pern could not write log {}: {error}; event={event}",
            path.display()
        );
    }
}

pub fn transcribe(samples: &[i16]) -> Result<String, String> {
    log_debug(format!("transcription_start samples={}", samples.len()));
    if samples.len() < SAMPLE_RATE as usize / 5 {
        log_event(format!(
            "transcription_failed stage=sample_too_short samples={} minimum={}",
            samples.len(),
            SAMPLE_RATE as usize / 5
        ));
        return Err("No speech was detected. Try speaking a little longer.".to_owned());
    }
    if let Some(result) = transcribe_with_t3_parakeet(samples) {
        match result {
            Ok(text) => {
                log_debug(format!(
                    "transcription_succeeded engine=t3_parakeet characters={}",
                    text.chars().count()
                ));
                return Ok(text);
            }
            Err(error) => log_event(format!(
                "transcription_failed stage=t3_parakeet error={error} fallback=whisper"
            )),
        }
    }
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let data_dir = dirs::data_local_dir().unwrap_or_else(|| home.join(".local/share"));
    let whisper_dir = data_dir.join("anarc/whisper");
    let configured_cli = std::env::var_os("PERN_WHISPER_CLI").map(PathBuf::from);
    let searched_cli = [
        configured_cli.clone(),
        find_command("whisper-cli"),
        Some(whisper_dir.join("whisper-cli")),
        Some(home.join(".local/bin/whisper-cli")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    let cli = configured_cli
        .filter(|path| path.is_file())
        .or_else(|| find_command("whisper-cli"))
        .or_else(|| {
            whisper_dir
                .join("whisper-cli")
                .is_file()
                .then(|| whisper_dir.join("whisper-cli"))
        })
        .or_else(|| {
            let candidate = home.join(".local/bin/whisper-cli");
            candidate.is_file().then_some(candidate)
        })
        .ok_or_else(|| {
            let searched = searched_cli
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            log_event(format!(
                "transcription_failed stage=whisper_cli_not_found searched=[{searched}]"
            ));
            "Voice input is not installed yet.".to_owned()
        })?;
    let configured_model = std::env::var_os("PERN_WHISPER_MODEL").map(PathBuf::from);
    let searched_model = [
        configured_model.clone(),
        Some(whisper_dir.join("ggml-tiny.en.bin")),
        Some(home.join(".local/share/voxtype/models/ggml-tiny.en.bin")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    let model = configured_model
        .filter(|path| path.is_file())
        .or_else(|| {
            let candidate = whisper_dir.join("ggml-tiny.en.bin");
            candidate.is_file().then_some(candidate)
        })
        .or_else(|| {
            let candidate = home.join(".local/share/voxtype/models/ggml-tiny.en.bin");
            candidate.is_file().then_some(candidate)
        })
        .ok_or_else(|| {
            let searched = searched_model
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            log_event(format!(
                "transcription_failed stage=model_not_found searched=[{searched}]"
            ));
            "The local voice model is missing.".to_owned()
        })?;
    log_debug(format!(
        "transcription_tools cli={} model={}",
        cli.display(),
        model.display()
    ));
    let path = write_temporary_wav(samples).inspect_err(|error| {
        log_event(format!(
            "transcription_failed stage=prepare_wav error={error}"
        ));
    })?;
    let result = Command::new(&cli)
        .args(["--model", model.to_string_lossy().as_ref(), "-np", "-nt"])
        .arg(&path)
        .output()
        .map_err(|error| {
            log_event(format!(
                "transcription_failed stage=spawn cli={} error={error}",
                cli.display()
            ));
            format!("Could not start local speech recognition: {error}")
        });
    let _ = std::fs::remove_file(&path);
    let result = result?;
    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr).trim().to_owned();
        log_event(format!(
            "transcription_failed stage=whisper_exit status={} stderr={stderr}",
            result.status
        ));
        return Err(stderr);
    }
    let text = String::from_utf8_lossy(&result.stdout).trim().to_owned();
    let marker = text.trim().to_ascii_lowercase();
    if text.is_empty()
        || matches!(marker.as_str(), "[blank_audio]" | "[silence]")
        || is_non_speech_marker(&text)
    {
        log_event(format!("transcription_non_speech output={text}"));
        Err("No speech was detected. Try speaking a little longer.".to_owned())
    } else {
        log_debug(format!(
            "transcription_text={}",
            text.replace(['\n', '\r'], " ")
        ));
        Ok(text)
    }
}

fn transcribe_with_t3_parakeet(samples: &[i16]) -> Option<Result<String, String>> {
    let home = dirs::home_dir()?;
    let node = find_command("node")?;
    let model_directory = home.join(".t3/userdata/speech/models");
    let model = fs::read_dir(&model_directory)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.extension()
                .is_some_and(|extension| extension == "gguf")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("parakeet-unified-en-0.6b"))
        })?;
    let runtime_directory = home.join(".t3/runtime/versions");
    let mut runtimes = fs::read_dir(runtime_directory)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter_map(|runtime| {
            let module = runtime.join("node_modules/transcribe-cpp/dist/index.js");
            module.is_file().then_some(module)
        })
        .collect::<Vec<_>>();
    runtimes.sort_by_key(|path| {
        fs::metadata(path)
            .and_then(|metadata| metadata.modified())
            .ok()
    });
    let module = runtimes.pop()?;
    let runner = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/t3_transcribe.mjs");
    if !runner.is_file() {
        return Some(Err(format!(
            "T3 transcription runner is missing: {}",
            runner.display()
        )));
    }
    let wav = match write_temporary_wav(samples) {
        Ok(path) => path,
        Err(error) => return Some(Err(error)),
    };
    log_debug(format!(
        "transcription_engine_start engine=t3_parakeet model={} runtime={}",
        model.display(),
        module.display()
    ));
    let output = Command::new(&node)
        .arg(&runner)
        .arg(&module)
        .arg(&model)
        .arg(&wav)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&wav);
    let result = match output {
        Err(error) => Err(format!(
            "cannot run T3's speech engine with {}: {error}",
            node.display()
        )),
        Ok(output) if !output.status.success() => {
            let stderr = String::from_utf8_lossy(&output.stderr)
                .trim()
                .chars()
                .take(1200)
                .collect::<String>();
            Err(format!("T3 Parakeet exited {}: {stderr}", output.status))
        }
        Ok(output) => match serde_json::from_slice::<Value>(&output.stdout) {
            Ok(response) => response
                .get("text")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| {
                    !text.is_empty()
                        && !is_non_speech_marker(text)
                        && !matches!(
                            text.to_ascii_lowercase().as_str(),
                            "[blank_audio]" | "[silence]"
                        )
                })
                .map(str::to_owned)
                .ok_or_else(|| "T3 Parakeet returned no speech text".to_owned()),
            Err(error) => Err(format!("T3 Parakeet returned invalid JSON: {error}")),
        },
    };
    Some(result)
}

fn find_command(command: &str) -> Option<PathBuf> {
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| {
            std::env::split_paths(&path)
                .map(|directory| directory.join(command))
                .collect::<Vec<_>>()
        })
        .find(|path| path.is_file())
}

fn has_sustained_voice(levels: &[f32], threshold: f32) -> bool {
    levels
        .iter()
        .rev()
        .take(4)
        .filter(|&&level| level >= threshold)
        .count()
        >= 2
}

fn is_non_speech_marker(text: &str) -> bool {
    let text = text.trim().to_ascii_lowercase();
    (text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('(') && text.ends_with(')'))
        || (text.starts_with('<') && text.ends_with('>'))
}

fn write_temporary_wav(samples: &[i16]) -> Result<PathBuf, String> {
    let sequence = NEXT_RECORDING.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("pern-voice-{}-{sequence}.wav", std::process::id()));
    let data_len = (samples.len() as u32).saturating_mul(2);
    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&36u32.saturating_add(data_len).to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&1u16.to_le_bytes());
    header[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    header[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_len.to_le_bytes());
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    bytes.extend_from_slice(&header);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(&path, bytes).map_err(|error| {
        log_event(format!(
            "transcription_failed stage=write_wav path={} error={error}",
            path.display()
        ));
        "Could not prepare voice input.".to_owned()
    })?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{
        CaptureDevice, Resampler, VOICE_ACTIVITY_THRESHOLD, has_sustained_voice,
        is_non_speech_marker, median_level, parse_capture_devices, resolve_capture_target,
        speech_threshold,
    };
    use serde_json::json;

    #[test]
    fn resamples_microphone_audio_to_16khz_mono() {
        let mut resampler = Resampler::new(48_000, 1);
        let mut output = Vec::new();
        resampler.process(&[0.0; 480], &mut output, 16_000);
        assert_eq!(output.len(), 160);
    }

    #[test]
    fn voice_activity_threshold_ignores_quiet_room_noise() {
        let quiet_room_rms = 127.0 / i16::MAX as f32;
        let normal_speech_rms = 2_000.0 / i16::MAX as f32;

        assert!(quiet_room_rms < VOICE_ACTIVITY_THRESHOLD);
        assert!(normal_speech_rms >= VOICE_ACTIVITY_THRESHOLD);
        assert!(!has_sustained_voice(
            &[0.02, 0.01, 0.012, 0.009],
            VOICE_ACTIVITY_THRESHOLD
        ));
        assert!(has_sustained_voice(
            &[0.01, 0.08, 0.09, 0.012],
            VOICE_ACTIVITY_THRESHOLD
        ));
    }

    #[test]
    fn adaptive_threshold_rises_above_room_hiss() {
        let noisy_floor = median_level(&[0.05, 0.06, 0.055, 0.065, 0.06, 0.058]);
        let threshold = speech_threshold(noisy_floor);
        assert!(threshold > noisy_floor * 2.0);
        assert!(threshold <= 0.4);
        assert!(!has_sustained_voice(&[0.06, 0.09, 0.08, 0.10], threshold));
        assert!(has_sustained_voice(&[0.35, 0.40, 0.09, 0.08], threshold));

        let quiet_threshold = speech_threshold(0.005);
        assert_eq!(quiet_threshold, VOICE_ACTIVITY_THRESHOLD);
    }

    #[test]
    fn microphone_devices_exclude_monitors_and_mark_default() {
        let dump = json!([
            {
                "id": 60,
                "type": "PipeWire:Interface:Node",
                "info": { "props": {
                    "media.class": "Audio/Source",
                    "node.name": "alsa_output.hdmi.monitor",
                    "node.nick": "HDMI Monitor",
                    "node.description": "Monitor of HDMI"
                }}
            },
            {
                "id": 61,
                "type": "PipeWire:Interface:Node",
                "info": { "props": {
                    "media.class": "Audio/Source",
                    "node.name": "alsa_input.mic2",
                    "node.nick": "Stereo Microphone",
                    "node.description": "Laptop Stereo Microphone"
                }}
            },
            {
                "id": 62,
                "type": "PipeWire:Interface:Node",
                "info": { "props": {
                    "media.class": "Audio/Source",
                    "node.name": "alsa_input.mic1",
                    "node.nick": "Digital Microphone",
                    "node.description": "Laptop Digital Microphone"
                }}
            }
        ]);
        let devices = parse_capture_devices(&dump, Some("alsa_input.mic1"));
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].label, "Stereo Microphone");
        assert_eq!(devices[1].label, "Digital Microphone");
        assert!(devices[1].is_default);
    }

    #[test]
    fn selected_microphone_resolves_or_falls_back_to_default() {
        let devices = vec![
            CaptureDevice {
                id: "mic2".into(),
                label: "Stereo Microphone".into(),
                is_default: false,
            },
            CaptureDevice {
                id: "mic1".into(),
                label: "Digital Microphone".into(),
                is_default: true,
            },
        ];
        assert_eq!(
            resolve_capture_target(Some("mic2"), &devices).as_deref(),
            Some("mic2")
        );
        assert_eq!(
            resolve_capture_target(None, &devices).as_deref(),
            Some("mic1")
        );
        assert_eq!(
            resolve_capture_target(Some("unplugged"), &devices).as_deref(),
            Some("mic1")
        );
    }

    #[test]
    fn ignores_whisper_music_and_crowd_hallucinations() {
        assert!(is_non_speech_marker("[MUSIC PLAYING]"));
        assert!(is_non_speech_marker("(crowd cheering)"));
        assert!(is_non_speech_marker("(audience applauding)"));
        assert!(is_non_speech_marker("(fire crackling)"));
        assert!(!is_non_speech_marker("open Discord"));
    }
}
