//! One local Superwhisper Cohere worker per track. The dictation service,
//! its processing mode and its transcript history are independent of meetings.

use std::fs::File;
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use gtk::glib;
use serde_json::{Value, json};

use crate::transcribe::{
    Abort, CANCELLED, Event, Events, Region, Segment, Speakers, WHISPER_RATE, data_dir, emit,
    sample_to_ms,
};

/// The local worker accepts 0.1 to 30 seconds of mono 16 kHz audio.
const MIN_CHUNK_SAMPLES: usize = WHISPER_RATE / 10;
const MAX_CHUNK_SAMPLES: usize = WHISPER_RATE * 30;
/// Search window around the target split point to find the quietest pause.
const SPLIT_SEARCH_SAMPLES: usize = WHISPER_RATE * 5;
const FRAME_SAMPLES: usize = WHISPER_RATE * 30 / 1000;
const WORKER_TIMEOUT: Duration = Duration::from_secs(120);
const MODEL: &str = "superwhisper/models/cohere-transcribe-03-2026-Q4_K_M.gguf";

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Write mono f32 samples (-1.0..=1.0) as a standard 16-bit PCM WAV file.
fn write_pcm16_wav(samples: &[f32], sample_rate: u32) -> Result<TempFileGuard, String> {
    // GLib creates the file exclusively with mode 0600. Keep the original
    // descriptor and guard the path even if encoding or flushing fails.
    let (fd, path) = glib::file_open_tmp(Some("omarchy-meeting-XXXXXX.wav"))
        .map_err(|e| format!("could not create temp wav: {e}"))?;
    let guard = TempFileGuard(path);
    let mut w = BufWriter::new(File::from(fd));
    let write_err = |e: std::io::Error| format!("could not write temp wav: {e}");
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;

    w.write_all(b"RIFF").map_err(write_err)?;
    w.write_all(&riff_size.to_le_bytes()).map_err(write_err)?;
    w.write_all(b"WAVE").map_err(write_err)?;
    w.write_all(b"fmt ").map_err(write_err)?;
    w.write_all(&16u32.to_le_bytes()).map_err(write_err)?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes()).map_err(write_err)?; // PCM format
    w.write_all(&1u16.to_le_bytes()).map_err(write_err)?; // mono
    w.write_all(&sample_rate.to_le_bytes()).map_err(write_err)?;
    w.write_all(&byte_rate.to_le_bytes()).map_err(write_err)?;
    w.write_all(&2u16.to_le_bytes()).map_err(write_err)?; // block align
    w.write_all(&16u16.to_le_bytes()).map_err(write_err)?; // bits per sample
    w.write_all(b"data").map_err(write_err)?;
    w.write_all(&data_bytes.to_le_bytes()).map_err(write_err)?;

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let pcm = (clamped * i16::MAX as f32).round() as i16;
        w.write_all(&pcm.to_le_bytes()).map_err(write_err)?;
    }
    w.flush().map_err(write_err)?;
    Ok(guard)
}

/// Split regions longer than `MAX_CHUNK_SAMPLES` at the quietest 30 ms frame
/// near the chunk boundary so long turns still get crisp timestamps.
pub(crate) fn split_region(track: &[f32], region: Region) -> Vec<Region> {
    let mut out = Vec::new();
    let mut start = region.start;
    let mut onset = region.onset;
    let end = region.end.min(track.len());

    while end.saturating_sub(start) > MAX_CHUNK_SAMPLES {
        let target = start + MAX_CHUNK_SAMPLES;
        let lo = target
            .saturating_sub(SPLIT_SEARCH_SAMPLES)
            .max(start + FRAME_SAMPLES);
        let hi = target.min(end.saturating_sub(MIN_CHUNK_SAMPLES));
        let mut best_pos = target.min(end);
        let mut best_energy = f32::INFINITY;
        let mut pos = lo;
        while pos + FRAME_SAMPLES <= hi {
            let energy: f32 = track[pos..pos + FRAME_SAMPLES].iter().map(|s| s * s).sum();
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + FRAME_SAMPLES / 2;
            }
            pos += FRAME_SAMPLES;
        }
        out.push(Region {
            start,
            onset: onset.max(start).min(best_pos),
            end: best_pos,
        });
        start = best_pos;
        onset = best_pos;
    }

    if end > start {
        out.push(Region {
            start,
            onset: onset.max(start).min(end),
            end,
        });
    }
    out
}

/// Cohere returns one text per request without word times. Cut at speaker
/// changes before the duration limit, so a long region can have many labels.
fn chunks_for(track: &[f32], regions: &[Region], speakers: &Speakers) -> Vec<Region> {
    let (Speakers::Side(_, turns) | Speakers::Turns(turns)) = speakers;
    let mut changes = turns
        .windows(2)
        .filter_map(|pair| {
            let (left, right) = (&pair[0], &pair[1]);
            if left.speaker == right.speaker || right.end_ms <= left.end_ms {
                return None;
            }
            let midpoint = (left.end_ms + right.start_ms) / 2;
            Some((
                midpoint as usize * WHISPER_RATE / 1000,
                right.start_ms as usize * WHISPER_RATE / 1000,
            ))
        })
        .peekable();
    let mut chunks = Vec::new();
    for mut region in regions.iter().copied() {
        while let Some(&(cut, next)) = changes.peek() {
            if cut >= region.end {
                break;
            }
            changes.next();
            if cut <= region.onset || next >= region.end {
                continue;
            }
            chunks.extend(split_region(track, Region { end: cut, ..region }));
            region.start = cut;
            region.onset = cut.max(next);
        }
        chunks.extend(split_region(track, region));
    }
    // A clip or a speaker change can leave a sub-100ms fragment.
    chunks.retain(|c| c.end - c.start >= MIN_CHUNK_SAMPLES);
    chunks
}

struct Worker {
    child: Child,
    io: UnixStream,
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Also runs on cancellation, malformed output and startup timeout.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(abort: &Abort) -> Result<Self, String> {
        let model = data_dir().join(MODEL);
        if !model.is_file() {
            return Err(format!(
                "Missing local Cohere model at {}. Run `superwhisper models download cohere-transcription`",
                model.display()
            ));
        }
        let bin = [
            PathBuf::from("/opt/superwhisper/bin/asr-worker"),
            data_dir().join("superwhisper/app/current/bin/asr-worker"),
            glib::home_dir().join(".local/share/superwhisper/app/current/bin/asr-worker"),
        ]
        .into_iter()
        .find(|path| path.is_file())
        .ok_or("Missing Superwhisper asr-worker. Install or update Superwhisper for Linux")?;

        let mut command = Command::new(&bin);
        command.arg(model).arg("cpu");
        let mut worker =
            Self::spawn(command).map_err(|e| format!("could not start {}: {e}", bin.display()))?;
        worker.wait_ready(abort)?;
        Ok(worker)
    }

    fn wait_ready(&mut self, abort: &Abort) -> Result<(), String> {
        let ready = self.reply(abort, WORKER_TIMEOUT)?;
        if ready["ready"] != true || ready["backend"] != "CPU" {
            return Err("Superwhisper did not start the local CPU backend".into());
        }
        Ok(())
    }

    fn spawn(mut command: Command) -> std::io::Result<Self> {
        // A private socket pair gives stdin/stdout deadlines without a reader
        // thread that could outlive a cancelled meeting.
        let (io, peer) = UnixStream::pair()?;
        io.set_read_timeout(Some(Duration::from_millis(100)))?;
        io.set_write_timeout(Some(Duration::from_secs(1)))?;
        let child = command
            .stdin(OwnedFd::from(peer.try_clone()?))
            .stdout(OwnedFd::from(peer))
            .stderr(Stdio::null())
            .spawn()?;
        Ok(Self { child, io })
    }

    fn reply(&mut self, abort: &Abort, timeout: Duration) -> Result<Value, String> {
        let deadline = Instant::now() + timeout;
        // Only one request is outstanding. Limit even a partial line from
        // a broken worker, and check cancellation between reads.
        let mut line = [0; 64 * 1024];
        let mut len = 0;
        loop {
            if abort.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            if Instant::now() >= deadline {
                return Err("timed out waiting for Superwhisper asr-worker".into());
            }
            match self.io.read(&mut line[len..]) {
                Ok(0) => return Err("Superwhisper asr-worker closed before replying".into()),
                Ok(n) => {
                    len += n;
                    if line[len - n..len].contains(&b'\n') {
                        break;
                    }
                    if len == line.len() {
                        return Err("oversized Superwhisper response".into());
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(format!("could not read Superwhisper response: {e}")),
            }
        }
        let reply: Value = serde_json::from_slice(&line[..len])
            .map_err(|e| format!("invalid Superwhisper response: {e}"))?;
        if !reply["error"].is_null() {
            return Err(format!(
                "Superwhisper asr-worker failed: {}",
                reply["error"]
            ));
        }
        Ok(reply)
    }

    fn transcribe(
        &mut self,
        id: usize,
        wav: &Path,
        language: &str,
        abort: &Abort,
    ) -> Result<(String, Option<String>), String> {
        let wav = std::path::absolute(wav).map_err(|e| e.to_string())?;
        let wav = wav.to_str().ok_or("temporary WAV path is not UTF-8")?;
        let request = json!({"id": id, "wav": wav, "language": language});
        self.io
            .write_all(format!("{request}\n").as_bytes())
            .map_err(|e| format!("could not send audio path to Superwhisper: {e}"))?;
        let reply = self.reply(abort, WORKER_TIMEOUT)?;
        if reply["id"] != id {
            return Err("unexpected Superwhisper response ID".into());
        }
        let text = reply["text"]
            .as_str()
            .ok_or("missing Superwhisper transcript")?;
        let language = reply["language"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "auto")
            .map(str::to_owned);
        Ok((text.trim().to_owned(), language))
    }
}

/// Reuse the loaded Cohere model across every chunk on this side.
pub(crate) fn side_pass(
    track: &[f32],
    regions: &[Region],
    speakers: &Speakers,
    language: &str,
    progress_range: (f64, f64),
    events: &Events,
    abort: &Abort,
) -> Result<(Vec<Segment>, Option<String>), String> {
    if abort.load(Ordering::Relaxed) {
        return Err(CANCELLED.into());
    }
    let chunks = chunks_for(track, regions, speakers);
    if chunks.is_empty() {
        emit(events, Event::Progress(progress_range.1));
        return Ok((Vec::new(), None));
    }
    let total_samples: usize = chunks
        .iter()
        .map(|r| r.end.saturating_sub(r.start))
        .sum::<usize>()
        .max(1);

    emit(
        events,
        Event::Stage("Transcribing locally with Superwhisper Cohere…".into()),
    );

    let mut worker = Worker::start(abort)?;
    let mut segments = Vec::new();
    let mut detected_language: Option<String> = None;
    let mut done_samples = 0usize;
    let (p0, p1) = progress_range;

    for (index, chunk) in chunks.into_iter().enumerate() {
        if abort.load(Ordering::Relaxed) {
            return Err(CANCELLED.into());
        }
        let end = chunk.end.min(track.len());
        if end <= chunk.start {
            continue;
        }
        let slice = &track[chunk.start..end];
        let wav = write_pcm16_wav(slice, WHISPER_RATE as u32)?;
        let (text, lang) = worker.transcribe(index + 1, &wav.0, language, abort)?;
        drop(wav);

        if detected_language.is_none() && lang.is_some() {
            detected_language = lang;
        }

        done_samples += end - chunk.start;
        let frac = (done_samples as f64 / total_samples as f64).clamp(0.0, 1.0);
        emit(events, Event::Progress(p0 + (p1 - p0) * frac));

        if text.is_empty() {
            continue;
        }
        let start_ms = sample_to_ms(chunk.onset);
        let end_ms = sample_to_ms(end);
        let speaker = speakers.speaker(start_ms, end_ms);
        emit(events, Event::Segment(format!("{speaker}: {text}")));
        segments.push(Segment {
            start_ms,
            end_ms,
            speaker,
            text,
        });
    }

    Ok((segments, detected_language))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_pcm16_wav_header_and_samples() {
        use std::os::unix::fs::PermissionsExt;

        let wav = write_pcm16_wav(&[0.0, 1.0, -1.0, 0.5], 16_000).unwrap();
        let path = wav.0.clone();
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        let bytes = std::fs::read(&path).unwrap();
        drop(wav);
        assert!(!path.exists());

        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(bytes.len(), 44 + 8);
        let s0 = i16::from_le_bytes([bytes[44], bytes[45]]);
        let s1 = i16::from_le_bytes([bytes[46], bytes[47]]);
        let s2 = i16::from_le_bytes([bytes[48], bytes[49]]);
        assert_eq!(s0, 0);
        assert_eq!(s1, i16::MAX);
        assert_eq!(s2, -i16::MAX);
    }

    #[test]
    fn splits_changes_of_speaker_without_losing_or_repeating_audio() {
        use crate::diarize::Turn;
        let track = vec![0.1; WHISPER_RATE * 12];
        let region = Region {
            start: 0,
            onset: 0,
            end: track.len(),
        };
        let speakers = Speakers::Turns(vec![
            Turn {
                start_ms: 0,
                end_ms: 3000,
                speaker: 0,
            },
            Turn {
                start_ms: 3200,
                end_ms: 5500,
                speaker: 0,
            },
            Turn {
                start_ms: 6500,
                end_ms: 9500,
                speaker: 1,
            },
            Turn {
                start_ms: 8500,
                end_ms: 12000,
                speaker: 2,
            },
        ]);
        let parts = chunks_for(&track, &[region], &speakers);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].end, WHISPER_RATE * 6);
        assert_eq!(parts[1].onset, WHISPER_RATE * 13 / 2);
        assert_eq!(parts[2].start, WHISPER_RATE * 9);
        assert_eq!(parts[2].end, track.len());
        assert!(parts.windows(2).all(|p| p[0].end == p[1].start));
    }

    #[test]
    fn short_audio_and_trailing_fades_respect_worker_minimum() {
        let speakers = Speakers::Side("You", vec![]);
        let mut track = vec![0.5; MAX_CHUNK_SAMPLES + WHISPER_RATE * 60 / 1000];
        let end = track.len();
        for (i, sample) in track.iter_mut().rev().take(WHISPER_RATE / 2).enumerate() {
            *sample = i as f32 / WHISPER_RATE as f32;
        }
        let chunks = |end| {
            chunks_for(
                &track,
                &[Region {
                    start: 0,
                    onset: 0,
                    end,
                }],
                &speakers,
            )
        };
        let parts = chunks(end);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].end, parts[1].start);
        assert_eq!(parts[1].end, end);
        assert!(parts.iter().all(|c| c.end - c.start >= WHISPER_RATE / 10));
        assert!(chunks(WHISPER_RATE * 90 / 1000).is_empty());
        assert_eq!(chunks(WHISPER_RATE / 10).len(), 1);
    }

    #[test]
    fn splits_long_region_at_quietest_pause() {
        let mut track = vec![0.5f32; WHISPER_RATE * 45];
        // Insert a silent pause right at 28 seconds.
        let pause_start = WHISPER_RATE * 28;
        for s in &mut track[pause_start..pause_start + FRAME_SAMPLES * 2] {
            *s = 0.0;
        }
        let region = Region {
            start: 0,
            onset: 0,
            end: track.len(),
        };
        let parts = split_region(&track, region);
        assert_eq!(parts.len(), 2);
        assert!(parts[0].end >= pause_start && parts[0].end <= pause_start + FRAME_SAMPLES * 2);
        assert_eq!(parts[1].start, parts[0].end);
        assert_eq!(parts[1].end, track.len());
    }
    fn fake_worker(script: &str) -> Worker {
        let mut command = Command::new("/bin/sh");
        command.arg("-c").arg(script);
        Worker::spawn(command).unwrap()
    }

    #[test]
    fn reuses_worker_and_forwards_language_for_each_chunk() {
        let mut worker = fake_worker(
            r#"
            echo '{"ready":true,"backend":"CPU"}'
            read -r first
            case "$first" in *'"language":"auto"'*) ;; *) exit 1 ;; esac
            case "$first" in *'"wav":"/a b.wav"'*) ;; *) exit 1 ;; esac
            echo '{"id":1,"language":"fr","text":" Bonjour "}'
            read -r second
            case "$second" in *'"language":"fr"'*) ;; *) exit 1 ;; esac
            case "$second" in *'"id":2'*) ;; *) exit 1 ;; esac
            echo '{"id":2,"text":""}'
        "#,
        );
        let abort = Abort::default();
        worker.wait_ready(&abort).unwrap();
        let wav = Path::new("/a b.wav");
        assert_eq!(
            worker.transcribe(1, wav, "auto", &abort).unwrap(),
            ("Bonjour".into(), Some("fr".into()))
        );
        assert_eq!(
            worker.transcribe(2, wav, "fr", &abort).unwrap(),
            (String::new(), None)
        );
    }

    #[test]
    fn rejects_bad_replies_instead_of_inserting_them_into_meetings() {
        for (reply, reason) in [
            (r#"{"id":2,"text":"wrong chunk"}"#, "ID"),
            (r#"{"id":1,"error":"decode failed"}"#, "decode failed"),
            (r#"{"id":1}"#, "missing"),
            ("not JSON", "invalid"),
        ] {
            let mut worker = fake_worker(&format!("read -r request; echo '{reply}'"));
            let err = worker
                .transcribe(1, Path::new("/a.wav"), "en", &Abort::default())
                .unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }

    #[test]
    fn partial_response_times_out_and_cancellation_reaps_the_worker() {
        let mut worker = fake_worker("printf '{'; read -r request");
        let abort = Abort::default();
        let err = worker.reply(&abort, Duration::from_millis(20)).unwrap_err();
        assert!(err.contains("timed out"));
        abort.store(true, Ordering::Relaxed);
        assert_eq!(worker.wait_ready(&abort).unwrap_err(), CANCELLED);
        let pid = worker.child.id();
        drop(worker);
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
    }
}
