use std::{error::Error, fs::File, path::Path};
use symphonia::core::{
    codecs::audio::AudioDecoderOptions,
    formats::{TrackType, probe::Hint, well_known::FORMAT_ID_MP3},
    io::{MediaSource, MediaSourceStream},
};
pub fn decode_file(
    path: &Path,
    consume: impl FnMut(&[f32]) -> Result<(), Box<dyn Error>>,
) -> Result<(u32, usize), Box<dyn Error>> {
    decode_source(Box::new(File::open(path)?), consume)
}

fn decode_source(
    source: Box<dyn MediaSource>,
    mut consume: impl FnMut(&[f32]) -> Result<(), Box<dyn Error>>,
) -> Result<(u32, usize), Box<dyn Error>> {
    let mss = MediaSourceStream::new(source, Default::default());
    let mut format = symphonia::default::get_probe().probe(
        &Hint::new(),
        mss,
        Default::default(),
        Default::default(),
    )?;
    let container = format.format_info().format;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or("no audio track")?;
    let id = track.id;
    // The native MPEG reader estimates frame counts from bitrate without a
    // Xing/Info tag. Only trust declared playable counts with LAME delay
    // AND padding metadata, not estimates or unrelated container clocks.
    let expected_frames =
        if container == FORMAT_ID_MP3 && track.delay.is_some() && track.padding.is_some() {
            track.num_frames
        } else {
            None
        };
    let mut frames = 0u64;
    let mut decoder = symphonia::default::get_codecs().make_audio_decoder(
        track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or("no audio params")?,
        &AudioDecoderOptions::default(),
    )?;
    let mut samples: Vec<f32> = Vec::new();
    let mut spec = None;
    while let Some(packet) = format.next_packet()? {
        if packet.track_id != id {
            continue;
        }
        let decoded = decoder.decode(&packet)?;
        let now = (decoded.spec().rate(), decoded.spec().channels().count());
        if let Some(old) = spec {
            if old != now {
                return Err("format changed".into());
            }
        } else {
            spec = Some(now);
        }
        samples.resize(decoded.samples_interleaved(), 0.0);
        decoded.copy_to_slice_interleaved(&mut samples);
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("nonfinite audio".into());
        }
        let channels = now.1;
        if channels == 0 || samples.len() % channels != 0 {
            return Err("invalid PCM frame layout".into());
        }
        frames = frames
            .checked_add((samples.len() / channels) as u64)
            .ok_or("PCM frame count overflow")?;
        if expected_frames.is_some_and(|expected| frames > expected) {
            return Err("decoded MP3 exceeds declared frame count".into());
        }
        consume(&samples)?;
    }
    if expected_frames.is_some_and(|expected| frames != expected) {
        return Err("decoded MP3 does not match declared frame count".into());
    }
    spec.ok_or_else(|| "empty audio".into())
}

use std::{
    ffi::{CStr, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

pub struct Pcm {
    samples: Vec<f32>,
    rate: u32,
    channels: usize,
}

/// Decode a UTF-8 path into an owned, bounded PCM buffer.
/// # Safety
/// path must point to a valid NUL-terminated UTF-8 string for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_open_v1(
    path: *const c_char,
    max_samples: usize,
) -> *mut Pcm {
    if path.is_null() || max_samples == 0 {
        return ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Pcm, Box<dyn Error>> {
        let path = unsafe { CStr::from_ptr(path) }.to_str()?;
        collect_pcm(Box::new(File::open(path)?), max_samples)
    }));
    match result {
        Ok(Ok(pcm)) => Box::into_raw(Box::new(pcm)),
        _ => ptr::null_mut(),
    }
}

/// Borrow PCM until its handle is freed.
/// # Safety
/// handle is a live open handle; output pointers are valid writable storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_view_v1(
    handle: *const Pcm,
    len: *mut usize,
    rate: *mut u32,
    channels: *mut usize,
) -> *const f32 {
    if handle.is_null() || len.is_null() || rate.is_null() || channels.is_null() {
        return ptr::null();
    }
    let pcm = unsafe { &*handle };
    unsafe {
        *len = pcm.samples.len();
        *rate = pcm.rate;
        *channels = pcm.channels;
    }
    pcm.samples.as_ptr()
}

/// # Safety
/// Non-null handle must come from open and be freed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_close_v1(handle: *mut Pcm) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

fn collect_pcm(source: Box<dyn MediaSource>, max_samples: usize) -> Result<Pcm, Box<dyn Error>> {
    let mut samples = Vec::new();
    let (rate, channels) = decode_source(source, |chunk| {
        if chunk.len() > max_samples.saturating_sub(samples.len()) {
            return Err("PCM sample budget exceeded".into());
        }
        samples.try_reserve(chunk.len())?;
        samples.extend_from_slice(chunk);
        Ok(())
    })?;
    if samples.is_empty() || channels == 0 || samples.len() % channels != 0 || rate == 0 {
        return Err("invalid PCM".into());
    }
    Ok(Pcm {
        samples,
        rate,
        channels,
    })
}

/// Allocate a zeroed input buffer (at most 64 MiB).
#[unsafe(no_mangle)]
pub extern "C" fn symphonia_input_alloc_v1(len: usize) -> *mut u8 {
    if len == 0 || len > 64 * 1024 * 1024 {
        return ptr::null_mut();
    }
    let mut data = Vec::<u8>::new();
    if data.try_reserve_exact(len).is_err() {
        return ptr::null_mut();
    }
    data.resize(len, 0);
    Box::into_raw(data.into_boxed_slice()) as *mut u8
}

/// # Safety
/// data and len must match a live input allocation exactly.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_input_free_v1(data: *mut u8, len: usize) {
    if !data.is_null() {
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, len)) });
    }
}

/// Decode a copy of caller bytes. The caller retains its input allocation.
/// # Safety
/// data must be readable for len bytes during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_bytes_v1(
    data: *const u8,
    len: usize,
    max_samples: usize,
) -> *mut Pcm {
    if data.is_null()
        || len == 0
        || len > 64 * 1024 * 1024
        || max_samples == 0
        || max_samples > 100_000_000
    {
        return ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { std::slice::from_raw_parts(data, len) }.to_vec();
        collect_pcm(Box::new(std::io::Cursor::new(bytes)), max_samples)
    }));
    match result {
        Ok(Ok(pcm)) => Box::into_raw(Box::new(pcm)),
        _ => ptr::null_mut(),
    }
}

/// # Safety
/// handle must be a live PCM handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_data_v1(handle: *const Pcm) -> *const f32 {
    unsafe { (*handle).samples.as_ptr() }
}
/// # Safety
/// handle must be a live PCM handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_len_v1(handle: *const Pcm) -> usize {
    unsafe { (*handle).samples.len() }
}
/// # Safety
/// handle must be a live PCM handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_rate_v1(handle: *const Pcm) -> u32 {
    unsafe { (*handle).rate }
}
/// # Safety
/// handle must be a live PCM handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn symphonia_pcm_channels_v1(handle: *const Pcm) -> usize {
    unsafe { (*handle).channels }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_short_vorbis_is_not_trimmed_to_browser_length() {
        let input = include_bytes!("../fixtures/short.ogg");
        let expected = include_bytes!("../fixtures/short.pcm16");
        let pcm = collect_pcm(Box::new(std::io::Cursor::new(input.to_vec())), 10_000).unwrap();
        assert_eq!(
            (pcm.rate, pcm.channels, pcm.samples.len()),
            (16000, 1, 3200)
        );
        for (sample, reference) in pcm.samples.iter().zip(expected.chunks_exact(2)) {
            let reference = i16::from_le_bytes([reference[0], reference[1]]) as f32 / 32768.0;
            assert!((sample - reference).abs() <= 1.6e-5);
        }
    }

    #[test]
    fn rejects_unsupported_opus_container() {
        let input = include_bytes!("../fixtures/unsupported-opus.ogg");
        assert!(collect_pcm(Box::new(std::io::Cursor::new(input.to_vec())), 100_000).is_err());
    }
}
