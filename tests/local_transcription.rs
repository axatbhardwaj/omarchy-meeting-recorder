//! Exercise the real CLI with the bundled sample and no installed models.
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn missing_cohere_never_routes_meeting_audio_to_dictation() {
    let dir = std::env::temp_dir().join(format!("recorder-local-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let cli = dir.join("superwhisper");
    std::fs::write(&cli, "#!/bin/sh\ntouch \"$XDG_DATA_HOME/called\"\nexit 1\n").unwrap();
    std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o700)).unwrap();
    let path = std::env::join_paths(
        std::iter::once(dir.clone())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_omarchy-meeting-recorder"))
        .env("XDG_DATA_HOME", &dir)
        .env("XDG_CONFIG_HOME", &dir)
        .env("PATH", path)
        .env("OMARCHY_MEETING_SUPERWHISPER_BIN", &cli)
        .args([
            "transcribe-file",
            "bench/fixtures/import/audio.ogg",
            "--speakers",
            "1",
            "--model",
            "superwhisper",
        ])
        .output()
        .unwrap();
    let called = dir.join("called").exists();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!called, "meeting called the global dictation service");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("cohere-transcription"), "{stderr}");
}
