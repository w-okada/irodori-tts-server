//! server-core を実際のエンジンで動かすテスト。場所は環境変数で渡す。無ければエンジンを使う部分はスキップする。
//!   IRN_TEST_MODEL … model.safetensors (隣に tokenizer/ があること)
//!   IRN_TEST_CODEC … DACVAE の weights.pth
//!   IRN_TEST_REF   … 参照音声の WAV (任意。無ければ合成音を使う)
use server_core::{
    ServerCore, ServerCoreOptions, SpeakRequest, SpeechEvent, State, VoicePatch, VoiceSettings, wav,
};
use std::{path::PathBuf, time::Duration};

fn data_dir(name: &str) -> PathBuf {
    // モデルをハードリンクで取り込めるように、既定ではモデルと同じファイルシステム (ホーム) の下に作る
    let base = std::env::var_os("IRN_TEST_TMP")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/irodori-tmp"))
        })
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("server-core-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn tone_wav() -> Vec<u8> {
    let pcm: Vec<f32> = (0..72000)
        .map(|i| {
            let t = i as f32 / 24000.0;
            let f = 180.0 + 30.0 * (t * 3.0).sin();
            0.2 * (t * f * std::f32::consts::TAU).sin()
        })
        .collect();
    wav::encode_pcm16(&pcm, 24000)
}

#[test]
fn stores_and_settings_without_engine() {
    let dir = data_dir("stores");
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: dir.clone(),
    })
    .unwrap();
    assert_eq!(core.status().state, State::Stopped);
    assert_eq!(core.start().unwrap_err().code, "conflict"); // モデル未選択
    assert_eq!(
        core.speak(SpeakRequest {
            text: "はい。".into(),
            ..Default::default()
        })
        .unwrap_err()
        .code,
        "conflict"
    );

    // 声: 作成、説明文、参照音声
    let voices = core.voices();
    let v = voices.create("テストの声").unwrap();
    // id は UUID (名前とは無関係。同じ名前でも別の id)
    assert!(server_core::store_is_uuid(&v.id), "{}", v.id);
    let second = voices.create("テストの声").unwrap().id;
    assert!(server_core::store_is_uuid(&second) && second != v.id);
    let v = voices
        .update(
            &v.id,
            &VoicePatch {
                voice_caption: Some("落ち着いた低めの女性の声".into()),
                style_caption: Some("ゆっくり、やさしく".into()),
                settings: Some(VoiceSettings {
                    duration_scale: 1.1,
                    seed: Some(7),
                    prefer_caption: false,
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        (v.style_caption.as_str(), v.settings.seed),
        ("ゆっくり、やさしく", Some(7))
    );
    assert_eq!(
        voices.set_ref(&v.id, b"not a wav").unwrap_err().code,
        "invalid_argument"
    );
    let v = voices.set_ref(&v.id, &tone_wav()).unwrap();
    assert!(
        v.has_ref && (v.ref_seconds - 3.0).abs() < 1e-6 && v.ref_rev == 1,
        "{v:?}"
    );
    assert_eq!(voices.ref_bytes(&v.id).unwrap(), tone_wav());
    assert!(!voices.remove_ref(&v.id).unwrap().has_ref);
    assert_eq!(voices.get("../x").unwrap_err().code, "invalid_argument");
    assert_eq!(voices.get("nope").unwrap_err().code, "not_found");
    voices.delete(&second).unwrap();
    assert_eq!(voices.list().unwrap().len(), 1);

    // 設定: 一部だけ変える、知らない項目と無い id は断る、再起動しても残る
    let (s, restart) = core
        .patch_settings(&serde_json::json!({"voice_id": v.id, "threads": 4}))
        .unwrap();
    assert!(s.voice_id.as_deref() == Some(v.id.as_str()) && s.threads == 4 && !restart);
    assert!(
        core.patch_settings(&serde_json::json!({"nope": 1}))
            .is_err()
    );
    assert_eq!(
        core.patch_settings(&serde_json::json!({"model_id": "nope"}))
            .unwrap_err()
            .code,
        "not_found"
    );
    assert!(
        core.patch_settings(&serde_json::json!({"segment_max_chars": 5}))
            .is_err()
    );
    drop(core);
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: dir.clone(),
    })
    .unwrap();
    assert_eq!(core.settings().threads, 4);
    assert!(core.models().list().unwrap().is_empty() && !core.models().codec_status().present);
    drop(core);

    // 前の版の声 (id が UUID でない) は、開いたときに UUID に付け替わる。選んでいた声の id も合わせる
    let old = dir.join("voices").join(&v.id);
    let meta = std::fs::read_to_string(old.join("meta.json")).unwrap();
    std::fs::write(old.join("meta.json"), meta.replace(&v.id, "voice")).unwrap();
    std::fs::rename(&old, dir.join("voices/voice")).unwrap();
    let settings = std::fs::read_to_string(dir.join("settings.json")).unwrap();
    std::fs::write(dir.join("settings.json"), settings.replace(&v.id, "voice")).unwrap();
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: dir.clone(),
    })
    .unwrap();
    let list = core.voices().list().unwrap();
    assert_eq!(list.len(), 1);
    let moved = &list[0];
    assert!(server_core::store_is_uuid(&moved.id) && moved.id != v.id);
    assert_eq!(moved.name, "テストの声");
    assert_eq!(core.settings().voice_id.as_deref(), Some(moved.id.as_str()));
    assert!(!dir.join("voices/voice").exists() && core.voices().get("voice").is_err());
    drop(core);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn engine_end_to_end() {
    let (Some(model), Some(codec)) = (
        std::env::var_os("IRN_TEST_MODEL"),
        std::env::var_os("IRN_TEST_CODEC"),
    ) else {
        return;
    };
    let dir = data_dir("engine");
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: dir.clone(),
    })
    .unwrap();
    let meta = core
        .models()
        .import(model.as_ref(), None, "PDD 2 step")
        .unwrap();
    assert_eq!(
        (meta.id.as_str(), meta.kind.as_str(), meta.steps),
        ("pdd-2-step", "pdd", 2)
    );
    assert!(core.models().set_codec(codec.as_ref()).unwrap().present);
    let ref_wav = match std::env::var_os("IRN_TEST_REF") {
        Some(path) => std::fs::read(path).unwrap(),
        None => tone_wav(),
    };
    let voice = core.voices().create("ref").unwrap();
    let voice_id = voice.id.clone();
    core.voices().set_ref(&voice.id, &ref_wav).unwrap();
    core.patch_settings(&serde_json::json!({"model_id": meta.id, "threads": 8}))
        .unwrap();

    core.start().unwrap();
    assert_eq!(core.status().state, State::Loading);
    // 読み込み中に受け付けた発話は、読み込みの後に処理される
    let early = core
        .speak(SpeakRequest {
            text: "はい。".into(),
            seed: Some(7),
            ..Default::default()
        })
        .unwrap();
    assert!(
        core.wait_settled(Duration::from_secs(120)),
        "{:?}",
        core.status()
    );
    let status = core.status();
    let engine = status.engine.unwrap();
    assert_eq!(
        (engine.model_id.as_str(), engine.sample_rate, engine.threads),
        ("pdd-2-step", 48000, 8)
    );
    let (plain, stats) = early.collect().unwrap();
    assert!(
        stats.samples == plain.len() && plain.len() > 4800 && stats.seed == 7,
        "{stats:?}"
    );

    // 同じ seed なら同じ音声。声をつけると変わる。声は 1 回目に作られ、2 回目は読み込み済み
    let say = |text: &str, voice: Option<&str>| {
        let request = SpeakRequest {
            text: text.into(),
            voice_id: voice.map(String::from),
            seed: Some(7),
            ..Default::default()
        };
        core.speak(request).unwrap().collect().unwrap()
    };
    assert_eq!(say("はい。", None).0, plain);
    // 話速: 同じ音声が、速さの分だけ短く (長く) なる。発話の指定が、設定より優先される
    let at = |speed: Option<f64>| {
        let request = SpeakRequest {
            text: "はい。".into(),
            seed: Some(7),
            speed,
            ..Default::default()
        };
        core.speak(request).unwrap().collect().unwrap()
    };
    let (fast, fast_stats) = at(Some(1.5));
    assert_eq!(fast.len(), (plain.len() as f64 / 1.5).round() as usize);
    assert_eq!(fast_stats.samples, fast.len());
    assert_eq!(at(Some(0.5)).0.len(), plain.len() * 2);
    core.patch_settings(&serde_json::json!({"speed": 1.5}))
        .unwrap();
    assert_eq!(at(None).0, fast);
    assert_eq!(at(Some(1.0)).0, plain);
    core.patch_settings(&serde_json::json!({"speed": 1.0}))
        .unwrap();
    assert!(
        core.patch_settings(&serde_json::json!({"speed": 2.5}))
            .is_err()
    );
    let too_slow = SpeakRequest {
        text: "はい。".into(),
        speed: Some(0.4),
        ..Default::default()
    };
    assert!(core.speak(too_slow).is_err());
    let (a, first) = say("はい。", Some(voice_id.as_str()));
    let (b, second) = say("はい。", Some(voice_id.as_str()));
    assert!(a == b && a != plain);
    assert!(
        first.voice_ms > 0.0 && second.voice_ms == 0.0,
        "{first:?} {second:?}"
    );
    let first_voice_ms = first.voice_ms;
    assert_eq!(core.status().voices_loaded, 1);
    let latent = dir.join("voices").join(&voice_id).join("latent-1.bin");
    assert!(latent.is_file());

    // 長い文章はセグメントに分かれ、順に届く
    let text =
        "今日はとても良い天気ですね。少し遠くまで散歩に行きませんか。帰りにお茶でも飲みましょう。";
    let speech = core
        .speak(SpeakRequest {
            text: text.into(),
            seed: Some(7),
            segment_max_chars: Some(20),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(speech.segments, 3);
    let (mut seen, mut announced, mut got) = (Vec::new(), 0, 0);
    let stats = loop {
        match speech.recv().unwrap() {
            SpeechEvent::Segment {
                index,
                text,
                samples,
                ..
            } => {
                assert_eq!(announced, got); // 前のセグメントを渡し終えてから次が始まる
                announced += samples;
                seen.push((index, text));
            }
            SpeechEvent::Audio(block) => got += block.len(),
            SpeechEvent::Done(stats) => break stats,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        seen.iter().map(|(_, t)| t.as_str()).collect::<String>(),
        text
    );
    assert!(
        got == announced
            && stats.samples == got
            && stats.segments == 3
            && stats.first_audio_ms > 0.0
    );

    // 打ち切り: 合成中のものと、待っているもの
    let long = SpeakRequest {
        text: text.repeat(3),
        seed: Some(7),
        ..Default::default()
    };
    let first = core.speak(long.clone()).unwrap();
    let second = core.speak(long.clone()).unwrap();
    assert!(matches!(first.recv(), Some(SpeechEvent::Segment { .. })));
    let first_id = first.id;
    assert!(core.cancel(second.id) && core.cancel(first_id));
    assert_eq!(first.collect().unwrap_err().code, "cancelled");
    assert_eq!(second.collect().unwrap_err().code, "cancelled");
    assert!(!core.cancel(first_id));
    assert_eq!(say("はい。", None).0, plain); // 打ち切りの後も普通に使える

    // 作り直し: 声は潜在表現のキャッシュから読み込まれ、同じ音声になる
    core.start().unwrap();
    assert!(core.wait_settled(Duration::from_secs(120)));
    assert_eq!(core.status().voices_loaded, 0);
    let (c, reloaded) = say("はい。", Some(voice_id.as_str()));
    assert!(c == a && reloaded.voice_ms > 0.0, "{reloaded:?}");
    eprintln!(
        "voice: from audio {:.0} ms, from the cached latent {:.0} ms",
        first_voice_ms, reloaded.voice_ms
    );

    core.stop();
    for _ in 0..200 {
        if core.status().state == State::Stopped {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(core.status().state, State::Stopped);
    drop(core);
    std::fs::remove_dir_all(&dir).unwrap();
}
