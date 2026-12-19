//! エンジンを実際に動かすテスト。モデルの場所は環境変数で渡す。無ければスキップする (モデルが無い環境のため)。
//!   IRN_TEST_MODEL … model.safetensors (隣に tokenizer/ があること)
//!   IRN_TEST_CODEC … DACVAE の weights.pth
//! エンジンは約 5 GB のメモリを使うので、動かすテストは 1 つにまとめてある。
use irn::{Backend, Config, Engine, Error, Request, TextKind};
use std::path::PathBuf;

fn paths() -> Option<(PathBuf, PathBuf)> {
    let model = PathBuf::from(std::env::var_os("IRN_TEST_MODEL")?);
    let codec = PathBuf::from(std::env::var_os("IRN_TEST_CODEC")?);
    (model.is_file() && codec.is_file()).then_some((model, codec))
}

/// 参照音声の代わりの合成音 (ゆっくり揺れる倍音つきの音、24 kHz モノラル 3 秒)。
fn tone() -> Vec<f32> {
    (0..72000)
        .map(|i| {
            let t = i as f32 / 24000.0;
            let f = 180.0 + 30.0 * (t * 3.0).sin();
            0.2 * (t * f * std::f32::consts::TAU).sin()
                + 0.1 * (t * f * 2.0 * std::f32::consts::TAU).sin()
        })
        .collect()
}

#[test]
fn backends_and_probe() {
    assert_eq!(irn::abi_version(), 1);
    let list = irn::backends();
    assert_eq!(list.len(), 4);
    assert!(list[0].available && list[0].backend == Backend::Cpu);
    for b in &list {
        assert!(b.available || !b.reason.is_empty(), "{b:?}");
    }
    assert!(matches!(
        irn::probe_model("/nonexistent/model.safetensors".as_ref()),
        Err(Error::Load(_))
    ));
    let Some((model, _)) = paths() else { return };
    let info = irn::probe_model(&model).unwrap();
    assert!(
        info.supported && info.steps > 0 && info.latent_dim == 32,
        "{info:?}"
    );
}

#[test]
fn engine_end_to_end() {
    let Some((model, codec)) = paths() else {
        return;
    };
    let config = Config {
        model: model.clone(),
        codec: codec.clone(),
        threads: Some(8),
        ..Config::default()
    };
    assert!(matches!(
        Engine::new(&Config {
            model: "/nonexistent/model.safetensors".into(),
            ..config.clone()
        }),
        Err(Error::Load(_))
    ));
    // 使えないバックエンドはその旨のエラーになる (この OS のものではない、ライブラリが無い、など)
    for b in irn::backends().iter().filter(|b| !b.available) {
        assert!(matches!(
            Engine::new(&Config {
                backend: b.backend,
                ..config.clone()
            }),
            Err(Error::Unsupported(_))
        ));
    }

    let mut e = Engine::new(&config).unwrap();
    let info = *e.info();
    assert_eq!(
        (info.sample_rate, info.hop, info.frames_per_second),
        (48000, 1920, 25)
    );
    assert!(info.max_block_samples > 0);

    // トークン化
    let ids = e.tokenize("こんにちは。", TextKind::Body).unwrap();
    assert!(ids.len() >= 2, "{ids:?}");

    // 発話が無いのに読む
    assert!(matches!(e.read(&mut [0.0; 16]), Err(Error::State(_))));
    // 空の文章
    assert!(matches!(
        e.begin(&Request::default()),
        Err(Error::Argument(_))
    ));

    // 参照なし: begin / read (小さいバッファ) と synthesize が同じ音声になり、同じ seed で再現する
    let request = Request {
        text: "はい。",
        seed: 7,
        ..Request::default()
    };
    let predicted = e.predict(&request).unwrap();
    let job = e.begin(&request).unwrap();
    assert!(job.total_samples > 0 && job.sample_rate == 48000);
    assert!(job.seconds <= predicted + 0.05, "{job:?} / {predicted}");
    let mut streamed = Vec::new();
    let mut buf = vec![0.0f32; 1000];
    loop {
        let (n, done) = e.read(&mut buf).unwrap();
        streamed.extend_from_slice(&buf[..n]);
        if done {
            break;
        }
    }
    assert_eq!(streamed.len(), job.total_samples);
    assert!(streamed.iter().all(|v| v.is_finite()));
    assert!(streamed.iter().any(|v| v.abs() > 1e-3));
    let times = e.times();
    assert!(times.begin_ms > 0.0 && times.blocks >= 1, "{times:?}");
    let whole = e.synthesize(&request).unwrap();
    assert_eq!(whole, streamed);

    // 声: 作成、保存、読み込み、発話
    if info.has_speaker {
        let voice = e.voice_from_pcm(&tone(), 24000, 1).unwrap();
        assert!(
            voice.info().frames > 0 && voice.info().tokens > 0,
            "{voice:?}"
        );
        let blob = voice.save().unwrap();
        let loaded = e.load_voice(&blob).unwrap();
        assert_eq!(loaded.save().unwrap(), blob);
        assert!(matches!(e.load_voice(&blob[..40]), Err(Error::Voice(_))));
        let with = |v| Request {
            voice: Some(v),
            ..request
        };
        let a = e.synthesize(&with(&voice)).unwrap();
        let b = e.synthesize(&with(&loaded)).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, whole);
    }

    // 別スレッドからのキャンセル。エンジンを手放した後のハンドルは何もしない
    let canceller = e.canceller();
    let long = Request {
        text: "今日はとても良い天気ですね。少し遠くまで散歩に行きませんか。",
        seed: 7,
        ..Request::default()
    };
    e.begin(&long).unwrap();
    assert!(canceller.cancel());
    assert!(matches!(e.read(&mut buf), Err(Error::Cancelled)));
    let worker = std::thread::spawn({
        let canceller = canceller.clone();
        move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            canceller.cancel()
        }
    });
    let result = e.synthesize(&long);
    assert!(worker.join().unwrap());
    assert!(
        matches!(result, Err(Error::Cancelled)),
        "{:?}",
        result.map(|a| a.len())
    );
    // キャンセルの後も普通に使える
    assert_eq!(e.synthesize(&request).unwrap(), whole);

    // GPU バックエンド (この環境で使えるものだけ): 長さが CPU 版と一致し、波形もほぼ同じになる
    let caption = Request {
        text: "ゆっくり落ち着いて話します。",
        style_caption: info.has_style_caption.then_some("ささやくように"),
        seed: 3,
        ..Request::default()
    };
    let cases = [request, long, caption];
    let cpu: Vec<Vec<f32>> = cases.iter().map(|r| e.synthesize(r).unwrap()).collect();
    let cpu_voice = info.has_speaker.then(|| {
        let voice = e.voice_from_pcm(&tone(), 24000, 1).unwrap();
        let audio = e
            .synthesize(&Request {
                voice: Some(&voice),
                ..long
            })
            .unwrap();
        (voice.save().unwrap(), audio)
    });
    drop(e);
    assert!(!canceller.cancel());
    for b in irn::backends()
        .iter()
        .filter(|b| b.available && b.backend != Backend::Cpu)
    {
        let mut g = Engine::new(&Config {
            backend: b.backend,
            ..config.clone()
        })
        .unwrap();
        assert_eq!(g.info().backend, b.backend);
        for (r, want) in cases.iter().zip(&cpu) {
            let got = g.synthesize(r).unwrap();
            assert_eq!(got.len(), want.len(), "{:?}", b.backend);
            let db = snr_db(want, &got);
            println!("{:?} {:?}: {db:.1} dB", b.backend, r.text);
            assert!(db > 50.0, "{:?} {:?}: {db} dB", b.backend, r.text);
        }
        if let Some((blob, want)) = &cpu_voice {
            let voice = g.load_voice(blob).unwrap();
            let got = g
                .synthesize(&Request {
                    voice: Some(&voice),
                    ..long
                })
                .unwrap();
            assert_eq!(got.len(), want.len());
            let db = snr_db(want, &got);
            println!("{:?} voice: {db:.1} dB", b.backend);
            assert!(db > 50.0, "{:?} voice: {db} dB", b.backend);
        }
        // 小さいバッファで読んでも同じ、キャンセルの後も使える
        let job = g.begin(&cases[1]).unwrap();
        let mut streamed = Vec::new();
        loop {
            let (n, done) = g.read(&mut buf).unwrap();
            streamed.extend_from_slice(&buf[..n]);
            if done {
                break;
            }
        }
        assert_eq!(streamed.len(), job.total_samples);
        assert_eq!(streamed, g.synthesize(&cases[1]).unwrap());
        g.begin(&cases[1]).unwrap();
        assert!(g.canceller().cancel());
        assert!(matches!(g.read(&mut buf), Err(Error::Cancelled)));
        assert_eq!(g.synthesize(&cases[1]).unwrap(), streamed);
    }
}

fn snr_db(want: &[f32], got: &[f32]) -> f64 {
    let (mut signal, mut noise) = (0.0f64, 0.0f64);
    for (a, b) in want.iter().zip(got) {
        signal += f64::from(*a) * f64::from(*a);
        noise += f64::from(a - b) * f64::from(a - b);
    }
    10.0 * (signal / noise.max(1e-300)).log10()
}
