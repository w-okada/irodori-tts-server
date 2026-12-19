//! 話速変換: 音の高さを変えずに、音声の長さだけを変える (WSOLA)。
//!
//! 入力を短い窓 (24 ms) で切り出し、半分ずつ重ねて並べ直す。切り出す位置は、速さに合わせて進めたうえで、
//! 直前の窓の続きと波形がいちばん似ている所へ少し (±12 ms) ずらす。こうすると、重ねた所で周期がそろい、
//! 声の高さが保たれる。音声はブロックごとに入れてよく、出せるようになった分から順に出てくる。

/// 窓の長さ (秒)。
const WINDOW_SECONDS: f64 = 0.024;
/// 切り出す位置をずらす範囲 (秒。前後それぞれ)。声の周期のいちばん長いもの (約 80 Hz) が入る長さ。
const SEARCH_SECONDS: f64 = 0.012;
/// 粗い探索の間引き (位置もサンプルも、この間隔で見る)。
const COARSE: usize = 4;

/// 速さの範囲。
pub const MIN_SPEED: f64 = 0.5;
pub const MAX_SPEED: f64 = 2.0;

/// 1 つの音声 (1 セグメント) の話速変換。途中の音声を中に持つので、音声ごとに作る。
pub struct Stretcher {
    speed: f64,
    window: Vec<f32>,
    hop: usize,
    search: usize,
    /// まだ使う入力。`input[0]` は、入力全体の `base` 番目のサンプル。
    input: Vec<f32>,
    base: usize,
    /// これまでに入れたサンプル数。
    pushed: usize,
    /// 次の窓の番号。
    frame: usize,
    /// 直前の窓を切り出した位置 (入力全体での番号)。
    previous: usize,
    /// 直前の窓の後ろ半分 (窓をかけたもの)。次の窓の前半分と足して出す。
    tail: Vec<f32>,
    /// これまでに出したサンプル数。
    emitted: usize,
}

impl Stretcher {
    /// `speed`: 速さの倍率 (2: 半分の長さ)。[`MIN_SPEED`]〜[`MAX_SPEED`] に丸める。
    pub fn new(sample_rate: u32, speed: f64) -> Stretcher {
        let hop = (((sample_rate as f64 * WINDOW_SECONDS) as usize) / 2).max(8);
        let size = hop * 2;
        // 半分ずつ重ねると和が 1 になる窓 (周期的な Hann)
        let window = (0..size)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * i as f64 / size as f64;
                (0.5 - 0.5 * phase.cos()) as f32
            })
            .collect();
        Stretcher {
            speed: speed.clamp(MIN_SPEED, MAX_SPEED),
            window,
            hop,
            search: ((sample_rate as f64 * SEARCH_SECONDS) as usize).max(COARSE),
            input: Vec::new(),
            base: 0,
            pushed: 0,
            frame: 0,
            previous: 0,
            tail: vec![0.0; hop],
            emitted: 0,
        }
    }

    /// 音声を入れて、出せるようになった分を `out` の末尾に足す。
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        self.input.extend_from_slice(samples);
        self.pushed += samples.len();
        while self.frame_ready() {
            self.step(out, usize::MAX);
        }
    }

    /// 入力の終わり。残りを出し切る。全体の長さは、入力の長さ ÷ 速さ (四捨五入) になる。
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let total = (self.pushed as f64 / self.speed).round() as usize;
        while self.emitted < total {
            // 足りない分は無音として扱う
            let need = self.needed();
            if self.base + self.input.len() < need {
                self.input.resize(need - self.base, 0.0);
            }
            self.step(out, total - self.emitted);
        }
    }

    /// 次の窓が、ずらさないときに始まる位置。
    fn target(&self) -> usize {
        (self.frame as f64 * self.hop as f64 * self.speed).round() as usize
    }

    /// 次の窓を決めるのに要る入力の終わり (入力全体での番号)。
    fn needed(&self) -> usize {
        let natural = self.previous + self.hop;
        (self.target() + self.search).max(natural) + self.window.len()
    }

    fn frame_ready(&self) -> bool {
        self.base + self.input.len() >= self.needed()
    }

    fn at(&self, position: usize) -> &[f32] {
        &self.input[position - self.base..]
    }

    /// 窓を 1 つ切り出して重ね、確定した半分 (多くても `limit` サンプル) を出す。
    fn step(&mut self, out: &mut Vec<f32>, limit: usize) {
        let size = self.window.len();
        let position = if self.frame == 0 {
            0
        } else {
            self.best_position()
        };
        let frame = &self.input[position - self.base..position - self.base + size];
        let n = self.hop.min(limit);
        if self.frame == 0 {
            // 最初の窓の前半分は、重なる相手が無いのでそのまま出す
            out.extend_from_slice(&frame[..n]);
        } else {
            out.extend((0..n).map(|i| self.tail[i] + frame[i] * self.window[i]));
        }
        for i in 0..self.hop {
            self.tail[i] = frame[self.hop + i] * self.window[self.hop + i];
        }
        self.emitted += n;
        self.previous = position;
        self.frame += 1;
        // もう見ない入力を捨てる
        let keep = (self.previous + self.hop).min(self.target().saturating_sub(self.search));
        if keep > self.base {
            self.input.drain(..keep - self.base);
            self.base = keep;
        }
    }

    /// 次の窓を切り出す位置: 目標の前後で、直前の窓の続きといちばん似ている所。
    fn best_position(&self) -> usize {
        let size = self.window.len();
        let natural = self.previous + self.hop;
        let target = self.target();
        if target == natural {
            return natural; // 続きそのもの (速さ 1 のとき)
        }
        let template = &self.at(natural)[..size];
        let low = target.saturating_sub(self.search).max(self.base);
        let high = target + self.search;
        let score = |position: usize, stride: usize| -> f64 {
            let candidate = &self.at(position)[..size];
            let (mut dot, mut energy) = (0.0f64, 0.0f64);
            let mut i = 0;
            while i < size {
                let c = candidate[i] as f64;
                dot += c * template[i] as f64;
                energy += c * c;
                i += stride;
            }
            dot / (energy + 1e-9).sqrt()
        };
        // 粗く探してから、その近くを細かく探す
        let mut best = (f64::NEG_INFINITY, target.clamp(low, high));
        let mut position = low;
        while position <= high {
            let s = score(position, COARSE);
            if s > best.0 {
                best = (s, position);
            }
            position += COARSE;
        }
        let around = best.1;
        best.0 = f64::NEG_INFINITY;
        for position in around.saturating_sub(COARSE).max(low)..=(around + COARSE).min(high) {
            let s = score(position, 1);
            if s > best.0 {
                best = (s, position);
            }
        }
        best.1
    }
}

/// 音声全体を一度に変換する。
pub fn stretch(samples: &[f32], sample_rate: u32, speed: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity((samples.len() as f64 / speed) as usize + 1);
    let mut stretcher = Stretcher::new(sample_rate, speed);
    stretcher.push(samples, &mut out);
    stretcher.finish(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48000;

    /// 声に近い波形: 基本周波数 `f0` と倍音、ゆっくりした音量の揺れ。
    fn voiced(f0: f64, seconds: f64) -> Vec<f32> {
        (0..(RATE as f64 * seconds) as usize)
            .map(|i| {
                let t = i as f64 / RATE as f64;
                let w = 2.0 * std::f64::consts::PI * f0 * t;
                let envelope = 0.6 + 0.4 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
                (envelope * (0.5 * w.sin() + 0.25 * (2.0 * w).sin() + 0.1 * (3.0 * w).sin())) as f32
            })
            .collect()
    }

    /// 上向きに 0 を横切った回数 (基本周波数 × 秒 に近い)。
    fn rising_crossings(samples: &[f32]) -> usize {
        samples
            .windows(2)
            .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
            .count()
    }

    fn rms(samples: &[f32]) -> f64 {
        (samples.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
    }

    #[test]
    fn length_pitch_and_level() {
        let input = voiced(150.0, 2.0);
        // 元の波形の、隣り合うサンプルの差の最大 (これを大きく超える段差は、つなぎ目の不連続)
        let step = input
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max);
        for speed in [0.5, 0.8, 1.25, 1.5, 2.0] {
            let out = stretch(&input, RATE, speed);
            assert_eq!(
                out.len(),
                (input.len() as f64 / speed).round() as usize,
                "speed {speed}"
            );
            // 高さが保たれる: 1 秒あたりの周期の数が変わらない
            let hz = rising_crossings(&out) as f64 / (out.len() as f64 / RATE as f64);
            assert!((hz - 150.0).abs() < 3.0, "speed {speed}: {hz} Hz");
            let level = rms(&out) / rms(&input);
            assert!((0.9..1.1).contains(&level), "speed {speed}: level {level}");
            let jump = out
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max);
            assert!(jump < step * 1.5, "speed {speed}: jump {jump} vs {step}");
        }
    }

    #[test]
    fn speed_one_is_identity() {
        let input = voiced(110.0, 0.5);
        let out = stretch(&input, RATE, 1.0);
        assert_eq!(out.len(), input.len());
        assert!(out.iter().zip(&input).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn blocks_give_the_same_result() {
        let input = voiced(220.0, 1.0);
        for speed in [0.7, 1.6] {
            let whole = stretch(&input, RATE, speed);
            let mut out = Vec::new();
            let mut stretcher = Stretcher::new(RATE, speed);
            for block in input.chunks(1000) {
                stretcher.push(block, &mut out);
            }
            stretcher.finish(&mut out);
            assert_eq!(out, whole, "speed {speed}");
        }
    }

    #[test]
    fn short_and_empty_inputs() {
        assert!(stretch(&[], RATE, 1.5).is_empty());
        for n in [1, 100, 1500] {
            let input = voiced(200.0, n as f64 / RATE as f64);
            for speed in [0.5, 2.0] {
                let out = stretch(&input, RATE, speed);
                assert_eq!(out.len(), (input.len() as f64 / speed).round() as usize);
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn silence_stays_silent() {
        let out = stretch(&vec![0.0; 48000], RATE, 1.3);
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
