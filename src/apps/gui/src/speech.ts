// 発話 1 つの進行: 送る、届いた波形を鳴らす、止める、結果 (統計と WAV) を持つ。
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, type Client } from "./api/client";
import type { SpeakRequest, SpeechStats } from "./api/types";
import { StreamPlayer } from "./audio/player";

export interface Progress {
  segments: number;
  current: number;
  text: string;
}

export interface Speech {
  /** 合成中。 */
  speaking: boolean;
  /** 届いた波形を鳴らしている途中。 */
  playing: boolean;
  progress: Progress | null;
  stats: SpeechStats | null;
  /** 送ってから最初の波形が届くまで (この画面で測った値。ms)。 */
  firstSound: number | null;
  /** 最後に合成した音声 (WAV) の URL。 */
  wavUrl: string | null;
  /** 同じ音声の中身 (登録などに使う)。 */
  wav: Blob | null;
  /** その音声を作った発話の指定。 */
  request: SpeakRequest | null;
  speak: (request: SpeakRequest) => Promise<void>;
  stop: () => void;
}

/** silent: 届いた波形をその場では鳴らさない (合成が終わってから、プレイヤーで聞く)。 */
export function useSpeech(
  client: Client | null,
  fail: (error: unknown) => void,
  options?: { silent?: boolean },
): Speech {
  const silent = options?.silent ?? false;
  const [speaking, setSpeaking] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [stats, setStats] = useState<SpeechStats | null>(null);
  const [firstSound, setFirstSound] = useState<number | null>(null);
  const [wavUrl, setWavUrl] = useState<string | null>(null);
  const [wav, setWav] = useState<Blob | null>(null);
  const [lastRequest, setRequest] = useState<SpeakRequest | null>(null);
  const player = useRef<StreamPlayer | null>(null);
  const cancel = useRef<(() => void) | null>(null);

  useEffect(() => {
    return () => {
      cancel.current?.();
      player.current?.close();
    };
  }, []);
  useEffect(() => {
    return () => {
      if (wavUrl) URL.revokeObjectURL(wavUrl);
    };
  }, [wavUrl]);
  // 鳴らし終わったかどうかは、残り時間を定期的に見て決める
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      if (!cancel.current && (player.current?.remaining() ?? 0) === 0) setPlaying(false);
    }, 200);
    return () => window.clearInterval(timer);
  }, [playing]);

  const stop = useCallback(() => {
    cancel.current?.();
    player.current?.stop();
    setPlaying(false);
  }, []);

  const speak = useCallback(
    async (request: SpeakRequest) => {
      if (!client) return;
      cancel.current?.();
      player.current?.close();
      player.current = null;
      setSpeaking(true);
      setStats(null);
      setProgress(null);
      setFirstSound(null);
      setWavUrl(null);
      setWav(null);
      setRequest(null);
      const started = performance.now();
      let first = true;
      const speech = client.speak(request, {
        onAccepted: (_id, sampleRate, segments) => {
          player.current = new StreamPlayer(sampleRate, silent);
          setProgress({ segments, current: 0, text: "" });
        },
        onSegment: (index, text) => setProgress((p) => (p ? { ...p, current: index + 1, text } : p)),
        onAudio: (block) => {
          if (first) {
            first = false;
            setFirstSound(performance.now() - started);
            if (!silent) setPlaying(true);
          }
          player.current?.push(block);
        },
      });
      cancel.current = speech.cancel;
      try {
        setStats(await speech.done);
        // (コールバックの中で代入しているので、型の絞り込みを外して読む)
        const played = player.current as StreamPlayer | null;
        if (played) {
          const blob = played.wav();
          setWav(blob);
          setWavUrl(URL.createObjectURL(blob));
          setRequest(request);
        }
      } catch (e) {
        if (!(e instanceof ApiError && e.code === "cancelled")) fail(e);
      } finally {
        cancel.current = null;
        setSpeaking(false);
      }
    },
    [client, fail, silent],
  );

  return { speaking, playing, progress, stats, firstSound, wavUrl, wav, request: lastRequest, speak, stop };
}
