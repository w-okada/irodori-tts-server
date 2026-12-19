// 届いた波形のブロックを、切れ目なく順に鳴らす (Web Audio)。全体は WAV にして保存もできる。

export class StreamPlayer {
  private context: AudioContext;
  private nextTime = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private blocks: Float32Array[] = [];

  /** silent: 鳴らさずにためるだけ (あとで WAV にして、プレイヤーで聞く)。 */
  constructor(
    private sampleRate: number,
    private silent = false,
  ) {
    this.context = new AudioContext();
  }

  /** ブロックを末尾につなぐ。最初のブロックは少し (50 ms) 先から鳴らし始める。 */
  push(block: Float32Array): void {
    if (block.length === 0) return;
    this.blocks.push(block);
    if (this.silent) return;
    const buffer = this.context.createBuffer(1, block.length, this.sampleRate);
    buffer.getChannelData(0).set(block);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const start = Math.max(this.nextTime, this.context.currentTime + 0.05);
    source.start(start);
    this.nextTime = start + buffer.duration;
    this.sources.add(source);
    source.onended = () => this.sources.delete(source);
  }

  /** 鳴らし終わるまでの残り (秒)。 */
  remaining(): number {
    return Math.max(0, this.nextTime - this.context.currentTime);
  }

  /** すぐ止める。 */
  stop(): void {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    this.nextTime = 0;
  }

  close(): void {
    this.stop();
    void this.context.close();
  }

  /** ここまでに届いた全体を 16 bit の WAV にする。 */
  wav(): Blob {
    const total = this.blocks.reduce((n, b) => n + b.length, 0);
    const view = new DataView(new ArrayBuffer(44 + total * 2));
    const text = (at: number, s: string) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF");
    view.setUint32(4, 36 + total * 2, true);
    text(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, this.sampleRate, true);
    view.setUint32(28, this.sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    text(36, "data");
    view.setUint32(40, total * 2, true);
    let at = 44;
    for (const block of this.blocks)
      for (const v of block) {
        view.setInt16(at, Math.round(Math.max(-1, Math.min(1, v)) * 32767), true);
        at += 2;
      }
    return new Blob([view.buffer], { type: "audio/wav" });
  }
}
