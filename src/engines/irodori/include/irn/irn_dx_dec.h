/* irodori: DACVAE デコーダ (潜在表現 -> 波形) の Direct3D 12 版 C API (コンピュートシェーダーのみ。fp32 のみ)。
   irn_dx.dll に入る (tools/build_dx.sh)。CPU 版 (irn.h の irn_decode / irn_stream_*)・CUDA 版 (irn_cuda_dec.h) と同じ入出力。
   長さごとに作り直すものは無い。デバイスとシェーダーは同じプロセスの irn_dx_dit_* / irn_dx_text_* と共用する。 */
#ifndef IRN_DX_DEC_H
#define IRN_DX_DEC_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef IRN_DX_API
#if defined(_WIN32)
#if defined(IRN_DX_BUILD)
#define IRN_DX_API __declspec(dllexport)
#else
#define IRN_DX_API __declspec(dllimport)
#endif
#else
#define IRN_DX_API
#endif
#endif

enum { IRN_DX_DEC_OK = 0, IRN_DX_DEC_ERR_ARG = -1, IRN_DX_DEC_ERR_LOAD = -2, IRN_DX_DEC_ERR_RUN = -3 };

typedef struct irn_dx_dec irn_dx_dec;

typedef struct irn_dx_dec_config {
  uint32_t struct_size;     /* sizeof(irn_dx_dec_config)。irn_dx_dec_config_init が入れる */
  const char* weights_path; /* DACVAE の weights.pth (直接読む。ファイル内のコードは実行しない) */
  int32_t max_frames;       /* 1 発話の最長フレーム数 (既定 1500 = 60 秒) */
  int32_t window;           /* 1 回の計算で扱う最長フレーム数。長い発話は分ける。作業用メモリはこれで決まる */
  int32_t stream_first;     /* ストリーミングの最初のブロックのフレーム数 (既定 25 = 1 秒。以後は倍々) */
  int32_t preallocate;      /* 作業用のバッファを window の大きさで先に確保する (既定 1) */
  int32_t warmup;           /* 作成時に短い入力を流しておく (既定 1) */
  int32_t profile;          /* 調査用: 層の種類ごとの時間を測る (遅くなる)。irn_dx_dec_report で読む */
  int32_t adapter;          /* アダプタの番号 (負なら既定。環境変数 IRN_DX_ADAPTER でも選べる) */
} irn_dx_dec_config;

typedef struct irn_dx_dec_info {
  int32_t sample_rate, hop, latent_dim, max_frames;
  int32_t window, halo;              /* 窓と、窓の片側の余白 (受容野) [フレーム] */
  int64_t weight_bytes, work_bytes;  /* デバイス上の重みと作業用バッファ (今の確保量) */
  double weights_ms, upload_ms, warm_ms, total_ms; /* 作成時の内訳: ファイルの読み込みとたたみ込み、転送、試運転、合計 */
  double device_ms;                  /* このうちデバイスとシェーダーの用意 (同じプロセスで先に作ったものがあれば 0) */
  int32_t shared;                    /* デバイスを同じプロセスの DiT・テキスト側と共用しているか */
  char adapter[128];
} irn_dx_dec_info;

/* 直近の irn_dx_dec_decode の内訳 [ms] */
typedef struct irn_dx_dec_timing {
  double upload_ms, enqueue_ms, sync_ms, copy_ms;
  int32_t runs; /* 分けた数 */
} irn_dx_dec_timing;

IRN_DX_API void irn_dx_dec_config_init(irn_dx_dec_config* c);
IRN_DX_API int irn_dx_dec_create(const irn_dx_dec_config* c, irn_dx_dec** out);
IRN_DX_API int irn_dx_dec_get_info(const irn_dx_dec* d, irn_dx_dec_info* info);
IRN_DX_API int irn_dx_dec_get_timing(const irn_dx_dec* d, irn_dx_dec_timing* t);
/* z: ホストの [frames][latent_dim] float32、audio: frames * hop サンプル (audio_cap は容量)。
   GPU の完了を待ってから返る (呼び出しは内部で直列化される)。 */
IRN_DX_API int irn_dx_dec_decode(irn_dx_dec* d, const float* z, int32_t frames, float* audio, int64_t audio_cap);
/* z_buf: irn_dx_dit_latent_handle が返すデバイス上のバッファ (float32 [frames][latent_dim])。同じプロセスの同じ
   D3D12 デバイスのもの (irn_dx.dll の中では必ずそうなる)。コピーせずに読む。audio はホスト。 */
IRN_DX_API int irn_dx_dec_decode_device(irn_dx_dec* d, void* z_buf, int32_t frames, float* audio, int64_t audio_cap);
/* ストリーミング: irn_dx_dec_decode と同じ波形を先頭から順に返す。
   irn_dx_dec_stream_begin で始め (z は戻った後は参照しない)、irn_dx_dec_stream_read が次のブロックを書いて
   サンプル数を返す (終わりは 0、エラーは負)。1 ブロックの計算は irn_dx_dec_stream_read の中で行い、完了を待つ。ブロックの大きさは最初が stream_first フレーム、以後は倍々で窓まで。
   audio_cap は irn_dx_dec_stream_next の値以上が必要 (window * hop あれば必ず足りる)。 */
IRN_DX_API int irn_dx_dec_stream_begin(irn_dx_dec* d, const float* z, int32_t frames);
IRN_DX_API int64_t irn_dx_dec_stream_next(const irn_dx_dec* d);
IRN_DX_API int64_t irn_dx_dec_stream_read(irn_dx_dec* d, float* audio, int64_t audio_cap);
/* 調査用 (profile = 1): 層の種類ごとの累計を文字列で返す (戻り値は書いた長さ) */
IRN_DX_API int irn_dx_dec_report(irn_dx_dec* d, char* buf, int32_t cap);
IRN_DX_API void irn_dx_dec_profile_reset(irn_dx_dec* d);
/* 専用 GPU メモリ [MiB]: このプロセスの今の使用量と、OS が与えている予算 */
IRN_DX_API int irn_dx_dec_gpu_memory(irn_dx_dec* d, double* used_mib, double* budget_mib);
IRN_DX_API const char* irn_dx_dec_last_error(void);
IRN_DX_API void irn_dx_dec_destroy(irn_dx_dec* d);

#ifdef __cplusplus
}
#endif
#endif
