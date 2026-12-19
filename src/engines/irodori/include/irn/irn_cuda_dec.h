/* irodori: DACVAE デコーダ (潜在表現 -> 波形) の CUDA 版 C API (cuBLAS + 自前のカーネル。TensorRT なし)。
   libirn_cuda.so に入る。CPU 版 (irn.h の irn_decode / irn_stream_*)と同じ入出力。
   fp32 のみ (TF32 も使わない)。長さごとに作り直すものは無い。 */
#ifndef IRN_CUDA_DEC_H
#define IRN_CUDA_DEC_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define IRN_CUDA_DEC_API __attribute__((visibility("default")))
#else
#define IRN_CUDA_DEC_API
#endif

enum { IRN_CUDA_DEC_OK = 0, IRN_CUDA_DEC_ERR_ARG = -1, IRN_CUDA_DEC_ERR_LOAD = -2, IRN_CUDA_DEC_ERR_RUN = -3 };

typedef struct irn_cuda_dec irn_cuda_dec;

typedef struct irn_cuda_dec_config {
  uint32_t struct_size;     /* sizeof(irn_cuda_dec_config)。irn_cuda_dec_config_init が入れる */
  const char* weights_path; /* DACVAE の weights.pth (直接読む。ファイル内のコードは実行しない) */
  int32_t max_frames;       /* 1 発話の最長フレーム数 (既定 1500 = 60 秒) */
  int32_t window;           /* 1 回の計算で扱う最長フレーム数。長い発話は分ける。作業用メモリはこれで決まる */
  int32_t stream_first;     /* ストリーミングの最初のブロックのフレーム数 (既定 25 = 1 秒。以後は倍々) */
  float tap_ratio;          /* k=7 の畳み込み: 列数 < tap_ratio * Cout ならタップごとの sgemm、それ以外は位相ごと */
  float up_ratio;           /* 転置畳み込み: 入力の列数 < up_ratio * Cin なら入力 1 列ずつの sgemm */
  int32_t preallocate;      /* 作業用のバッファを window の大きさで先に確保する (既定 1) */
  int32_t warmup;           /* 作成時に短い入力を流しておく (既定 1) */
  int32_t profile;          /* 調査用: 層の種類ごとの時間を測る (遅くなる)。irn_cuda_dec_report で読む */
} irn_cuda_dec_config;

typedef struct irn_cuda_dec_info {
  int32_t sample_rate, hop, latent_dim, max_frames;
  int32_t window, halo;              /* 窓と、窓の片側の余白 (受容野) [フレーム] */
  int64_t weight_bytes, work_bytes;  /* デバイス上の重みと作業用バッファ (今の確保量) */
  double weights_ms, upload_ms, warm_ms, total_ms; /* 作成時の内訳: ファイルの読み込みとたたみ込み、転送、試運転、合計 */
} irn_cuda_dec_info;

/* 直近の irn_cuda_dec_decode の内訳 [ms] */
typedef struct irn_cuda_dec_timing {
  double upload_ms, enqueue_ms, sync_ms, copy_ms;
  int32_t runs; /* 分けた数 */
} irn_cuda_dec_timing;

IRN_CUDA_DEC_API void irn_cuda_dec_config_init(irn_cuda_dec_config* c);
IRN_CUDA_DEC_API int irn_cuda_dec_create(const irn_cuda_dec_config* c, irn_cuda_dec** out);
IRN_CUDA_DEC_API int irn_cuda_dec_get_info(const irn_cuda_dec* d, irn_cuda_dec_info* info);
IRN_CUDA_DEC_API int irn_cuda_dec_get_timing(const irn_cuda_dec* d, irn_cuda_dec_timing* t);
/* z: ホストの [frames][latent_dim] float32、audio: frames * hop サンプル (audio_cap は容量)。
   GPU の完了を待ってから返る。同じデコーダへの呼び出しを重ねないこと。 */
IRN_CUDA_DEC_API int irn_cuda_dec_decode(irn_cuda_dec* d, const float* z, int32_t frames, float* audio, int64_t audio_cap);
/* z_dev: デバイス (GPU) 上の [frames][latent_dim] float32。同じプロセスの同じ CUDA コンテキスト (プライマリ) の
   メモリで、内容が確定している (書き込んだストリームを同期済み) こと。コピーせずに読む。audio はホスト。 */
IRN_CUDA_DEC_API int irn_cuda_dec_decode_device(irn_cuda_dec* d, const void* z_dev, int32_t frames, float* audio,
                                                int64_t audio_cap);
/* ストリーミング: irn_cuda_dec_decode と同じ波形を先頭から順に返す。
   irn_cuda_dec_stream_begin で始め (z は戻った後は参照しない)、irn_cuda_dec_stream_read が次のブロックを書いて
   サンプル数を返す (終わりは 0、エラーは負)。ブロックの大きさは最初が stream_first フレーム、以後は倍々で窓まで。
   audio_cap は irn_cuda_dec_stream_next の値以上が必要 (window * hop あれば必ず足りる)。 */
IRN_CUDA_DEC_API int irn_cuda_dec_stream_begin(irn_cuda_dec* d, const float* z, int32_t frames);
IRN_CUDA_DEC_API int64_t irn_cuda_dec_stream_next(const irn_cuda_dec* d);
IRN_CUDA_DEC_API int64_t irn_cuda_dec_stream_read(irn_cuda_dec* d, float* audio, int64_t audio_cap);
/* 調査用 (profile = 1): 層の種類ごとの累計を文字列で返す (戻り値は書いた長さ) */
IRN_CUDA_DEC_API int irn_cuda_dec_report(irn_cuda_dec* d, char* buf, int32_t cap);
IRN_CUDA_DEC_API void irn_cuda_dec_profile_reset(irn_cuda_dec* d);
IRN_CUDA_DEC_API const char* irn_cuda_dec_last_error(void);
IRN_CUDA_DEC_API void irn_cuda_dec_destroy(irn_cuda_dec* d);

#ifdef __cplusplus
}
#endif
#endif
