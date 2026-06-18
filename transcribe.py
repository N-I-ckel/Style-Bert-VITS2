import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from torch.utils.data import Dataset
from tqdm import tqdm

from config import get_path_config
from style_bert_vits2.constants import Languages
from style_bert_vits2.logging import logger
from style_bert_vits2.utils.stdout_wrapper import SAFE_STDOUT


# faster-whisperは並列処理しても速度が向上しないので、単一モデルでループ処理する
def transcribe_with_faster_whisper(
    model: "WhisperModel",
    audio_file: Path,
    initial_prompt: Optional[str] = None,
    language: str = "ja",
    num_beams: int = 1,
    no_repeat_ngram_size: int = 10,
):
    segments, _ = model.transcribe(
        str(audio_file),
        beam_size=num_beams,
        language=language,
        initial_prompt=initial_prompt,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    texts = [segment.text for segment in segments]
    return "".join(texts)


# HF pipelineで進捗表示をするために必要なDatasetクラス
class StrListDataset(Dataset[str]):
    def __init__(self, original_list: list[str]) -> None:
        self.original_list = original_list

    def __len__(self) -> int:
        return len(self.original_list)

    def __getitem__(self, i: int) -> str:
        return self.original_list[i]


def _is_kotoba_whisper_v22(model_id: str) -> bool:
    """kotoba-whisper-v2.2 系モデルは独自カスタム pipeline (diarization+punctuation)
    を持つため別経路で処理する必要がある。"""
    mid = model_id.lower()
    return "kotoba-whisper-v2.2" in mid or "kotoba_whisper_v2.2" in mid


# HFのWhisperはファイルリストを与えるとバッチ処理ができて速い
def transcribe_files_with_hf_whisper(
    audio_files: list[Path],
    model_id: str,
    output_file: Path,
    initial_prompt: Optional[str] = None,
    language: str = "ja",
    batch_size: int = 16,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 10,
    device: str = "cuda",
    pbar: Optional[tqdm] = None,
    # ---- v2.2 専用追加パラメータ (model_id から自動検知時のみ作用) ----
    v22_chunk_length_s: int = 15,
    v22_add_punctuation: bool = True,
    v22_num_speakers: int = 1,
    v22_return_unique_speakers: bool = False,
) -> list[str]:
    import torch
    from transformers import pipeline

    # ----------------------------------------------------------------
    # kotoba-whisper-v2.2 path
    # ----------------------------------------------------------------
    # v2.2 は HF transformers の標準 Whisper pipeline ではなく、リポジトリ同梱の
    # custom pipeline (diarizers + punctuators 連結) を `trust_remote_code=True`
    # で読み込む。引数の渡し方が標準 Whisper と異なる:
    #   - chunk_length_s は pipeline() 構築時のみ
    #   - add_punctuation / num_speakers / return_unique_speakers は pipe(audio, **kw)
    #   - generate_kwargs / WhisperProcessor は不要
    #   - dataset イテレータ呼びはサポート外なので per-file ループに切り替え
    # 出力は dict で text キーに全話者連結済みテキストが入るので esd.list 互換。
    # ----------------------------------------------------------------
    if _is_kotoba_whisper_v22(model_id):
        logger.info(
            f"Detected kotoba-whisper-v2.2 family ({model_id}); using custom pipeline path."
        )
        model_kwargs: dict[str, Any] = {}
        if torch.cuda.is_available():
            # sdpa attn は v2.2 公式 README 推奨 (FlashAttention2 が無くても高速)
            model_kwargs["attn_implementation"] = "sdpa"

        pipe = pipeline(
            model=model_id,
            chunk_length_s=v22_chunk_length_s,
            batch_size=batch_size,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device=device,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
        )
        logger.info(
            f"Loaded v2.2 pipeline (chunk={v22_chunk_length_s}s, "
            f"add_punctuation={v22_add_punctuation}, num_speakers={v22_num_speakers})"
        )

        call_kwargs: dict[str, Any] = {
            "add_punctuation": v22_add_punctuation,
            "num_speakers": v22_num_speakers,
            "return_unique_speakers": v22_return_unique_speakers,
        }

        results: list[str] = []
        for file in audio_files:
            try:
                result = pipe(str(file), **call_kwargs)
            except Exception as e:
                logger.error(f"v2.2 pipe failed on {file.name}: {type(e).__name__}: {e}")
                # フォールバックで空テキストを出すと esd.list の行数が変わって
                # 下流 (preprocess_text) が壊れるので、wav 件数を維持しつつ空に。
                result = {"text": ""}

            # --- v2.2 text extraction -------------------------------------
            # kotoba-whisper-v2.2 の custom pipeline は単一話者でも plain "text"
            # キーを返さない。出力は {"chunks", "speaker_ids", "chunks/SPEAKER_xx",
            # "text/SPEAKER_xx"} 形式なので、話者別テキストを連結して取り出す。
            if isinstance(result, dict):
                # 1) 将来 plain "text" が来たら最優先
                text = (result.get("text") or "").strip()
                # 2) 無ければ text/SPEAKER_* を話者順に連結 (単一話者なら text/SPEAKER_00 のみ)
                if not text:
                    speaker_texts = [
                        (k, v)
                        for k, v in result.items()
                        if k.startswith("text/") and isinstance(v, str)
                    ]
                    if speaker_texts:
                        speaker_texts.sort(key=lambda kv: kv[0])
                        text = " ".join(
                            v.strip() for _, v in speaker_texts if v.strip()
                        )
                # 3) それも無ければ chunks の text を連結 (最終フォールバック)
                if not text and isinstance(result.get("chunks"), list):
                    text = "".join(
                        c.get("text", "")
                        for c in result["chunks"]
                        if isinstance(c, dict)
                    )
                if not text:
                    logger.warning(
                        f"v2.2 produced empty transcript for {file.name}"
                    )
            else:
                text = str(result)

            # v2.2 は initial_prompt を受け取らないので、prompt prefix 削除処理は不要。
            text = text.strip()
            # esd.list の パイプ区切り破壊防止
            text = text.replace("|", "｜")

            with open(output_file, "a", encoding="utf-8") as f:
                wav_rel_path = file.relative_to(input_dir)
                f.write(f"{wav_rel_path}|{model_name}|{language_id}|{text}\n")
            results.append(text)
            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()
        return results

    # ----------------------------------------------------------------
    # 標準 HF Whisper / kotoba-whisper-v2.0 / litagin-anime-whisper path
    # (オリジナル実装のまま、変更なし)
    # ----------------------------------------------------------------
    from transformers import WhisperProcessor

    processor: WhisperProcessor = WhisperProcessor.from_pretrained(model_id)
    generate_kwargs: dict[str, Any] = {
        "language": language,
        "do_sample": False,
        "num_beams": num_beams,
        "no_repeat_ngram_size": no_repeat_ngram_size,
    }
    logger.info(f"generate_kwargs: {generate_kwargs}, loading pipeline...")
    pipe = pipeline(
        model=model_id,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=batch_size,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device=device,
        trust_remote_code=True,
        # generate_kwargs=generate_kwargs,
    )
    logger.info("Loaded pipeline")
    if initial_prompt is not None:
        prompt_ids: torch.Tensor = pipe.tokenizer.get_prompt_ids(
            initial_prompt, return_tensors="pt"
        ).to(device)
        generate_kwargs["prompt_ids"] = prompt_ids

    dataset = StrListDataset([str(f) for f in audio_files])

    results: list[str] = []
    for whisper_result, file in zip(
        pipe(dataset, generate_kwargs=generate_kwargs), audio_files
    ):
        text: str = whisper_result["text"]
        # なぜかテキストの最初に" {initial_prompt}"が入るので、文字の最初からこれを削除する
        # cf. https://github.com/huggingface/transformers/issues/27594
        if text.startswith(f" {initial_prompt}"):
            text = text[len(f" {initial_prompt}") :]
        with open(output_file, "a", encoding="utf-8") as f:
            wav_rel_path = file.relative_to(input_dir)
            f.write(f"{wav_rel_path}|{model_name}|{language_id}|{text}\n")
        results.append(text)
        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--initial_prompt",
        type=str,
        default="こんにちは。元気、ですかー？ふふっ、私は……ちゃんと元気だよ！",
    )
    parser.add_argument(
        "--language", type=str, default="ja", choices=["ja", "en", "zh"]
    )
    parser.add_argument("--model", type=str, default="large-v3")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compute_type", type=str, default="bfloat16")
    parser.add_argument("--use_hf_whisper", action="store_true")
    parser.add_argument("--hf_repo_id", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=10)
    # ---- kotoba-whisper-v2.2 専用オプション (model_id から自動検知時のみ作用) ----
    parser.add_argument(
        "--v22_chunk_length_s", type=int, default=15,
        help="kotoba-whisper-v2.2: chunk length in seconds (default 15; longer wav may need larger)",
    )
    parser.add_argument(
        "--v22_no_punctuation", action="store_true",
        help="kotoba-whisper-v2.2: disable punctuator postprocess",
    )
    parser.add_argument(
        "--v22_num_speakers", type=int, default=1,
        help="kotoba-whisper-v2.2: speaker count hint (SBV2 dataset usage=1, dialogue=2-5)",
    )
    parser.add_argument(
        "--v22_return_unique_speakers", action="store_true",
        help="kotoba-whisper-v2.2: filter out duplicate speakers",
    )
    args = parser.parse_args()

    path_config = get_path_config()
    dataset_root = path_config.dataset_root

    model_name = str(args.model_name)

    input_dir = dataset_root / model_name / "raw"
    output_file = dataset_root / model_name / "esd.list"
    initial_prompt: str = args.initial_prompt
    initial_prompt = initial_prompt.strip('"')
    language: str = args.language
    device: str = args.device
    compute_type: str = args.compute_type
    batch_size: int = args.batch_size
    num_beams: int = args.num_beams
    no_repeat_ngram_size: int = args.no_repeat_ngram_size

    output_file.parent.mkdir(parents=True, exist_ok=True)

    wav_files = [f for f in input_dir.rglob("*.wav") if f.is_file()]
    wav_files = sorted(wav_files, key=lambda x: str(x))
    logger.info(f"Found {len(wav_files)} WAV files")
    if len(wav_files) == 0:
        logger.warning(f"No WAV files found in {input_dir}")
        sys.exit(1)

    if output_file.exists():
        logger.warning(f"{output_file} exists, backing up to {output_file}.bak")
        backup_path = output_file.with_name(output_file.name + ".bak")
        if backup_path.exists():
            logger.warning(f"{output_file}.bak exists, deleting...")
            backup_path.unlink()
        output_file.rename(backup_path)

    if language == "ja":
        language_id = Languages.JP.value
    elif language == "en":
        language_id = Languages.EN.value
    elif language == "zh":
        language_id = Languages.ZH.value
    else:
        raise ValueError(f"{language} is not supported.")

    if not args.use_hf_whisper:
        from faster_whisper import WhisperModel

        logger.info(
            f"Loading faster-whisper model ({args.model}) with compute_type={compute_type}"
        )
        try:
            model = WhisperModel(args.model, device=device, compute_type=compute_type)
        except ValueError as e:
            logger.warning(f"Failed to load model, so use `auto` compute_type: {e}")
            model = WhisperModel(args.model, device=device)
        for wav_file in tqdm(wav_files, file=SAFE_STDOUT, dynamic_ncols=True):
            text = transcribe_with_faster_whisper(
                model=model,
                audio_file=wav_file,
                initial_prompt=initial_prompt,
                language=language,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            wav_rel_path = wav_file.relative_to(input_dir)
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(f"{wav_rel_path}|{model_name}|{language_id}|{text}\n")
    else:
        model_id = args.hf_repo_id
        logger.info(f"Loading HF Whisper model ({model_id})")
        pbar = tqdm(total=len(wav_files), file=SAFE_STDOUT, dynamic_ncols=True)
        results = transcribe_files_with_hf_whisper(
            audio_files=wav_files,
            model_id=model_id,
            initial_prompt=initial_prompt,
            language=language,
            batch_size=batch_size,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            device=device,
            pbar=pbar,
            output_file=output_file,
            v22_chunk_length_s=args.v22_chunk_length_s,
            v22_add_punctuation=not args.v22_no_punctuation,
            v22_num_speakers=args.v22_num_speakers,
            v22_return_unique_speakers=args.v22_return_unique_speakers,
        )
        # with open(output_file, "w", encoding="utf-8") as f:
        #     for wav_file, text in zip(wav_files, results):
        #         wav_rel_path = wav_file.relative_to(input_dir)
        #         f.write(f"{wav_rel_path}|{model_name}|{language_id}|{text}\n")

    sys.exit(0)
