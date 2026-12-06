"""
批次把資料夾內所有影片檔、錄音檔轉成同名 .srt 字幕
模型：Qwen3-ASR-1.7B（辨識）+ Qwen3-ForcedAligner-0.6B（時間軸）
輸出：繁體中文（台灣用語）+ 英文原文，醫學情境（西醫、中醫）

用法：
    python qwen_asr_srt.py                 （不給路徑＝掃描本程式所在資料夾）
    python qwen_asr_srt.py "C:\\某資料夾" --overwrite
可選：在影片資料夾或程式資料夾放 hotwords.txt（一行一個詞，例如 vancomycin、蜂窩性組織炎），會加進辨識提示
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gc
import types
import datetime
import faulthandler
import traceback

# ---- 把所有輸出同時寫進 run_log.txt，視窗被關掉也查得到原因 ----
_LOG = open(Path(__file__).resolve().parent / "run_log.txt", "a", encoding="utf-8", buffering=1)


class _Tee:
    def __init__(self, stream):
        self.stream = stream

    def write(self, s):
        try:
            self.stream.write(s)
        except Exception:
            pass
        _LOG.write(s)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass
        _LOG.flush()


sys.stdout = _Tee(sys.stdout)
sys.stderr = _Tee(sys.stderr)
faulthandler.enable(_LOG)
print(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  python {sys.version.split()[0]} =====")

import numpy as np


def _install_stubs():
    """
    qwen-asr 在最上層 import librosa 和 nagisa，但 Windows Arm64 上：
      - librosa 依賴 soxr，沒有 win_arm64 wheel
      - nagisa（日文斷詞）依賴 DyNet，沒有 win_arm64 wheel
    本腳本自己用 ffmpeg 轉好 16kHz，不會用到 librosa；不處理日文，不會用到 nagisa。
    有裝真的套件就用真的，沒有就放替身。
    """
    try:
        import librosa  # noqa: F401
    except Exception:
        m = types.ModuleType("librosa")

        def _load(*a, **k):
            raise RuntimeError("librosa 未安裝：請傳入 16kHz numpy 陣列")

        def _resample(y, orig_sr, target_sr, **k):
            n = int(round(len(y) * target_sr / orig_sr))
            return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)

        m.load, m.resample = _load, _resample
        sys.modules["librosa"] = m
    try:
        import nagisa  # noqa: F401
    except Exception:
        m = types.ModuleType("nagisa")

        def _tagging(*a, **k):
            raise RuntimeError("nagisa 未安裝：不支援日文時間軸")

        m.tagging = _tagging
        sys.modules["nagisa"] = m


import torch  # noqa: E402
import transformers  # noqa: E402,F401  先載入，避免它偵測到替身模組

_install_stubs()

from opencc import OpenCC  # noqa: E402
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner  # noqa: E402

SR = 16000
HERE = Path(__file__).resolve().parent
LOCAL_ASR = HERE / "models" / "Qwen3-ASR-1.7B"
LOCAL_ALIGNER = HERE / "models" / "Qwen3-ForcedAligner-0.6B"

BASE_CONTEXT = (
    "這是臺灣的醫學課程或臨床教學錄影（西醫或中醫），講者以繁體中文為主，夾雜英文醫學名詞。"
    "請以繁體中文轉寫，英文醫學名詞、藥名、縮寫保留英文原文；"
    "中醫的方劑、中藥、穴位、經絡、證型、脈象、舌象名稱使用正確的繁體中文用字。"
    "常見內容：感染科、抗生素、病原菌、理學檢查、實驗室檢查、影像判讀、臨床診斷與治療；"
    "中醫基礎理論、中醫診斷學、方劑學、中藥學、針灸學、傷寒論、金匱要略、溫病學、辨證論治。"
)

# 斷句參數
MAX_CHARS = 22        # 每條字幕最多字數（中文字算 1，英文單字算其字母數/2）
SOFT_BREAK_CHARS = 12 # 超過這個長度遇到逗號就斷
MAX_DUR = 6.0         # 每條字幕最長秒數
GAP_BREAK = 0.8       # 字與字間隔超過幾秒就斷
MEDIA_EXTS = {
    # 影片
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mts", ".3gp",
    # 錄音
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".amr",
}
HARD_PUNCT = "。！？!?；;…"
SOFT_PUNCT = "，,、：:"


_ST_DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
}


_ST_CACHE = {}


def _read_st(path):
    path = str(path)
    if path not in _ST_CACHE:
        import json
        import struct
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            data = bytearray(fh.read())
        _ST_CACHE[path] = (header, data)
    return _ST_CACHE[path]


class _PlainSlice:
    def __init__(self, info, data):
        self.info, self.data = info, data

    def get_dtype(self):
        return self.info["dtype"]

    def get_shape(self):
        return list(self.info["shape"])

    def _tensor(self):
        dt = _ST_DTYPES[self.info["dtype"]]
        shape = self.info["shape"]
        a, _ = self.info["data_offsets"]
        numel = 1
        for d in shape:
            numel *= d
        if numel == 0:
            return torch.empty(shape, dtype=dt)
        return torch.frombuffer(self.data, dtype=dt, count=numel, offset=a).view(shape)

    def __getitem__(self, idx):
        return self._tensor()[idx]


class PlainSafeOpen:
    """
    取代 safetensors.safe_open（transformers 載模型時用）。
    RTX Spark（Windows Arm64）上 torch 2.15 + safetensors 的 mmap 讀法會 access violation 當掉，
    這裡改成整個檔讀進記憶體，再用 torch.frombuffer 取出張量。
    """

    def __init__(self, filename, framework="pt", device="cpu"):
        self.header, self.data = _read_st(filename)
        self.device = device

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def metadata(self):
        return self.header.get("__metadata__")

    def keys(self):
        return [k for k in self.header if k != "__metadata__"]

    def get_slice(self, name):
        return _PlainSlice(self.header[name], self.data)

    def get_tensor(self, name):
        t = self.get_slice(name)._tensor()
        if self.device not in (None, "cpu"):
            t = t.to(self.device)
        return t


def _patch_safetensors():
    import transformers.modeling_utils as mu
    mu.safe_open = PlainSafeOpen


def extract_audio(src: Path) -> np.ndarray:
    """ffmpeg 直接抽 16kHz 單聲道 PCM 到記憶體，不留暫存檔"""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def build_pieces(text: str, items) -> list:
    """
    對齊器回傳的 token 沒有標點，這裡把原文標點/空白補回去。
    回傳 [(顯示文字, start, end), ...]
    """
    pieces = []
    cursor = 0
    for it in items:
        tok = it.text
        if not tok:
            continue
        pos = text.find(tok, cursor)
        if pos == -1:  # 找不到就退而求其次，只放 token 本身
            pieces.append((tok, it.start_time, it.end_time))
            continue
        gap = text[cursor:pos]  # 兩個 token 中間的標點/空白，接到前一塊
        if gap and pieces:
            s, a, b = pieces[-1]
            pieces[-1] = (s + gap, a, b)
        pieces.append((tok, it.start_time, it.end_time))
        cursor = pos + len(tok)
    # 結尾剩下的標點接到最後一塊
    if pieces and cursor < len(text):
        s, a, b = pieces[-1]
        pieces[-1] = (s + text[cursor:], a, b)
    return pieces


def visual_len(s: str) -> float:
    n = 0.0
    for ch in s:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            n += 1
        elif ch.strip():
            n += 0.5
    return n


def group_cues(pieces: list) -> list:
    cues = []
    buf, start, end = "", None, None
    prev_end = None

    def flush():
        nonlocal buf, start, end
        t = buf.strip()
        t = t.rstrip("，,、")  # 句尾逗號拿掉，看起來比較乾淨
        if t:
            cues.append((start, end, t))
        buf, start, end = "", None, None

    for s, a, b in pieces:
        if buf and prev_end is not None and a - prev_end > GAP_BREAK:
            flush()
        if start is None:
            start = a
            s = s.lstrip()
        buf += s
        end = b
        prev_end = b
        stripped = s.rstrip()
        last = stripped[-1:] if stripped else ""
        L = visual_len(buf)
        if (
            last in HARD_PUNCT
            or (last in SOFT_PUNCT and L >= SOFT_BREAK_CHARS)
            or L >= MAX_CHARS
            or (end - start) >= MAX_DUR
        ):
            flush()
    flush()

    # 避免字幕重疊或長度為 0
    fixed = []
    for i, (a, b, t) in enumerate(cues):
        if b <= a:
            b = a + 0.3
        if i + 1 < len(cues) and b > cues[i + 1][0]:
            b = cues[i + 1][0]
        fixed.append((a, b, t))
    return fixed


def ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path: Path, cues: list):
    lines = []
    for i, (a, b, t) in enumerate(cues, 1):
        lines += [str(i), f"{ts(a)} --> {ts(b)}", t, ""]
    path.write_text("\n".join(lines), encoding="utf-8-sig")  # 加 BOM，Windows 播放器較不會亂碼


def tidy_mixed(t: str) -> str:
    """中英之間補一個空格（台灣常見排版），去掉多餘空白"""
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", t)
    t = re.sub(r"([A-Za-z0-9])([\u4e00-\u9fff])", r"\1 \2", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(Path(__file__).resolve().parent),
                    help="要掃描的資料夾（只看這一層），預設是本程式所在資料夾")
    ap.add_argument("--overwrite", action="store_true", help="已有 srt 也重做")
    ap.add_argument("--language", default="auto",
                    help="auto（自動，適合中英夾雜）或 Chinese / English")
    ap.add_argument("--model", default=str(LOCAL_ASR) if LOCAL_ASR.exists() else "Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--aligner", default=str(LOCAL_ALIGNER) if LOCAL_ALIGNER.exists() else "Qwen/Qwen3-ForcedAligner-0.6B")
    ap.add_argument("--allow-cpu", action="store_true", help="抓不到 GPU 時允許用 CPU（預設直接停止）")
    ap.add_argument("--batch", type=int, default=8, help="一次送幾段音訊，記憶體不夠就調小")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"找不到資料夾：{folder}")
    if shutil.which("ffmpeg") is None:
        sys.exit("找不到 ffmpeg，請先安裝並加入 PATH")

    media = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS)
    todo = [p for p in media if args.overwrite or not p.with_suffix(".srt").exists()]
    print(f"掃描：{folder}")
    print(f"共 {len(media)} 個影片／錄音檔，要處理 {len(todo)} 個（已有同名 .srt 的略過）")
    if not todo:
        return

    context = BASE_CONTEXT
    hw = folder / "hotwords.txt"
    if not hw.exists():
        hw = HERE / "hotwords.txt"
    if hw.exists():
        words = [w.strip() for w in hw.read_text(encoding="utf-8").splitlines() if w.strip()]
        if words:
            context += " 可能出現的專有名詞：" + "、".join(words)
            print(f"讀入 {len(words)} 個 hotwords")

    if torch.cuda.is_available():
        device, dtype = "cuda:0", torch.bfloat16
        print(f"GPU：{torch.cuda.get_device_name(0)}（torch {torch.__version__}）")
    elif args.allow_cpu:
        device, dtype = "cpu", torch.bfloat16
        print("警告：沒有偵測到 CUDA，依 --allow-cpu 改用 CPU，會非常慢")
    else:
        sys.exit("錯誤：PyTorch 抓不到 GPU（torch.cuda.is_available() = False）。"
                 "請確認 RTX Spark 驅動、CUDA Toolkit 13.4.2+，並重跑 setup.cmd。"
                 "真的要用 CPU 請加 --allow-cpu")

    # 先載 ASR、再載對齊模型，一次只在記憶體放一份權重
    _patch_safetensors()
    print("讀取 ASR 模型...", flush=True)
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=args.batch,
        max_new_tokens=2048,  # 有時間軸時每段最長 180 秒，留足 token
    )
    _ST_CACHE.clear()
    gc.collect()
    print("讀取對齊模型...", flush=True)
    model.forced_aligner = Qwen3ForcedAligner.from_pretrained(
        args.aligner,
        dtype=dtype,
        device_map=device,
    )
    _ST_CACHE.clear()
    gc.collect()
    if device.startswith("cuda"):
        p = next(model.model.parameters())
        print(f"模型位置：{p.device}，精度 {p.dtype}，GPU 記憶體已用 {torch.cuda.memory_allocated()/2**30:.1f} GB")
    cc = OpenCC("s2twp")  # 簡→繁（台灣用語）；英文不受影響
    lang = None if args.language.lower() == "auto" else args.language

    for i, mp4 in enumerate(todo, 1):
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {mp4.name}", flush=True)
        try:
            wav = extract_audio(mp4)  # 影片或錄音都可以
            dur = len(wav) / SR
            if dur < 0.5:
                print("  音訊太短或沒有音軌，略過")
                continue
            r = model.transcribe(
                audio=(wav, SR),
                context=context,
                language=lang,
                return_time_stamps=True,
            )[0]
            if not r.text.strip() or r.time_stamps is None:
                print("  沒有辨識出內容，略過")
                continue
            pieces = build_pieces(r.text, r.time_stamps.items)
            cues = [(a, b, tidy_mixed(cc.convert(t))) for a, b, t in group_cues(pieces)]
            out = mp4.with_suffix(".srt")
            write_srt(out, cues)
            el = time.time() - t0
            print(f"  完成：{len(cues)} 條字幕，音訊 {dur/60:.1f} 分，耗時 {el:.0f} 秒"
                  f"（RTF {el/dur:.3f}），語言 {r.language}")
        except subprocess.CalledProcessError as e:
            print(f"  ffmpeg 失敗：{e.stderr.decode(errors='ignore')[:300]}")
        except Exception as e:
            print(f"  失敗：{type(e).__name__}: {e}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        raise
