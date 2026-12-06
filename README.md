# Qwen-ASR-for-Med-Courses

醫學課程影片／錄音批次轉 SRT 字幕

把資料夾裡的影片檔、錄音檔批次轉成同名 `.srt` 字幕。針對臺灣醫學課程（西醫、中醫）、臨床教學錄影調整：輸出繁體中文（台灣用語），英文醫學名詞、藥名、縮寫保留原文。

| 項目 | 內容 |
|---|---|
| 語音辨識 | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) |
| 時間軸對齊 | [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) |
| 簡轉繁 | OpenCC `s2twp`（台灣用語） |
| 目標平台 | Windows on Arm（ASUS ProArt P16 RTX Spark）+ NVIDIA GPU |

## 適用範圍

本工具只針對以下兩種語音設計：

| 語音內容 | 支援 |
|---|---|
| 繁體中文 | ✅ |
| 繁體中文 + 少量英文單字（醫學名詞、藥名、縮寫） | ✅ |
| 純英文、以英文為主 | ❌ 未針對調整（辨識提示是中文醫學情境） |
| 日文 | ❌ 沒有時間軸（Windows ARM64 缺 `nagisa`） |
| 其他語言 | ❌ 未測試 |

## 系統需求

- Windows ARM64 + NVIDIA RTX Spark 驅動 617.21 以上、CUDA Toolkit 13.4.2 以上（已實測 13.5 可正常執行）
- 原生 ARM64 Python 3.15（已實測 3.15.2；從 python.org 下載 Windows ARM64 版）
- ffmpeg（`setup.cmd` 會用 winget 自動安裝）
- 硬碟空間：模型約 3.6 GB

## 安裝

雙擊 `setup.cmd`，它會依序完成：

| 步驟 | 內容 |
|---|---|
| 0 | 確認 `nvidia-smi` 存在（沒有 GPU 驅動就停止） |
| 1 | 找原生 ARM64 Python 3.15 |
| 2 | 檢查 ffmpeg，沒有就用 winget 安裝 `Gyan.FFmpeg` |
| 3 | 建立 `.venv` 虛擬環境 |
| 4 | 從 NVIDIA 索引安裝 CUDA 版 PyTorch`2.15.0+cu134` |
| 5 | 安裝 `requirements.txt`，再以 `--no-deps` 安裝 `qwen-asr` |
| 6 | 跑一次 GPU 矩陣運算測試，下載兩個模型到 `models/` |

## 使用

### 雙擊執行

1. 把影片或錄音檔放在 `run.cmd` 同一個資料夾
2. 雙擊 `run.cmd`
3. 字幕會輸出成同名 `.srt`，放在原檔旁邊

只掃描這一層，不進子資料夾。已經有同名 `.srt` 的檔案會略過。

### 命令列

```cmd
.venv\Scripts\python.exe qwen_asr_srt.py "C:\某資料夾" --overwrite
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `folder` | 程式所在資料夾 | 要掃描的資料夾 |
| `--overwrite` | 關 | 已有 `.srt` 也重做 |
| `--language` | `auto` | `auto`（適合中英夾雜）、`Chinese`、`English` |
| `--model` | `models/Qwen3-ASR-1.7B` | ASR 模型路徑或 Hugging Face ID |
| `--aligner` | `models/Qwen3-ForcedAligner-0.6B` | 對齊模型路徑或 Hugging Face ID |
| `--batch` | `8` | 一次送幾段音訊，記憶體不夠就調小 |
| `--allow-cpu` | 關 | 抓不到 GPU 時改用 CPU（非常慢） |

### 支援格式

| 類型 | 副檔名 |
|---|---|
| 影片 | `.mp4` `.mkv` `.mov` `.avi` `.webm` `.m4v` `.wmv` `.flv` `.ts` `.mts` `.3gp` |
| 錄音 | `.mp3` `.wav` `.m4a` `.aac` `.flac` `.ogg` `.opus` `.wma` `.amr` |

## 轉檔速度

實測環境：ASUS ProArt P16 RTX Spark（NVIDIA RTX Spark N1X GPU）、torch `2.15.0+cu134`、bfloat16、`--batch 8`。素材是 21 部醫學課程錄影，每部 16 到 68 分鐘，語言都辨識為中文。

| 項目 | 數字 |
|---|---|
| 音訊總長 | 987.5 分（約 16.5 小時） |
| 總耗時 | 4,361 秒（約 73 分） |
| 平均 RTF | 0.074（約 13.6 倍速） |
| 平均 RTF（排除安靜模式的 2 部） | 0.065（約 15.3 倍速） |
| RTF 中位數 | 0.062 |
| RTF 範圍 | 0.048 – 0.157（0.126、0.157 是設定成「安靜模式」測到的） |
| 1 小時課程 | 一般約 3 到 5 分鐘 |
| 模型載入 | ASR 模型約 7 秒，只在開頭載一次 |
| GPU 記憶體 | 兩個模型載完約 5.5 GB |

RTF（Real-Time Factor，即時率）＝處理耗時 ÷ 音訊長度，越小越快。0.1 代表 10 分鐘的音訊要 1 分鐘處理。

估算轉檔時間：

```text
影片或錄音時長 × RTF ＝ 轉檔時間
```

例：50 分鐘的課程 × 0.07 ＝ 3.5 分鐘。

| 課程長度 | RTF 0.05 | RTF 0.07 | RTF 0.10 |
|---|---|---|---|
| 20 分鐘 | 1 分 | 1.4 分 | 2 分 |
| 50 分鐘 | 2.5 分 | 3.5 分 | 5 分 |
| 60 分鐘 | 3 分 | 4.2 分 | 6 分 |

注意：

- 耗時從 ffmpeg 抽音訊開始算到 `.srt` 寫完，包含辨識和時間軸對齊
- 同樣長度的影片，速度可能差到 2 倍以上（這批有 2 部 RTF 超過 0.12，都是設定成「安靜模式」測到的）
- 上面數字只代表這台機器；其他 GPU、`--batch` 設定、`--allow-cpu` 都要自己實測，CPU 會慢很多
- 每部影片的 RTF 會寫在 `run_log.txt` 的「完成」那一行

## 提高專有名詞辨識率：hotwords.txt

專案沒有附 `hotwords.txt`，要用的話請自己建立：

1. 用記事本新增一個純文字檔，存成 `hotwords.txt`（編碼選 UTF-8）
2. 一行一個詞
3. 放在影片資料夾（優先）或程式資料夾

程式會先找影片資料夾，找不到再找程式資料夾，兩邊都沒有就只用內建的辨識提示。讀到的詞會加進辨識提示，執行時會顯示「讀入 N 個 hotwords」。範例：

```text
vancomycin
蜂窩性組織炎
MRSA
小柴胡湯
黃耆
足三里
肝鬱脾虛
弦脈
```

中醫課程常見的方劑、中藥、穴位、證型、脈象，同音字多，建議放進 `hotwords.txt`。

## 修改內建辨識提示

內建提示寫在 `qwen_asr_srt.py` 開頭的 `BASE_CONTEXT`（約第 104 行），目前內容涵蓋西醫和中醫課程。要換成其他科別或課程，直接改這段文字：

```python
BASE_CONTEXT = (
    "這是臺灣的醫學課程或臨床教學錄影（西醫或中醫），..."
    ...
)
```

| 要改的東西 | 改哪裡 |
|---|---|
| 所有課程都適用的情境、用字規則 | `BASE_CONTEXT` |
| 只有某個資料夾的課程才用到的專有名詞 | 該影片資料夾的 `hotwords.txt` |

`hotwords.txt` 的詞會接在 `BASE_CONTEXT` 後面一起送進模型。提示越長，轉檔可能越慢。

## 字幕斷句規則

可在 `qwen_asr_srt.py` 開頭調整：

| 參數 | 預設 | 說明 |
|---|---|---|
| `MAX_CHARS` | 22 | 每條字幕最多字數（中文 1 字算 1，英文字母算 0.5） |
| `SOFT_BREAK_CHARS` | 12 | 超過這個長度遇到逗號就斷 |
| `MAX_DUR` | 6.0 | 每條字幕最長秒數 |
| `GAP_BREAK` | 0.8 | 字與字之間停頓超過幾秒就斷 |

其他處理：句尾逗號拿掉、中英文之間補空格、輸出 UTF-8 BOM（Windows 播放器較不會亂碼）。

## Windows on Arm 相容性處理

| 問題 | 處理方式 |
|---|---|
| `librosa`（依賴 soxr）、`nagisa`（依賴 DyNet）沒有 win_arm64 wheel | 用替身模組取代；音訊由 ffmpeg 直接轉 16 kHz，不需要 librosa；不處理日文，不需要 nagisa |
| torch 2.15 + safetensors 的 mmap 讀取會 access violation 當掉 | 用 `PlainSafeOpen` 取代，整個權重檔讀進記憶體再用 `torch.frombuffer` 取出 |
| 記憶體占用 | 先載 ASR、再載對齊模型，每次載完清快取 |

## 檔案說明

| 檔案 | 說明 |
|---|---|
| `qwen_asr_srt.py` | 主程式 |
| `setup.cmd` | 一鍵安裝 |
| `run.cmd` | 一鍵轉字幕 |
| `requirements.txt` | Python 套件（torch 另外裝） |
| `run_log.txt` | 執行紀錄，視窗被關掉也能查原因（不進版控） |
| `models/` | 模型權重（不進版控，由 `setup.cmd` 下載） |

## 疑難排解

| 狀況 | 處理 |
|---|---|
| `.venv not found` | 先執行 `setup.cmd` |
| PyTorch 抓不到 GPU | 確認 NVIDIA 驅動 617.21+、CUDA Toolkit 13.4.2+，重跑 `setup.cmd` |
| 找不到 ffmpeg | 關掉視窗重跑 `setup.cmd`，或手動安裝 ffmpeg 並加入 PATH |
| 記憶體不足 | 調小 `--batch` |
| 視窗閃退 | 看 `run_log.txt` |
