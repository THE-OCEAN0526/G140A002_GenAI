# 第一份作業 · 用文字描繪海岸

G140A002 ｜ 2026-12-22 ｜ WSL Linux

用同一段描述和 Seed 比較三個擴散模型。網頁與命令列共用 [pipeline.py](pipeline.py)，每次只保留一個模型。偵測到 CUDA 時使用 FP16，否則在 CPU 上使用 FP32。

## 驗證進度（2026-12-22 複測）

在 Ubuntu 24.04.5 的 WSL2 沙盒中，四個 Python 檔案編譯成功，兩項離線測試通過。PyTorch 未偵測到可用 CUDA。PyPI 與 Hugging Face 無法解析，尚缺 torchvision、accelerate、diffusers、gradio。Gradio 未啟動，HTTP 連線及模型生成均未通過，outputs/ 尚無成果。Colab CLI 0.8.1 已安裝，授權狀態未確認。

已比對 GitHub main 的 d3023ea 與本機同一提交，11 個檔案內容一致。[操作與耗時紀錄](20261222.md)

## 在 WSL 執行

從本作業目錄執行。已有 .venv 時略過建立步驟。這台機器的 uv 位於 ~/.hermes/bin。

```bash
export PATH="$HOME/.hermes/bin:$PATH"
uv venv --python python3 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest -v
python app.py
```

在瀏覽器開啟 http://127.0.0.1:7860 ，選模型後會自動更新步數及 CFG。按「生成並儲存」後檢視圖片與推論時間。Ctrl+C 結束。可加 --port 7861 或 --inbrowser。--share 會公開服務，預設關閉。

## 以 CLI 比較模型

```bash
python generate.py --list-models
python generate.py "a red lighthouse on a misty coast, watercolor" --seed 42 --steps 2
python generate.py "a red lighthouse on a misty coast, watercolor" --seed 42 --model segmind/tiny-sd --negative-prompt "text, blurry" --guidance-scale 7.5 --width 512 --height 512
python generate.py "a red lighthouse on a misty coast, watercolor" --seed 42 --model stable-diffusion-v1-5/stable-diffusion-v1-5
```

| 模型 | 預設步數 | CFG |
| --- | ---: | ---: |
| stabilityai/sd-turbo | 2 | 0 |
| segmind/tiny-sd | 15 | 7.5 |
| stable-diffusion-v1-5/stable-diffusion-v1-5 | 25 | 7.5 |

首次使用須連上 Hugging Face 下載權重。建議先用 Turbo 的 1–4 步。步數範圍 1–50，CFG 範圍 0–15，超過 1 才套用負向提示詞。寬高預設 512，各須為 256–1024 間的 8 倍數。Seed 預設 -1 表示隨機，固定值可用 0–4294967295。不同裝置或套件版本可能產生差異。

PNG 存在 [outputs/](outputs/)，檔名包含模型、實際 Seed 與隨機識別碼。顯示的推論秒數不含載入與存檔。發布前請檢查圖片內容。

## Colab 備案

在 [Google Colab](https://colab.research.google.com/) 上傳 [colab.ipynb](colab.ipynb)。程式已內嵌，不需要 GitHub 或 Drive。先選 CPU，逐格執行，將最後一格下載的 PNG 放回 outputs/。若要用 T4，先確認配額及費率，無法確認免費時不要建立。結束時刪除本次執行階段。

## 參考來源

參考 8wingflying 的[課程程式及 README](https://github.com/8wingflying/A888168_GenAI/tree/698f718759302ae358e6037dca462b79c3506064/diffuser_1_20261222)與[操作紀錄](https://github.com/8wingflying/A888168_GenAI/blob/698f718759302ae358e6037dca462b79c3506064/20261222.md)。沿用模型選擇與建議參數，自行實作共用驗證、延遲匯入、推論鎖、檔名與測試。
