# V6.0 ｜ DINOv2 卡鉗局部定位實驗

目標是比較固定特徵與最後一層 MLP fc2 的 rank-4 LoRA。在兩組中都訓練線性分類頭，使用同一個 392 × 280 輸入、資料分組與損失。兩組分別有 385、8065 個可訓練參數。凍結部分只算一次，快取半精度特徵，訓練時轉回 float32。

## 離線執行

使用專案 Python 環境，需 torch、transformers、safetensors、numpy、Pillow、opencv-python。另備本機 Hugging Face 格式 facebook/dinov2-small 權重及設定。從專案根目錄執行，輸出路徑應為新路徑。

```bash
export PYTHONPATH=experiments:src
python experiments/adapter_features.py synth59 crops masks dinov2-small f60
python experiments/adapter_train.py synth59 f60 masks out60
python experiments/adapter_metrics.py synth59 out60 out60/metrics.csv
python experiments/adapter_predict.py dinov2-small out60/lora_0.safetensors crop.png mask.png preview.png
```

synth59 使用 V5.9 的 cases.csv、images、masks 和 targets。crops 和 masks 放對應底圖與工件遮罩。推論只需一張橫向裁切工件圖和對齊的白前景黑背景遮罩。檢視原實驗時依 groups.csv 選該底圖留出的折號。單張推論產生 518 方形預覽，列印中心座標與排序分數，分數未校準為機率。

## 驗證設計

25 張重建底圖，每張 20 例。按底圖分五折，每折訓練 400 例、留出 100 例。每例取變動最多的區塊、原圖同位置與八個未變動區塊，聯合二元分類與成對排序損失。AdamW 學習率 0.002，批次 40，共 10 輪。對照區塊未經品管確認，可能含有真實缺陷。

results.csv 的 rank 為首次框到合成中心的名次，0 代表未命中。中心在候選框中心水平及垂直各 ±36 px 內即命中。比較加入合成外觀前後的新增與失去，另看前 1、3、6 框。metrics.csv 的 gain_rate 分母為原先未命中數，distance 是有候選框案例的最近中心距離中位數。

同一工件可能有多張照片。這是同一套合成器上的開發驗證，無法估計實際工件漏檢或誤報。V5.9 使用不同解析度與良品參考，只供背景比較。實地測試應先固定模型與框數，以品管標註、獨立工件和新拍攝批次評估。

## 本次結果

| 方法 | 前 1 框 | 前 3 框 | 前 6 框 | 前 6 框新增 / 失去 |
|---|---:|---:|---:|---:|
| 固定特徵＋線性頭 | 152 | 248 | 320 | 96 / 4 |
| LoRA＋線性頭 | 147 | 258 | 321 | 107 / 6 |

每欄命中數以 500 例計。前 3 框各折差異為 +7、+2、−2、+3、0。前 6 框兩組的刮痕皆只命中 55/100，下一輪優先以真實刮痕驗證。
