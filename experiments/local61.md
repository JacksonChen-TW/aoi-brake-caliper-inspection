# V6.1 卡鉗局部紋理實驗

比較 V6.0 留折 LoRA 預測、獨立紋理模型與固定融合策略。此版沿用舊預測，沒有重訓 Transformer。需要 Python、Pillow、NumPy、SciPy、joblib、scikit-learn 1.8.0。只載入可信的 joblib 檔案。

## 重現

將 AOI_V59_probes.zip 解壓至 p，旁邊放 AOI_V60.csv。從根目錄執行以下指令。訓練及摘要輸出需使用新路徑。

```bash
python p/experiments/probe_archive.py p restored
cp -r p/crops restored/crops
python experiments/local61.py restored AOI_V60.csv rerun
python experiments/summary61.py rerun/results.csv summary.csv
python experiments/predict61.py rerun/fold0.joblib restored/images/001_00.png restored/masks/001_00.png
```

預測新照片需裁切後的原圖與同大小工件遮罩（白前景）。傳入 --centers "231,268 360,212 434,249" 可測融合，實際使用時請代入該照片 V6.0 LoRA 的前三個中心。座標使用等比例縮放、置中補邊的 518 方形畫布。原實驗只使用對應底圖留出折的模型。報告的 JPEG 僅供查閱，重跑請使用無損影像。

## 方法與限制

以原始裁切影像每 8 像素取一次樣，保留 17 × 17 前景內部視窗，使用 3、9 像素平滑殘差、17 與 45 像素局部統計及四方向差分。每折僅用其他 20 張底圖衍生的 400 例訓練 48 棵 ExtraTrees。正樣本中心距合成中心兩軸均不超過 3 單位，負樣本取原圖同位置及合成圖遠處 80 點。原圖可能有未標註缺陷。推論只讀單張圖與遮罩，融合額外讀取既有候選框。

融合保留 LoRA 前三框，依紋理分數補到最多六框，新增框與已有框至少一軸中心差大於 72。合成中心落在框中心水平與垂直 ±36 內即命中。摘要 gained、lost 比較同方法合成前後，wins_vs_lora、losses_vs_lora 比較合成後各方法和 LoRA。相同底圖不跨折，仍可能有同一工件不同拍攝面。反覆使用同批合成案例，只供開發。亮區分組依底圖亮度，無法證明過曝或反光。實際驗證需另備獨立工件編號與品管標註。
