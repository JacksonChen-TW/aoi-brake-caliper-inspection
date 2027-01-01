# V6.2 ｜ 卡鉗 Transformer 層別對照

本次以 25 張底圖產生的 500 個合成位置做開發評估，每張 20 例。沿用 V6.0 的五折，每折 20 張底圖訓練、5 張留出。相同實體工件的不同視角仍有可能跨折。尚未評估實際工件漏檢率和良品誤報率。

## 重跑方式

使用 Python 3.12、torch 2.7.1 CPU、transformers 4.48.3、numpy、Pillow、opencv-python-headless、safetensors。另備 facebook/dinov2-small 的 config.json 和 model.safetensors，放在 dino 目錄。權重 SHA256 為 ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1。將 AOI_V59_probes.zip 解壓至 p，根目錄放 AOI_V60.csv。使用新快取目錄，避免誤用舊資料。復原和訓練輸出路徑需未建立。

```bash
export PYTHONPATH=experiments:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python p/experiments/probe_archive.py p restored
python experiments/multilevel62.py cache p restored dino cache62
python experiments/multilevel62.py train p restored dino cache62 AOI_V60.csv rerun
python experiments/summary62.py rerun/results.csv rerun/summary.csv
python experiments/multilevel62.py predict dino rerun/L8-3.safetensors restored/images/000_00.png p/masks/4265.png
```

下載包可直接開啟 index.html 離線檢視。推論可將 rerun 改成 out62，使用對應留出折的分類頭。輸入為橫向工件裁切圖與對齊的白前景遮罩。預覽 JPEG 僅供檢視。推論輸出是 518 方形畫布上的排序中心座標，沒有良品放行功能。

## 實驗

凍結 DINOv2，使用 392 × 280 畫布，取第 4、8、12 個區塊的輸出，逐層套用相同的最終 LayerNorm，分別訓練線性頭或串接三層後訓練。單層 385 個參數，融合 1153 個。每例取變動最多的區塊、原圖同位置和八個未變動區塊。沿用 V6.0 分類與配對損失、AdamW、學習率 0.002、批次 40、10 輪。原圖未經逐點品管確認。所有組別均執行完整骨幹，未測提前退出或推論加速。

| 方法 | 首框 | 前三框 | 前六框 | 加入前六框命中 | 新增 | 失去 |
|---|---:|---:|---:|---:|---:|---:|
| V6.0 LoRA |147|258|321|220|107|6|
| L12 |152|248|320|228|96|4|
| L4 |115|240|332|214|123|5|
| L8 |190|293|359|232|135|8|
| L4＋8＋12 |175|273|353|236|121|4|

舊版 linear 與 lora 讀取既有預測。L12 重跑的合成前後命中名次各 500 例均與舊版 linear 相符，合成後完整座標字串有 220 例一致。命中指合成中心相對任一候選中心在兩軸各 ±36 內。rank 0 表示未命中。gained 和 lost 比較同方法合成前後，wins_vs_L12 和 losses_vs_L12 比較合成後各方法與 L12。delta_pp_low / high 為按底圖配對重抽 5000 次的差值百分位區間（2.5% 到 97.5%，單位為百分點）。未重訓或校正多重比較，只反映本批底圖的變異。

L8 前六框相對 L12 多 39 例，五折都增加。刮痕多 7 例，區間為 −2 至 +16 個百分點，仍需獨立資料確認。下一輪應先固定候選方法，依實體工件與拍攝批次隔離，請品管標出真實瑕疵位置與良品，再評估漏檢與人工複核量。
