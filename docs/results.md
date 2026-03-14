# 實驗結果 Experimental Results

## 主要效能指標（五折交叉驗證）

| 指標 | 平均 (Mean) | 標準差 (SD) |
|---|---|---|
| **AUC** | **0.93** | — |
| Sensitivity | High | Consistent across folds |
| Specificity | Moderate | Inter-fold variability |
| F1 Score | High | Balanced performance |

> 所有 fold 均無效能崩潰（no fold collapse），顯示模型穩定泛化能力。

---

## ROI 消融實驗結果

| 條件 | AUC 相對基線 | 結論 |
|---|---|---|
| `full`（基線） | 100% | 最佳效能 |
| `roi`（下眼瞼緣模糊） | **顯著下降** ↓ | ROI 為必要診斷訊號來源 |
| `non_roi`（等面積非 ROI 模糊） | 接近基線 | ROI 之外的區域非診斷訊號 |

**解讀**：模糊面積與 sigma 兩組完全相同，效能差異純反映解剖位置的診斷訊號貢獻，定量驗證「下眼瞼緣為主要診斷區域」的臨床假說。

---

## 標籤打亂負控

標籤隨機打亂後，sensitivity、specificity、F1 均降至接近 chance level，確認模型效能來自真實視覺特徵學習，而非資料洩漏或捷徑學習（shortcut learning）。

---

## Grad-CAM 空間注意力分析

### Epiblepharon 病例
- 熱力圖**一致聚焦**於下眼瞼緣及睫毛—角膜接觸界面
- 跨 fold、跨樣本具高度可重複性
- 與眼科醫師診斷視覺注意力完全吻合

### 正常對照
- 熱力圖呈**散漫、無解剖焦點**分布
- 無穩定的眼瞼緣聚焦模式

### 臨床意義
Grad-CAM 的對比模式（病例 vs 對照）與 ROI 消融結果相互印證，支持模型依賴真實疾病相關特徵，而非全域影像特性。

---

## iOS 邊緣推論原型效能

| 指標 | 數值 |
|---|---|
| 推論延遲 | < 1 秒 / 張 |
| 測試裝置 | iPhone 12+ (A14+ Neural Engine) |
| 模型大小 | < 50 MB (.mlpackage) |
| 網路需求 | **無**（完全裝置端） |
| 記憶體佔用 | < 150 MB |
