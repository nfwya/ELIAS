# 資料集格式說明 Data Format

> ⚠️ 本研究使用之臨床外眼照片涉及患者隱私，**不包含於本 repository**。
> 如需學術合作，請透過論文通訊作者聯繫。

---

## 目錄結構

```
data/
└── epiblepharon/
    ├── epiblepharon/      # 陽性病例（label = 1）
    │   ├── case_001.jpg
    │   ├── case_002.jpg
    │   └── ...
    └── control/           # 正常對照（label = 0）
        ├── ctrl_001.jpg
        ├── ctrl_002.jpg
        └── ...
```

## 影像規格

| 項目 | 規格 |
|---|---|
| 格式 | JPEG / PNG |
| 解析度 | 建議 ≥ 800 × 600 px |
| 模型輸入 | 自動 resize 至 224 × 224 |
| 色彩空間 | RGB |
| 標準化 | ImageNet mean/std |

## ROI 設定檔

放置於 `configs/roi_<disease>.json`，格式如下：

```json
{
  "disease":  "epiblepharon",
  "y_start":  0.50,
  "y_end":    0.80,
  "x_start":  0.15,
  "x_end":    0.85,
  "note":     "Lower eyelid margin and eyelash-cornea interface"
}
```

座標為正規化值（0–1），相對於影像高度（y）與寬度（x）。
