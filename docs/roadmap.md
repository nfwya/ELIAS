# 開發路線圖 Development Roadmap

## Phase 1 ✅ 已完成（Completed）

**目標**：建立 Epiblepharon 分類框架並完成 iPhone 推論原型

| 工作項目 | 狀態 |
|---|---|
| Epiblepharon 二元分類器（ResNet-18 凍結骨幹） | ✅ |
| 五折交叉驗證（AUC 0.93） | ✅ |
| ROI 消融實驗（定量驗證空間訊號特異性） | ✅ |
| 標籤打亂負控實驗 | ✅ |
| Grad-CAM 可解釋性分析（原生 PyTorch） | ✅ |
| Core ML 轉換（.mlpackage）< 50 MB | ✅ |
| iPhone 即時推論原型（< 1 秒 / 張） | ✅ |
| 論文撰寫（投稿中） | ✅ |

---

## Phase 2 🔄 進行中（In Progress）

**目標**：多疾病擴充 + 模組化 iOS Toolbox 工程化

### 工作包一：小樣本臨床知識引導方法論擴充
- [ ] 多疾病資料集擴充（ptosis、trichiasis、eyelid margin tumor，每類 80–150 例）
- [ ] 注意力對齊損失（Attention Alignment Loss with Grad-CAM consistency）
- [ ] 輕量骨幹比較：EfficientNet-B0 vs MobileNetV3 vs ResNet-18
- [ ] 資料增強策略評估（Mixup / CutMix / 色彩空間增強）

### 工作包二：模組化 iOS Toolbox 工程化
- [ ] 三層架構設計（模型引擎層 + 疾病模組層 + UI 呈現層）
- [ ] 標準化模型介面（輸入 224×224 RGB，輸出類別機率 + ROI 定義元資料）
- [ ] 裝置端即時 Grad-CAM 視覺化（α = 0.45 疊加）
- [ ] 拍攝引導介面（眼部對齊框 + 光線品質即時評估）
- [ ] 雙語結果頁面（繁體中文 / 英文）
- [ ] iPhone 12–16 相容性測試（A14–A18 Neural Engine）

---

## Phase 3 🎯 規劃中（Planned）

**目標**：臨床驗證、多中心擴展、學術產出

| 工作項目 | 預計時程 |
|---|---|
| 多中心前瞻性驗證研究 | Phase 3 前期 |
| 術後追蹤模組（ptosis 手術結果預測） | Phase 3 前期 |
| SCI 期刊論文發表（預計 1–2 篇） | Phase 3 中期 |
| 醫療器材軟體（SaMD）法規評估 | Phase 3 後期 |
| 技術移轉 / 產學合作洽談 | Phase 3 後期 |
