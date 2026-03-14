# ELIAS — Eyelid Lesion Intelligent Analysis System

<p align="center">
  <img src="assets/elias_banner.svg" alt="ELIAS Banner" width="800"/>
</p>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" /></a>
  <a href="#"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" /></a>
  <a href="#"><img src="https://img.shields.io/badge/Platform-iOS%2016%2B-black?logo=apple&logoColor=white" /></a>
  <a href="#"><img src="https://img.shields.io/badge/AUC-0.93-brightgreen" /></a>
  <a href="#"><img src="https://img.shields.io/badge/Inference-%3C1s%20on%20iPhone-success" /></a>
  <a href="#"><img src="https://img.shields.io/badge/License-MIT-yellow" /></a>
  <a href="#"><img src="https://img.shields.io/badge/2026%20智慧創新大賞-參賽中-red" /></a>
</p>

<p align="center">
  <b>臨床知識引導 × 可解釋 AI × iPhone 即時推論</b><br/>
  <i>Clinician-Guided · Explainable AI · On-Device iOS Inference</i>
</p>

---

## 📌 目錄 Table of Contents

- [專案簡介 Overview](#-專案簡介-overview)
- [核心技術亮點 Key Features](#-核心技術亮點-key-features)
- [系統架構 Architecture](#-系統架構-architecture)
- [實驗結果 Results](#-實驗結果-results)
- [快速開始 Quick Start](#-快速開始-quick-start)
- [專案結構 Repository Structure](#-專案結構-repository-structure)
- [開發路線圖 Roadmap](#-開發路線圖-roadmap)
- [引用 Citation](#-引用-citation)

---

## 🔭 專案簡介 Overview

**ELIAS（Eyelid Lesion Intelligent Analysis System）** 是一套以 **臨床知識引導的深度學習框架**，專為外眼及眼瞼疾病的自動化分類而設計。

有別於依賴海量資料的大型基礎模型方法，ELIAS 以醫師定義的感興趣區域（ROI）作為顯式先驗監督訊號，在**小樣本情境**下實現高準確度分類，並搭配 **Grad-CAM 可解釋性熱力圖**與 **iPhone 裝置端即時推論（< 1 秒）**，形成完整的臨床輔助診斷閉環。

> **前期研究已完成**：Epiblepharon（睫毛倒插）二元分類器之五折交叉驗證（AUC 0.93）、ROI 消融實驗、Grad-CAM 空間注意力分析，以及 iPhone Core ML 即時推論原型。

**ELIAS** (*Eyelid Lesion Intelligent Analysis System*) is a **clinician-guided deep learning framework** for automated classification of eyelid and anterior segment disorders from external eye photographs.

Unlike large-foundation-model approaches that require massive datasets, ELIAS leverages clinician-defined regions of interest (ROI) as explicit anatomical priors, enabling high-accuracy classification in a **small-data regime** — combined with Grad-CAM explainability and fully on-device iPhone inference (< 1 second per image).

---

## ✨ 核心技術亮點 Key Features

| 特色 Feature | 說明 Description |
|---|---|
| 🧠 **臨床知識引導** | 醫師定義 ROI 作為訓練先驗，顯式約束模型注意力 |
| 📊 **AUC 0.93** | 五折交叉驗證，無 fold 崩潰，穩定泛化 |
| 🔬 **ROI 消融實驗** | 定量驗證下眼瞼緣為主要診斷訊號來源 |
| 🎨 **Grad-CAM 可解釋性** | 熱力圖一致聚焦於下眼瞼緣與睫毛—角膜接觸界面 |
| 📱 **iPhone 即時推論** | Core ML 格式，< 1 秒/張，完全裝置端，無需上傳至雲端 |
| 🔒 **隱私保護設計** | 敏感面部影像不離開手機，符合 PDPA / HIPAA 精神 |
| 🔌 **模組化 Toolbox** | 熱插拔架構，支援多疾病擴充（ptosis、trichiasis 等） |

---

## 🏗 系統架構 Architecture

```
外眼照片輸入 (224×224 RGB)
       │
       ▼
┌──────────────────────────────────────────┐
│          臨床知識前處理層                  │
│   ROI 定義 (下眼瞼緣 + 睫毛-角膜界面)     │
└──────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────┐
│    ResNet-18 凍結骨幹 (ImageNet 預訓練)   │
│    layer4 → Global Average Pooling       │
│    → 全連接分類頭（疾病特定）              │
└──────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────┐
│    可解釋性輸出                           │
│    • 類別機率向量                         │
│    • Grad-CAM 熱力圖 (α=0.45 疊加)       │
└──────────────────────────────────────────┘
       │
       ▼
   Core ML 轉換 → iPhone 裝置端推論 (< 1s)
```

**Model:** Frozen ImageNet-pretrained ResNet-18 backbone + task-specific classification head  
**Training:** 5-fold cross-validation, BCEWithLogitsLoss, AdamW optimizer  
**Explainability:** Native PyTorch Grad-CAM (no Captum), layer4 activations  
**Deployment:** Core ML `.mlpackage`, < 50 MB, A14+ Neural Engine  

---

## 📈 實驗結果 Results

### 主要效能指標（五折交叉驗證）

| 指標 Metric | 數值 Value |
|---|---|
| **AUC** | **0.93** |
| Sensitivity | High across all folds |
| Specificity | Moderate inter-fold variability |
| F1 Score | High, balanced classification |
| Label-shuffle control | Chance-level (confirms genuine learning) |

### ROI 消融實驗結果摘要

| 條件 Condition | 效能 Performance |
|---|---|
| Full image (baseline) | ✅ Optimal |
| ROI-ablated（下眼瞼緣模糊） | ❌ 顯著下降 |
| Non-ROI-ablated（ROI 保留） | ✅ 接近基線 |

> **結論**：診斷訊號高度集中於臨床定義 ROI，與醫師診斷推理一致。

### Grad-CAM 定性驗證

- **Epiblepharon 病例**：熱力圖一致聚焦於**下眼瞼緣及睫毛—角膜接觸界面**
- **正常對照**：呈現散漫、無解剖焦點的激活分布

---

## 🚀 快速開始 Quick Start

### 環境安裝

```bash
git clone https://github.com/your-org/ELIAS.git
cd ELIAS

# Option A: pip
pip install -r requirements.txt

# Option B: conda
conda env create -f environment.yml
conda activate elias
```

### 訓練模型（五折交叉驗證）

```bash
python src/train.py \
  --data_dir data/epiblepharon \
  --output_dir outputs/ \
  --n_folds 5 \
  --epochs 30
```

### ROI 消融實驗

```bash
python src/roi_ablation.py \
  --data_dir data/epiblepharon \
  --roi_config configs/roi_epiblepharon.json \
  --output_dir outputs/ablation/
```

### Grad-CAM 視覺化

```bash
python src/gradcam.py \
  --checkpoint outputs/best_model.pt \
  --data_dir data/epiblepharon \
  --output_dir outputs/gradcam/
```

> ⚠️ **資料說明**：本研究使用之臨床外眼照片涉及患者隱私，**不包含於本 repo**。`data/` 目錄結構請參考 [`docs/data_format.md`](docs/data_format.md)。

---

## 📂 專案結構 Repository Structure

```
ELIAS/
├── README.md                    # 本文件
├── LICENSE                      # MIT License
├── .gitignore
├── requirements.txt             # Python 相依套件
├── environment.yml              # Conda 環境設定
│
├── src/                         # 核心程式碼
│   ├── dataset.py               # 資料集載入 & 增強
│   ├── model.py                 # ResNet-18 凍結骨幹定義
│   ├── train.py                 # 訓練迴圈（五折交叉驗證）
│   ├── evaluate.py              # AUC、靈敏度、特異度計算
│   ├── roi_ablation.py          # ROI 消融實驗管線
│   └── gradcam.py               # 原生 PyTorch Grad-CAM 實作
│
├── notebooks/                   # 探索性分析筆記本
│   ├── 01_training_crossval.ipynb
│   └── 02_gradcam_visualization.ipynb
│
├── docs/                        # 技術文件
│   ├── methodology.md           # 臨床知識引導方法論
│   ├── results.md               # 詳細實驗結果
│   ├── roadmap.md               # 三期開發路線圖
│   └── data_format.md           # 資料集格式說明
│
├── ios/
│   └── README.md                # Core ML 部署說明
│
└── assets/                      # 圖片資源
    └── elias_banner.svg
```

---

## 🗺 開發路線圖 Roadmap

```
Phase 1 ✅ 已完成 (Completed)
├── Epiblepharon 二元分類器 (AUC 0.93)
├── 五折交叉驗證
├── ROI 消融實驗
├── Grad-CAM 可解釋性
└── iPhone Core ML 即時推論原型

Phase 2 🔄 進行中 (In Progress)
├── 多疾病資料集擴充 (ptosis, trichiasis, eyelid margin tumors)
├── 注意力對齊損失 (Attention Alignment Loss)
├── EfficientNet-B0 / MobileNetV3 輕量骨幹比較
└── 模組化 iOS Toolbox 工程化（外包廠商合作）

Phase 3 🎯 規劃中 (Planned)
├── 多中心前瞻性驗證
├── 術後追蹤模組
├── 裝置端即時 Grad-CAM 視覺化
└── SCI 期刊論文發表（預期 1-2 篇）
```

---

## 📄 引用 Citation

本研究成果（論文）尚在撰寫中。如需引用，請暫時參考：

```bibtex
@misc{elias2026,
  title     = {ELIAS: Eyelid Lesion Intelligent Analysis System — 
               A Clinician-Guided Deep Learning Framework for 
               Eyelid Disease Classification},
  author    = {研究團隊},
  year      = {2026},
  note      = {2026 年經濟部智慧創新大賞參賽作品},
  url       = {https://github.com/your-org/ELIAS}
}
```

---

## 📜 授權 License

本專案採用 [MIT License](LICENSE)。

臨床資料依《個人資料保護法》及醫院 IRB 規範處理，**不包含任何可識別患者資訊**。

---

<p align="center">
  <i>2026 經濟部智慧創新大賞 · 學生組參賽作品</i>
</p>
