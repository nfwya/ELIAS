# iOS Core ML 部署說明

## 概述

ELIAS 的 PyTorch 模型已轉換為 Apple Core ML 格式（`.mlpackage`），支援 iPhone 12+ 裝置上的**完全裝置端推論**，無需任何網路連線。

## 技術規格

| 項目 | 數值 |
|---|---|
| 格式 | Core ML `.mlpackage` |
| 模型大小 | < 50 MB |
| 推論延遲 | < 1 秒 / 張（A14+ Neural Engine） |
| 支援裝置 | iPhone 12–16 系列 |
| 記憶體佔用 | < 150 MB |
| 網路需求 | **無（完全離線）** |

## PyTorch → Core ML 轉換流程

```python
import coremltools as ct
import torch
from src.model import build_model

# 1. 載入訓練好的 checkpoint
model = build_model()
model.load_state_dict(torch.load("outputs/best_model.pt", map_location="cpu"))
model.eval()

# 2. Trace the model
example_input = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, example_input)

# 3. 轉換為 Core ML
mlmodel = ct.convert(
    traced,
    inputs=[ct.ImageType(
        name="input_image",
        shape=example_input.shape,
        scale=1/255.0,
        bias=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        channel_last=False,
    )],
    minimum_deployment_target=ct.target.iOS16,
)

mlmodel.save("ELIAS_Epiblepharon.mlpackage")
```

## 模組化架構（Phase 2）

```
ELIASToolbox/
├── ModelEngine/           # 推論引擎層
│   ├── InferenceManager.swift
│   └── ModelVersioning.swift
├── DiseaseModules/        # 疾病模組層（熱插拔）
│   ├── EpiblepharonModule.swift
│   ├── PtosisModule.swift     (Phase 2)
│   └── TrichiasisModule.swift (Phase 2)
├── GradCAM/               # 裝置端 Grad-CAM
│   └── GradCAMOverlay.swift
└── UI/                    # UI 呈現層
    ├── CaptureGuideView.swift
    └── ResultView.swift
```

## 裝置端 Grad-CAM 視覺化（Phase 2 新增功能）

- 推論完成後即時疊加熱力圖於影像上
- 透明度 α = 0.45（與訓練端一致）
- 色彩編碼：JET colormap（藍→紅，低→高激活）
- 提供臨床醫師可視化的模型決策依據

## 隱私設計

- 所有推論於裝置端執行，面部影像**不離開手機**
- 不需要帳號登入或雲端同步
- 符合《個人資料保護法》及 HIPAA 精神
