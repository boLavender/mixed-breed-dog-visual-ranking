# Visual Breed Ranking for Mixed-Breed Dogs via Face Localization
### 基於犬臉定位與資料淨化之混血犬外觀相似犬種辨識與排序（大學部畢業專題）

Senior capstone project at the Department of Computer Science and Engineering, National Sun Yat-sen University (NSYSU), advised by Prof. Rafael Kaliski (柯拉飛 助理教授).

> **Note on Scope & Attribution (50% / 50% Team Split)**  
> This repository contains the modules developed by **Bo-Shiun Huang (黃柏薰, 50%)**:
> - Early-stage pose detection & dual-branch classification exploration (`notebooks/01_pose_crop_and_dual_branch_purebred.ipynb`)
> - Mixed-breed multimodal data cleaning (ETL), dog-level anti-leakage diagnosis, and 1:1 purebred rehearsal (`notebooks/02_mixed_etl_rehearsal.ipynb`)
> - Final Gradio (Hugging Face Spaces) & Streamlit web interfaces (`web/app.py`, `web/app_streamlit.py`)
>
> Final production YOLO11n face-detector / KNN-0.6 cleaning / Model A & B weights (`predict_full_image.py`, `weights/*.pt`) were developed by teammate Guan-Ren Pan (潘冠仁, 50%) and are intentionally omitted here along with private dog photos.

---

## Key Experiments & Quantitative Findings (My Contributions)

| Stage | Method & Configuration | Key Result / Diagnosis |
| :--- | :--- | :--- |
| **1. Pose Localization** | `yolo11n-pose` → `yolo26n-pose` with rotation (`degrees=30.0`) & vertical flip (`flipud=0.15`) | Pose mAP50 **0.933**, Pose mAP50-95 **0.400 → 0.511** |
| **2. Purebred Dual-Branch Baseline** | Dual-branch `EfficientNet-B3` (body + head attention gating `α`) + Label Smoothing + Focal Loss | Independent 4,048-image purebred test set: **Top-1 86.44%**, **Top-5 97.73%** |
| **3. Multimodal ETL & Anti-Leakage** | `YOLOv11` + `Gemini API` JSON extraction (`0.70` / `0.90` anti-poisoning thresholds + resume) + **Dog-level 80/20 split** | Cleaned **87 unique dogs / 162 images**; exposed label-shift overfitting from augmented fine-tuning (`Pearson r = 0.076` vs. `0.316`) |
| **4. Head-Mask Fix & 1:1 Rehearsal** | Fixed zero-mask blind spot + 1:1 purebred rehearsal + multi-photo dog-level aggregation | Unseen mixed-breed dominant hit (120 classes, random `0.83%`): **0.0% → 18.2%**, Top-3 DNA mass coverage **37.9%** |
| **5. Web Deployment** | Connected team's final A/B routing core (`threshold=0.7`) to Gradio (HF Spaces) & Streamlit with EXIF correction, face bbox overlay, and non-diagnostic disclaimer | Verified mobile access via Hugging Face Spaces, Pinggy, and localhost.run |

> Final team A/B system evaluation metric: **nDCG@3** (Normalized Discounted Cumulative Gain @3, measuring weighted top-3 breed ranking quality from 0 to 1) reached **0.4691** (Model B) and **0.4126** (A+B routing), with purebred validation Top-1 **86.28%**.

---

## Project Poster Overview

![Capstone Poster](assets/capstone_poster.jpg)

---

## Repository Structure

```text
mixed-breed-dog-visual-ranking/
├── assets/
│   └── capstone_poster.jpg
├── notebooks/
│   ├── 01_pose_crop_and_dual_branch_purebred.ipynb
│   └── 02_mixed_breed_etl_leakage_diagnosis_rehearsal.ipynb
├── web/
│   ├── app.py              # Gradio UI (Hugging Face Spaces)
│   ├── app_streamlit.py    # Streamlit local interactive UI
│   └── requirements.txt
├── .env.example
└── .gitignore
```

## Running the Web UI Locally

Place the inference module (`predict_full_image.py`) and trained weights inside `web/weights/`, then run:

```bash
pip install -r web/requirements.txt

# Gradio interface
python web/app.py

# or Streamlit interface
streamlit run web/app_streamlit.py
```

All outputs explicitly display a reminder that predictions reflect **visual appearance similarity only**, not genetic DNA ancestry.
