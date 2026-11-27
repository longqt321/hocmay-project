# TaxoFiLM-NeXt: Train-from-Scratch Multimodal & Hierarchical Fungi Recognition

Nghiên cứu và triển khai hoàn chỉnh trong **1 file notebook duy nhất** ([`TaxoFiLM_NeXt_FungiTastic_Mini.ipynb`](TaxoFiLM_NeXt_FungiTastic_Mini.ipynb)) chạy tuần tự từ trên xuống trên **Google Colab** hoặc **Kaggle** (0% pretrained weights).

## Tổng quan kiến trúc & Ablation (`B0`, `M1` → `M5`)
- **`B0`**: `ResNet-34` từ đầu (Image-only, Standard CE)
- **`M1`**: `FungiNeXt` (`DecomposedDWConv2d` [`Identity` + `3×3` + `1×9` + `9×1`] + `GRN` + `CoordinateAttention`)
- **`M2`**: `M1` + `CosineClassifier` + `Logit Adjustment` cho phân phối Long-Tail ($\text{IF}=205.4$)
- **`M3`**: `M2` + Disentangled `Genus → Species` (Stop-Gradient + Hierarchical KL Consistency)
- **`M4`**: `M3` + `EcoEncoder` & Mid-level `Eco-FiLM` (Stage 3 & 4) dùng 29 cột chung an toàn
- **`M5` (`TaxoFiLM-NeXt` Full)**: `M4` + `MorphoTextCNN` (from-scratch) + `ConfidenceGatedFusion` + Modality Dropout

## Dataset trên Hugging Face
- Repo: [`longqt321/fungitastic-mini-300p`](https://huggingface.co/datasets/longqt321/fungitastic-mini-300p) (`fungitastic-mini-300p.tar.zst` + `.sha256`).
- Notebook tự động tải từ Hugging Face, kiểm tra SHA-256, giải nén, huấn luyện tuần tự, đánh giá trên `Val` / `Test` / `DNA-Test` (Image-level & Observation-level) và vẽ toàn bộ biểu đồ phân tích.
