# TaxoFiLM-NeXt: Train-from-Scratch Multimodal & Hierarchical Fungi Recognition

Nghiên cứu và triển khai hoàn chỉnh trong **1 file notebook duy nhất** ([`TaxoFiLM_NeXt_FungiTastic_Mini.ipynb`](TaxoFiLM_NeXt_FungiTastic_Mini.ipynb)) chạy tuần tự từ trên xuống trên **Google Colab** hoặc **Kaggle** (0% pretrained weights).

## Nền tảng kỹ thuật hiện đại
- **Huấn luyện & Auto-Resume**: `PyTorch Lightning 2.x` (`L.LightningModule`, `L.LightningDataModule`, `ModelCheckpoint` lưu `last.ckpt` + `best.ckpt`, `CSVLogger`, tự động `bf16-mixed` / `16-mixed`).
- **Đánh giá Zero-Sync trên GPU**: `TorchMetrics` (`MulticlassF1Score`, `MulticlassAccuracy`, `MulticlassConfusionMatrix`) kết hợp gộp `observationID` song song qua `index_add_` trực tiếp trên VRAM.
- **Xử lý bảng biểu & Ngôn ngữ**: Vector hóa hoàn toàn bằng `Polars` (`pl.Enum`, `.to_physical()`, `.to_torch()`) và huấn luyện **BPE Subword Tokenizer (Hugging Face `tokenizers` lõi Rust)** từ đầu trên `Train captions`.
- **Kiến trúc & Trực quan hóa**: `timm.layers` (`DropPath`, `LayerNorm2d`, `GlobalResponseNorm`), `einops`, `torchinfo`, lưu dự đoán bằng `safetensors` và trực quan hóa chuẩn khoa học với `Seaborn >= 0.13`.

## Tổng quan kiến trúc & Ablation (`B0`, `M1` → `M5`)
- **`B0`**: `ResNet-34` từ đầu qua `timm.create_model("resnet34", pretrained=False)` (Image-only, Standard CE)
- **`M1`**: `FungiNeXt` (`DecomposedDWConv2d` [`Identity` + `3×3` + `1×9` + `9×1`] + `GRN` + `CoordinateAttention`)
- **`M2`**: `M1` + `CosineClassifier` + `Logit Adjustment` cho phân phối Long-Tail ($\text{IF}=205.4\times$)
- **`M3`**: `M2` + Disentangled `Genus → Species` (Stop-Gradient + Hierarchical KL Consistency)
- **`M4`**: `M3` + `EcoEncoder` & Mid-level `Eco-FiLM` (Stage 3 & 4) dùng 16 cột chung an toàn trên cả 4 tập
- **`M5` (`TaxoFiLM-NeXt` Full)**: `M4` + `MorphoTextCNN` (BPE from-scratch) + `ConfidenceGatedFusion` + Modality Dropout

## Dataset trên Hugging Face
- Repo: [`longqt321/fungitastic-mini-300p`](https://huggingface.co/datasets/longqt321/fungitastic-mini-300p) (`fungitastic-mini-300p.tar.zst` + `.sha256`).
- Notebook tự động tải từ Hugging Face, kiểm tra SHA-256, giải nén, huấn luyện tuần tự, đánh giá trên `Val` / `Test` / `DNA-Test` (Image-level & Observation-level) và xuất toàn bộ bảng kết quả + biểu đồ vào Google Drive / `outputs/`.
