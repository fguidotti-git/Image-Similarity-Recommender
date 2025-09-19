# Image Similarity Recommender (EfficientNetB0 + Nearest Neighbors)

Content-based image recommendation using a pretrained CNN as a feature extractor and cosine similarity for retrieval. Given a query image, the system returns the Top-K most visually similar items from a gallery.

## Features
- Pretrained **EfficientNetB0** embeddings (no training)
- **Cosine** similarity via `NearestNeighbors`
- Query by gallery index or by **uploaded** external image
- Optional **Gradio** demo UI in Colab

## Dataset
- Example uses **Fashion Product Images (Small)** (Myntra). You can replace it with your own folders of images.

## Pipeline
1. Load images and preview samples.
2. Extract embeddings with EfficientNetB0 (`pooling="avg"`).
3. L2-normalize embeddings and build a **Nearest Neighbors** index.
4. Query by example and visualize results (query + Top-K).
5. (Optional) Launch Gradio to upload an image and retrieve similar items.

## Quickstart (Colab)
1. Open the notebook and run **Step 1–4**.
2. For your own data, point `DATA_DIR` to your image folders.
3. Use **Step 5** to save artifacts and reload later without recomputing.

## Artifacts
- `artifacts/embeddings.npy` — L2-normalized embeddings
- `artifacts/meta.json` — metadata per item (name, color, etc.)
- `artifacts/nn_index.pkl` — fitted NearestNeighbors index

## Customization
- Swap backbone (e.g., ResNet50, MobileNetV2) keeping `pooling="avg"`.
- Increase dataset size and adjust `K`.
- Consider **FAISS** for very large galleries.

## Requirements
- Colab default libs (TensorFlow/Keras, scikit-learn, matplotlib, PIL)
- `datasets` (for the example dataset)
- `gradio` (optional UI)

## License
Educational use. Replace the dataset and assets with your own for production.
