# Image-Similarity-Recommender
A simple content-based image recommendation pipeline. It extracts visual embeddings using a pretrained EfficientNetB0, builds a Nearest Neighbors index (cosine distance), and returns Top-K visually similar products for a query image (from the gallery or an uploaded file). Includes an optional Gradio UI.
