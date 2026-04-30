# Melanoma Ensemble Diagnostic CAD v2.1 🩺

A high-sensitivity ensemble deep learning model for automated melanoma detection. This repository implements the synergistic bagging and boosting architecture utilizing EfficientNet-B5, Swin Transformers, and a LightGBM Meta-Classifier.

## Architecture Overview
1. **Level 0 (Base Learners):**
   - **EfficientNet-B5:** CNN extracting hierarchical spatial features.
   - **Swin Transformer:** ViT capturing global context via shifted window attention.
   - **Random Forest:** 100-tree ensemble analyzing handcrafted color, texture, and asymmetry metrics.
2. **Level 1 (Meta-Classifier):**
   - **LightGBM:** Gradient Boosting Machine aggregating Level 0 probabilities to output a highly sensitive diagnostic decision based on dynamic clinical risk thresholds (DCA).

## Quickstart (Docker)
The easiest way to run the entire stack (FastAPI Backend + Nginx Frontend Dashboard) is via Docker Compose.

\`\`\`bash
# 1. Clone the repository
git clone https://github.com/yourusername/melanoma-ensemble-cad.git
cd melanoma-ensemble-cad

# 2. Build and serve the application
make serve
\`\`\`
The interactive medical dashboard will be available at `http://localhost`.

## Local Development
If you want to train the models or run the API without Docker:

\`\`\`bash
# Install dependencies
make install

# Run the training pipeline (requires data in /data/processed/)
make train

# Run the FastAPI server locally
uvicorn api.main:app --reload
\`\`\`

## Evaluation Metrics (Validation Set)
- **Sensitivity:** 94.7%
- **Specificity:** 91.3%
- **AUC-ROC:** 0.972

## License
MIT License. See `LICENSE` for more information.