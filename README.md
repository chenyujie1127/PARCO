# Modelling institutional preferences for reaction condition recommendation

This is the framework of PARCO, a preference-aware recommendation model to enhance reaction condition prediction.

# Abstract

Selecting suitable catalysts, solvents and reagents is essential for organic synthesis. Although reaction structure provides a basis for condition prediction, similar chemical transformations can be performed under different conditions, and historical condition choices may vary across institutions. Whether institutional synthesis histories provide useful information beyond reaction structure remains insufficiently explored. Here, we present PARCO, a framework that incorporates institutional synthesis history into reaction condition recommendation. PARCO uses a large language model to summarise historical synthesis procedures into institutional profiles and learns multiple representations to capture different patterns of condition selection. These representations are integrated with reaction graph features through reaction-guided attention, allowing the model to identify institutional preference relevant to each target transformation. On USPTO-Condition, PARCO achieves a complete-condition Top-1 accuracy of 36.89\%, compared with 28.98\% for a similarity-based baseline, with the largest improvements in primary solvent and reagent prediction. Ablation studies demonstrate the contributions of institutional profiles and their reaction-dependent integration. PARCO also outperforms structure-only baselines for institutions with limited training data and those excluded from model training. These findings suggest that institutional synthesis histories contain useful condition-selection patterns that complement reaction structure in predicting recorded reaction conditions.

# Requirements
```bash
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1+cu116 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter==2.1.1+pt113cu116 -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install dgl-cu116==0.9.1.post1 -f https://data.dgl.ai/wheels/repo.html
pip install dgllife==0.3.2
pip install rdkit==2022.9.3
```

# Experiment

## Data Processing

### USPTO curated dataset
```bash
USPTO_Condition from Parrot: https://github.com/wangxr0526/Parrot
```

## Model training
```bash
CUDA_VISIBLE_DEVICES=0 python main_pref_multiInterest.py
```

## Model Inference
```bash
CUDA_VISIBLE_DEVICES=0 python inference_pref_multiInterest.py
```

# Reproducibility

To reproduce the results of PARCO, we will release the checkpoints and guidelines on Google Drive.
All code and checkpoints will be made publicly available upon acceptance of the article.

# Acknowledgement
The benchmark datasets, USPTO-Condiiton, are subsets of data originally extracted and published by Daniel Lowe. We sincerely appreciate the authors for sharing their work.
