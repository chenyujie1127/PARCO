# PARCO: Preference-Aware Reaction Condition Recommendation with Multi-Interest Modeling

This is the framework of PARCO, a preference-aware recommendation model to enhance reaction condition prediction.

# Abstract

Reaction condition prediction plays a central role in data-driven synthesis planning, as reaction outcomes are highly sensitive to experimental settings. Despite recent advances, most existing approaches follow a one-size-fits-all paradigm that seeks globally optimal conditions based solely on reaction structure, while overlooking laboratory-specific preferences and operational constraints that shape real-world decision making. To address this limitation, we propose PARCO (Preference-Aware Reaction Condition Recommendation), a novel framework that formulates reaction condition prediction as a preference-aware recommendation problem. PARCO introduces a context-aware profiling module that leverages large language models to extract structured semantic signals from historical experimental records, which are further encoded into multiple latent interests via a Multi-Interest Encoder to capture diverse institutional tendencies. These preference representations are dynamically integrated with reaction graph features through a Reaction-Aware Attention mechanism, enabling adaptive alignment between laboratory preferences and reaction contexts. By explicitly modeling assignee-specific styles, PARCO supports personalized condition prediction and zero-shot generalization to previously unseen laboratories. Extensive experiments on benchmark datasets demonstrate that PARCO achieves state-of-the-art performance across multiple condition categories. Results further show that incorporating multi-interest preference modeling significantly improves predictive accuracy, generalization, and robustness under realistic synthesis scenarios. 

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
