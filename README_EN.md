# Multimodal Click-Through Rate Prediction

**Multimodal Graph Encoder · DIEN · DCNv2**

[Version française](README.md) · [MM-CTR Challenge](https://erel-mir.github.io/challenge/mmctr-track2/) · [Dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2) · [Official code](https://github.com/reczoo/WWW2025_MMCTR_Challenge)

**Technologies:** Python · PyTorch · Kaggle

University Deep Learning project for predicting the probability of clicking a candidate video using video content and historical user interactions.

**Best validation result: ROC-AUC 0.807374 · Logloss 0.396111.**

## 1. Proposed approach

We improve two components of a recommender system:

- **Task 1 — Item representation:** fusion of textual, visual and collaborative information followed by a custom residual Graph Encoder.
- **Task 2 — CTR prediction:** adaptation of DIEN and DCNv2 to model interest evolution and feature interactions.
- **Cascade — Final solution:** independent training of the V2 CTR model using frozen custom embeddings.

Our contribution is the design, integration and evaluation of these methods, not the invention of BERT, CLIP, Item2Vec, DIEN or DCNv2.

## 2. Graphical abstract

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    D["MicroLens_1M_x2<br/>1 million users"] --> H["Multimodal data and histories"]
    H --> B
    H --> S

    subgraph T1["Task 1 — Multimodal representations"]
        direction TB
        B["BERT + CLIP + Item2Vec"] --> P["Separate PCA and 128D fusion"]
        P --> G["Residual Graph Encoder"]
        G --> E["Custom embeddings 128D"]
    end

    subgraph T2["Task 2 V2 — CTR prediction"]
        direction TB
        S["Official embeddings 128D"] --> I["Shared Item Encoder"]
        I --> J["DIEN"]
        J --> M["DCNv2 + Deep Network"]
    end

    E --> C["Cascade<br/>Frozen custom embeddings"]
    M -->|Architecture and configuration| C
    C --> N["New DIEN + DCNv2 model"]
    N --> R["Click probability<br/>Validation: AUC 0.807374 · Logloss 0.396111"]

    classDef data fill:#D1E4F6,stroke:#A6BCD3,color:#252E31;
    classDef blue fill:#F6E1A0,stroke:#C9AD68,color:#252E31;
    classDef green fill:#F6CDBD,stroke:#CB9B89,color:#252E31;
    classDef result fill:#DCD3F3,stroke:#B5A4CF,color:#252E31;
    class D,H data;
    class B,P,G,E blue;
    class S,I,J,M green;
    class C,N,R result;
    style T1 fill:none,stroke:#C9AD68;
    style T2 fill:none,stroke:#CB9B89;
    linkStyle default stroke:#818994,stroke-width:2px;
```

*The cascade reuses Task 1 embeddings and the Task 2 V2 CTR architecture, not its trained weights. To isolate the contributions, Task 1 uses DIN and standalone Task 2 uses the official multimodal catalog.*

## 3. Dataset and protocol

MicroLens_1M_x2 contains 91,717 real items (91,718 rows including padding ID 0), histories of up to 50 items, tags, likes/views levels and multimodal representations.

| Official split | Observations | Users |
|---|---:|---:|
| Train | 6,155,540 | 900,000 |
| Validation | 340,220 | 50,000 |
| Unlabeled test | 343,025 | 50,000 |

Every CTR epoch covers the entire training set. Learned Task 1 transformations are fitted using training data; validation is used for checkpoint selection and evaluation. Test labels are not used.

## 4. Architecture and training

### Task 1 — Multimodal Graph Encoder

BERT (768D) and CLIP RN50 (1024D) are provided. Item2Vec (128D) is learned using Skip-gram with negative sampling on deduplicated training histories and positive targets. Separate PCA transforms (32/32/64D), normalization and weighting fuse the modalities. An item-item graph weighted by distinct users is built from consecutive items in training histories. Normalized two-hop propagation produces three 128D blocks, which are concatenated and processed by a residual 384 → 128 → 128 MLP. The objective combines ranking and anchor losses (weight 0.1). Only the multimodal vector in the catalog is replaced.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    subgraph MOD["Multimodal representations and fusion"]
        direction TB
        B["BERT provided<br/>768D"] --> PB["PCA 32D"]
        C["CLIP RN50 provided<br/>1024D"] --> PC["PCA 32D"]
        I["Item2Vec<br/>Learned from Train · 128D"] --> PI["PCA 64D"]
        PB --> F["Normalization and weighted fusion<br/>X0 · 128D"]
        PC --> F
        PI --> F
    end

    F --> G
    A["Item-item graph<br/>Training histories"] --> G

    subgraph ENC["Residual Graph Encoder"]
        direction TB
        G["Normalized two-hop propagation<br/>X1 = P X0 ; X2 = P X1"] --> X["Concatenation X0, X1, X2 · 384D"]
        X --> M["MLP · 384 → 128 → 128<br/>ReLU"]
        M --> Z["Residual connection with X0<br/>Coefficient 0.5 + L2 normalization"]
    end

    Z --> E["Custom embeddings<br/>91,718 × 128"]
    E --> DIN["Official DIN<br/>Task 1 evaluation"]
    E --> CA["Frozen catalog<br/>Cascade"]

    classDef data fill:#D1E4F6,stroke:#A6BCD3,color:#252E31;
    classDef blue fill:#F6E1A0,stroke:#C9AD68,color:#252E31;
    classDef green fill:#F6CDBD,stroke:#CB9B89,color:#252E31;
    classDef result fill:#DCD3F3,stroke:#B5A4CF,color:#252E31;
    class B,C,A,DIN data;
    class I,PB,PC,PI,F,G,X,M,Z,E blue;
    class CA result;
    style MOD fill:none,stroke:#C9AD68;
    style ENC fill:none,stroke:#C9AD68;
    linkStyle default stroke:#818994,stroke-width:2px;
```

### Task 2 — DIEN + DCNv2

The shared encoder combines item ID embeddings (32D), masked mean tag embeddings (32D) and a trainable projection of the frozen multimodal catalog (128 → 64D). A GRU extracts interests (64D); projected dot-product attention modulates the AUGRU write gate. The AUGRU state and masked GRU mean are projected to 128D. Concatenating these with the target, target × AUGRU interest and likes/views levels yields 544D. DCNv2 (3 layers, rank 64) and the parallel MLP (256, 128) produce a 672D vector and a logit converted to a probability by sigmoid.

Training combines `BCEWithLogitsLoss` and 0.1 × next-item auxiliary loss. The executed V2 uses AdamW, batch size 1024, learning rate 0.001, dropout 0.1 and early stopping patience 3. There is no active Transformer or MLP attention in V2.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    H["User history<br/>Up to 50 items"] --> E
    T["Candidate item"] --> E
    M["Frozen multimodal catalog<br/>128D"] --> E
    E["Shared Item Encoder · 128D<br/>ID 32 + tags 32 + multimodal 64"]
    E --> G
    E --> Q

    subgraph DI["DIEN — Interest extraction and evolution"]
        direction TB
        G["GRU · Interest states 64D"] --> A["Target-Aware Attention<br/>Dot product + masked softmax"]
        Q["Target embedding · 128D"] --> A
        G --> U["AUGRU<br/>Final state projected to 128D"]
        A --> U
        G --> P["Masked GRU mean<br/>Projection: 128D"]
    end

    U --> F
    P --> F
    Q --> F
    S["Likes 16D + views 16D"] --> F
    F["Feature fusion · 544D<br/>Target + AUGRU + GRU mean<br/>Target × AUGRU + likes/views"]
    F --> DC
    F --> ML

    subgraph CROSS["Feature interactions"]
        direction TB
        DC["DCNv2 · 544D<br/>3 layers · rank 64"] --> J["Concatenation · 672D"]
        ML["Deep Network<br/>544 → 256 → 128"] --> J
    end

    J --> O["Linear 672 → 1<br/>Sigmoid · Click probability"]

    classDef data fill:#D1E4F6,stroke:#A6BCD3,color:#252E31;
    classDef blue fill:#F6E1A0,stroke:#C9AD68,color:#252E31;
    classDef green fill:#F6CDBD,stroke:#CB9B89,color:#252E31;
    classDef result fill:#DCD3F3,stroke:#B5A4CF,color:#252E31;
    class H,T,S data;
    class M data;
    class E,G,Q,A,U,P,F,DC,ML,J green;
    class O result;
    style DI fill:none,stroke:#CB9B89;
    style CROSS fill:none,stroke:#CB9B89;
    linkStyle default stroke:#818994,stroke-width:2px;
```

### Cascade

The custom Task 1 catalog replaces the official catalog. A fresh V2 CTR model is trained with the same configuration and seed. Multimodal vectors remain frozen: no joint training, ensemble or reuse of the V2 CTR weights.

## 5. Experimental results

| Experiment | Embeddings | CTR model | ROC-AUC ↑ | Logloss ↓ |
|---|---|---|---:|---:|
| Baseline | Official | Official DIN | 0.767248 | 0.424007 |
| Task 1 | Custom | Official DIN | 0.800320 | 0.401399 |
| Task 2 V1 | Official | DIEN + DCNv2 V1 | 0.764576 | 0.431704 |
| Task 2 V2 | Official | DIEN + DCNv2 V2 | 0.791119 | 0.409008 |
| **Cascade** | **Custom** | **DIEN + DCNv2 V2** | **0.807374** | **0.396111** |

Compared with the baseline, the cascade gains **4.01 AUC percentage points** and reduces Logloss by **6.58%**. Relative to V2, it gains 0.016255 AUC (95% CI: [0.015163, 0.017298]) and reduces Logloss by 0.012897 (delta CI: [−0.013757, −0.012033]), using 1,000 paired bootstrap replicates over 50,000 users.

[Full comparison](results/final/comparison_all_experiments.csv) · [Confidence intervals](results/final/bootstrap_confidence_intervals.csv) · [Final report](results/final/final_report.json)

**Limitations:** validation results only, no confirmed Codabench test score; one seed per experiment, no individual ablation of every component; V2/cascade alignment relies on sequential inference and equal labels, without identifiers saved in their prediction files. Confidence intervals are conditional on the selected checkpoints.

## 6. Reproduction on Kaggle

The executed notebooks are the reference implementation. Use a GPU for training, enable Internet for required downloads and consult [requirements.txt](requirements.txt). Attach saved outputs via **Add Input**, in this order:

| Order | Notebook | Required outputs |
|---:|---|---|
| 1 | [01 — Data](notebooks/01_Data_Exploration.ipynb) | None |
| 2 | [00 — Baseline](notebooks/00_Baseline_DIN.ipynb) | 01 |
| 3 | [02 — Task 1](notebooks/02_Task1_Multimodal_Embeddings.ipynb) | 01 |
| 4 | [03 — Task 2 V1](notebooks/03_Task2_CTR_Prediction_V1.ipynb) | 01 |
| 5 | [03 — Task 2 V2](notebooks/03_Task2_CTR_Prediction_V2.ipynb) | 01 |
| 6 | [04 — Cascade](notebooks/04_Cascaded_Optimization.ipynb) | 01, 02, 03 V2 |
| 7 | [05 — Final evaluation](notebooks/05_Final_Evaluation_Submission.ipynb) | 01 and all experiments |

Notebooks use `/kaggle/input` and `/kaggle/working` paths. If several sources are detected, specify their paths in the configuration. Large checkpoints, datasets and embeddings remain in Kaggle outputs; recover them to reproduce evaluation without retraining. Dependencies do not constitute a fully locked environment.

```text
notebooks/   Executed implementation and experiments
configs/     Experiment configurations
src/         Exported source code
results/     Metrics, training histories and reports
figures/     Scientific figures
```
## Video Presentation

Overview of the MM-CTR project: proposed contributions, detailed architectures, and experimental results.

[![YouTube](https://img.shields.io/badge/YouTube-Watch-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/IUzmmm-Bg-E)
[![GitHub Release](https://img.shields.io/badge/GitHub-Download-24292E?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Imane-El-Qoraychy/MMCTR-Multimodal-Recommendation/releases/tag/v1.0.0)

The original-quality video is available in the GitHub Releases section.

## 7. References

[BERT](https://arxiv.org/abs/1810.04805) · [CLIP](https://arxiv.org/abs/2103.00020) · [Item2Vec](https://arxiv.org/abs/1603.04259) · [LightGCN](https://arxiv.org/abs/2002.02126) · [DIN](https://arxiv.org/abs/1706.06978) · [DIEN](https://arxiv.org/abs/1809.03672) · [DCNv2](https://arxiv.org/abs/2008.13535)

