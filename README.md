# Prédiction multimodale du CTR

**Multimodal Graph Encoder · DIEN · DCNv2**

[English version](README_EN.md) · [Challenge MM-CTR](https://erel-mir.github.io/challenge/mmctr-track2/) · [Dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2) · [Code officiel](https://github.com/reczoo/WWW2025_MMCTR_Challenge)

**Technologies :** Python · PyTorch · Kaggle

Projet universitaire de Deep Learning consacré à la prédiction de la probabilité de clic sur une vidéo candidate à partir du contenu des vidéos et des interactions historiques des utilisateurs.

**Meilleur résultat sur la validation : ROC-AUC 0,807374 · Logloss 0,396111.**

## 1. Approche proposée

Nous améliorons deux composantes d'un système de recommandation :

- **Task 1 — Représentation des articles :** fusion des informations textuelles, visuelles et collaboratives, puis enrichissement par un Graph Encoder résiduel personnalisé.
- **Task 2 — Prédiction CTR :** adaptation de DIEN et DCNv2 pour modéliser l'évolution des intérêts et les interactions entre caractéristiques.
- **Cascade — Solution finale :** entraînement indépendant du modèle CTR V2 avec les embeddings personnalisés gelés.

Notre contribution réside dans la conception, l'intégration et l'évaluation de ces méthodes, non dans l'invention de BERT, CLIP, Item2Vec, DIEN ou DCNv2.

## 2. Graphical abstract

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    D["MicroLens_1M_x2<br/>1 million d’utilisateurs"] --> H["Données multimodales et historiques"]
    H --> B
    H --> S

    subgraph T1["Task 1 — Représentations multimodales"]
        direction TB
        B["BERT + CLIP + Item2Vec"] --> P["PCA séparées et fusion 128D"]
        P --> G["Residual Graph Encoder"]
        G --> E["Embeddings personnalisés 128D"]
    end

    subgraph T2["Task 2 V2 — Prédiction CTR"]
        direction TB
        S["Embeddings officiels 128D"] --> I["Shared Item Encoder"]
        I --> J["DIEN"]
        J --> M["DCNv2 + Deep Network"]
    end

    E --> C["Cascade<br/>Embeddings personnalisés gelés"]
    M -->|Architecture et configuration| C
    C --> N["Nouveau modèle DIEN + DCNv2"]
    N --> R["Probabilité de clic<br/>Validation : AUC 0,807374 · Logloss 0,396111"]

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

*La cascade réutilise les embeddings de la Task 1 et l’architecture CTR de la Task 2 V2, mais pas ses poids entraînés. Pour isoler les contributions, la Task 1 utilise DIN et la Task 2 seule utilise le catalogue multimodal officiel.*

## 3. Dataset et protocole

MicroLens_1M_x2 contient 91 717 articles réels (91 718 lignes avec le padding 0), des historiques de longueur maximale 50, des tags, des niveaux de likes/vues et des représentations multimodales.

| Split officiel | Observations | Utilisateurs |
|---|---:|---:|
| Train | 6 155 540 | 900 000 |
| Validation | 340 220 | 50 000 |
| Test non étiqueté | 343 025 | 50 000 |

Chaque époque CTR parcourt l'intégralité du Train. Les transformations apprises de la Task 1 sont ajustées à partir du Train ; la validation sert à sélectionner les checkpoints et à évaluer les modèles. Les labels du Test ne sont pas utilisés.

## 4. Architecture et entraînement

### Task 1 — Multimodal Graph Encoder

BERT (768D) et CLIP RN50 (1024D) sont fournis. Item2Vec (128D) est appris par Skip-gram avec negative sampling sur les historiques du Train et ses cibles positives dédupliquées. Les PCA séparées (32/32/64D), la normalisation et la pondération fusionnent ces modalités. Le graphe item-item, pondéré par utilisateurs distincts, est construit à partir des articles consécutifs dans les historiques du Train. Une propagation normalisée à deux sauts fournit trois blocs de 128D, concaténés puis traités par un MLP résiduel 384 → 128 → 128. La perte associe ranking et ancrage (poids 0,1). Seul le vecteur multimodal du catalogue est remplacé.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    subgraph MOD["Représentations et fusion multimodale"]
        direction TB
        B["BERT fourni<br/>768D"] --> PB["PCA 32D"]
        C["CLIP RN50 fourni<br/>1024D"] --> PC["PCA 32D"]
        I["Item2Vec<br/>Appris sur le Train · 128D"] --> PI["PCA 64D"]
        PB --> F["Normalisation et fusion pondérée<br/>X0 · 128D"]
        PC --> F
        PI --> F
    end

    F --> G
    A["Graphe item-item<br/>Historiques du Train"] --> G

    subgraph ENC["Residual Graph Encoder"]
        direction TB
        G["Propagation normalisée à 2 sauts<br/>X1 = P X0 ; X2 = P X1"] --> X["Concaténation X0, X1, X2 · 384D"]
        X --> M["MLP · 384 → 128 → 128<br/>ReLU"]
        M --> Z["Connexion résiduelle avec X0<br/>Coefficient 0,5 + normalisation L2"]
    end

    Z --> E["Embeddings personnalisés<br/>91 718 × 128"]
    E --> DIN["DIN officiel<br/>Évaluation Task 1"]
    E --> CA["Catalogue gelé<br/>Cascade"]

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

L'encodeur partagé combine les embeddings d'identité (32D), les tags moyennés avec masque (32D) et une projection entraînable du catalogue multimodal gelé (128 → 64D). Un GRU extrait les intérêts (64D) ; l'attention par produit scalaire projeté module la porte d'écriture de l'AUGRU. L'état AUGRU et la moyenne masquée du GRU sont projetés vers 128D. Leur concaténation avec la cible, le produit cible × intérêt AUGRU et les niveaux likes/vues donne 544D. DCNv2 (3 couches, rang 64) et le MLP parallèle (256, 128) produisent un vecteur de 672D, puis un logit converti en probabilité par sigmoid.

L'objectif d'entraînement combine `BCEWithLogitsLoss` et 0,1 × perte auxiliaire de prédiction du prochain article. La V2 réellement exécutée utilise AdamW, un batch de 1024, un learning rate de 0,001, un dropout de 0,1 et un early stopping de patience 3. Aucun Transformer actif ni attention MLP n'est utilisé dans la V2.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    H["Historique utilisateur<br/>50 articles maximum"] --> E
    T["Article candidat"] --> E
    M["Catalogue multimodal gelé<br/>128D"] --> E
    E["Shared Item Encoder · 128D<br/>ID 32 + tags 32 + multimodal 64"]
    E --> G
    E --> Q

    subgraph DI["DIEN — Extraction et évolution des intérêts"]
        direction TB
        G["GRU · États d’intérêt 64D"] --> A["Target-Aware Attention<br/>Produit scalaire + softmax masqué"]
        Q["Embedding cible · 128D"] --> A
        G --> U["AUGRU<br/>État final projeté : 128D"]
        A --> U
        G --> P["Moyenne masquée du GRU<br/>Projection : 128D"]
    end

    U --> F
    P --> F
    Q --> F
    S["Likes 16D + vues 16D"] --> F
    F["Fusion des caractéristiques · 544D<br/>Cible + AUGRU + moyenne GRU<br/>Produit cible × AUGRU + likes/vues"]
    F --> DC
    F --> ML

    subgraph CROSS["Interactions entre caractéristiques"]
        direction TB
        DC["DCNv2 · 544D<br/>3 couches · rang 64"] --> J["Concaténation · 672D"]
        ML["Deep Network<br/>544 → 256 → 128"] --> J
    end

    J --> O["Linear 672 → 1<br/>Sigmoid · Probabilité de clic"]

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

Le catalogue personnalisé de la Task 1 remplace le catalogue officiel. Le modèle CTR V2 est réinitialisé et entraîné avec la même configuration et la même seed. Les vecteurs multimodaux restent gelés : aucun entraînement conjoint, aucun ensemble et aucune réutilisation des poids CTR de la V2.

## 5. Résultats expérimentaux

| Expérience | Embeddings | Modèle CTR | ROC-AUC ↑ | Logloss ↓ |
|---|---|---|---:|---:|
| Baseline | Officiels | DIN officiel | 0,767248 | 0,424007 |
| Task 1 | Personnalisés | DIN officiel | 0,800320 | 0,401399 |
| Task 2 V1 | Officiels | DIEN + DCNv2 V1 | 0,764576 | 0,431704 |
| Task 2 V2 | Officiels | DIEN + DCNv2 V2 | 0,791119 | 0,409008 |
| **Cascade** | **Personnalisés** | **DIEN + DCNv2 V2** | **0,807374** | **0,396111** |

Comparée à la baseline, la cascade gagne **4,01 points d'AUC** et réduit la Logloss de **6,58 %**. Comparée à la V2, elle gagne 0,016255 d'AUC (IC 95 % : [0,015163 ; 0,017298]) et réduit la Logloss de 0,012897 (IC du delta : [−0,013757 ; −0,012033]), selon un bootstrap apparié de 1 000 réplications sur 50 000 utilisateurs.

[Comparaison complète](results/final/comparison_all_experiments.csv) · [Intervalles de confiance](results/final/bootstrap_confidence_intervals.csv) · [Rapport final](results/final/final_report.json)

**Limites :** résultats de validation uniquement, sans score Test Codabench confirmé ; une seed par expérience, pas d'ablation individuelle de tous les composants ; alignement V2/cascade fondé sur l'inférence séquentielle et l'égalité des labels, sans identifiants sauvegardés dans leurs prédictions. Les IC sont conditionnels aux checkpoints sélectionnés.

## 6. Reproduction sur Kaggle

Les notebooks exécutés constituent l'implémentation de référence. Utiliser un GPU pour les entraînements, activer Internet pour les téléchargements nécessaires et consulter [requirements.txt](requirements.txt). Attacher les outputs sauvegardés via **Add Input**, dans l'ordre suivant :

| Ordre | Notebook | Outputs à attacher |
|---:|---|---|
| 1 | [01 — Données](notebooks/01_Data_Exploration.ipynb) | Aucun |
| 2 | [00 — Baseline](notebooks/00_Baseline_DIN.ipynb) | 01 |
| 3 | [02 — Task 1](notebooks/02_Task1_Multimodal_Embeddings.ipynb) | 01 |
| 4 | [03 — Task 2 V1](notebooks/03_Task2_CTR_Prediction_V1.ipynb) | 01 |
| 5 | [03 — Task 2 V2](notebooks/03_Task2_CTR_Prediction_V2.ipynb) | 01 |
| 6 | [04 — Cascade](notebooks/04_Cascaded_Optimization.ipynb) | 01, 02, 03 V2 |
| 7 | [05 — Évaluation finale](notebooks/05_Final_Evaluation_Submission.ipynb) | 01 et toutes les expériences |

Les notebooks utilisent les chemins `/kaggle/input` et `/kaggle/working`. En cas de plusieurs sources détectées, préciser les chemins dans leur configuration. Les checkpoints, données et embeddings volumineux restent dans les outputs Kaggle ; les récupérer pour reproduire l'évaluation sans réentraînement. Les dépendances ne constituent pas un environnement entièrement verrouillé.

```text
notebooks/   Implémentation et expériences exécutées
configs/     Configurations par expérience
src/         Code source exporté
results/     Métriques, historiques et rapports
figures/     Figures scientifiques
```
## Vidéo de présentation

Présentation du projet MM-CTR : contributions proposées, architectures détaillées et résultats expérimentaux.

[![YouTube](https://img.shields.io/badge/YouTube-Regarder-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/IUzmmm-Bg-E)
[![GitHub Release](https://img.shields.io/badge/GitHub-Télécharger-24292E?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Imane-El-Qoraychy/MMCTR-Multimodal-Recommendation/releases/tag/v1.0.0)

La vidéo est également disponible en qualité originale sur Google Drive et GitHub Releases.
## 7. Références

[BERT](https://arxiv.org/abs/1810.04805) · [CLIP](https://arxiv.org/abs/2103.00020) · [Item2Vec](https://arxiv.org/abs/1603.04259) · [LightGCN](https://arxiv.org/abs/2002.02126) · [DIN](https://arxiv.org/abs/1706.06978) · [DIEN](https://arxiv.org/abs/1809.03672) · [DCNv2](https://arxiv.org/abs/2008.13535)

