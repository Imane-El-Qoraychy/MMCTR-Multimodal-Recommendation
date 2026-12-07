MMCTR - Task 1 & 2 (cascade)

Sources :
- Notebook 01 : Parquet et embeddings officiels.
- Notebook 02 : Item2Vec + PCA + Graph Encoder (128 dimensions).
- Notebook 03 : DIEN + DCNv2 avec embeddings officiels.
- Notebook 04 : DIEN + DCNv2 reentraine avec embeddings Task 1.

Notebook 05 : 
ROC-AUC mesuree sur les 340220 lignes de validation.
Test : 343025 lignes ; toute colonne label eventuelle est ignoree.
Aucun calcul de metrique sur le test, meme si le schema contient label.

Sorties : prediction.csv, submission_task1_task2.zip, final_report.json, figures/.
Format CSV : ID,Task1&2 (convention de solutions publiques).

Limites :
- Confirmer format exact et possibilite de soumettre sur Codabench.
- Si aucune colonne ID, numerotation 0..N-1 en ordre du Parquet.
- Les deux modeles sont entraines separement, embeddings figes.
- Pas d ensemble des modeles DIN et DIEN.
- Ordre du test herite du Notebook 04.

Regles : https://erel-mir.github.io/challenge/mmctr-track2/
Portail : https://www.codabench.org/competitions/5372/
Analyses supplementaires : cinq experiences, popularite Train, bootstrap appaire par utilisateur.
V2 et cascade : identifiants absents des NPZ, ordre soutenu par le code sequentiel et les labels.
IC conditionnels aux checkpoints selectionnes sur la validation.
