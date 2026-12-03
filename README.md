# Soft Sensors SRU — Estimation du H₂S et du SO₂

**Deux capteurs logiciels pour estimer les concentrations de H₂S et de SO₂ et assurer la continuité de la mesure lors d’une coupure simulée.**

[Démo interactive](https://marwa-maqsoudi.github.io/Soft-Sensors-SRU/) · [Rapport PDF](Rapport_Soft_Sensors_SRU.pdf)

![Rejeu d’une coupure commune pour les analyseurs H₂S et SO₂](resultats/figures/04_rejeu_coupure_sru.png)

*Pendant la coupure simulée, les estimations remplacent les mesures indisponibles sur 120 relevés consécutifs.*

## Le problème

Dans une unité de récupération du soufre (*Sulfur Recovery Unit*, SRU), le suivi du H₂S et du SO₂ repose sur les mesures des analyseurs. Ce projet étudie comment estimer ces deux concentrations à partir de cinq débits de gaz et d’air, puis utiliser les estimations lorsqu’un analyseur devient indisponible ou présente une anomalie.

Le projet couvre la chaîne complète, du contrôle des données au rejeu interactif des pannes.

## Démonstration

La démo permet de rejouer cinq scénarios — fonctionnement normal, coupure, biais, dérive et gel. Pour chaque gaz, elle affiche la mesure de référence, la lecture de l’analyseur simulé, la valeur publiée et l’état du superviseur. Elle permet aussi de comparer le **CUSUM seul** à la règle expérimentale **CUSUM + détection du gel**.

Pour utiliser la démo hors ligne, télécharge ou clone le dépôt, puis ouvre `resultats/demonstration_sru.html` dans un navigateur.

## Approche

1. **Prétraitement.** Contrôler le CSV SRU et ajouter un horodatage synthétique pour le rejeu.
2. **Construction des entrées.** Comparer les cinq débits du relevé courant aux dix variables obtenues en ajoutant les cinq débits du relevé précédent.
3. **Sélection des modèles.** Comparer la régression linéaire et le perceptron multicouche (MLP) sur un bloc de validation chronologique.
4. **Évaluation.** Mesurer les performances sur un bloc de test distinct et examiner les résidus à l’aide de deux diagnostics *4-plot*.
5. **Supervision.** Simuler les pannes de l’analyseur et observer quand la valeur publiée passe de la mesure à l’estimation.

## Résultats

| Gaz | Modèle sélectionné sur la validation | RMSE sur le test | MAE sur le test | RMSE pendant la coupure |
| --- | --- | ---: | ---: | ---: |
| H₂S | Régression linéaire avec retard 1 | 0,045418 | 0,027700 | 0,027363 |
| SO₂ | MLP à 8 neurones avec retard 1 | 0,054175 | 0,042068 | 0,047913 |

Les métriques sont exprimées sur l’échelle du CSV. Le test final contient **1 513 relevés**.

- **H₂S.** L’ajout du retard réduit la RMSE de **18,14 %** face au modèle linéaire sans retard sur le test.
- **SO₂.** Le MLP obtient la meilleure RMSE en validation. Sur le test, le linéaire avec retard obtient une RMSE plus faible, de **0,050281**.
- **Supervision.** La détection du gel signale la valeur figée huit relevés après l’injection pour les deux gaz. En fonctionnement normal, elle peut aussi confondre un plateau avec un gel et déclencher un secours prématuré.

Les pannes sont simulées à partir d’un seul historique SRU. Une évaluation sur un historique indépendant serait nécessaire pour mesurer la généralisation à d’autres périodes ou installations.

## Installation et exécution

**Prérequis** — Python 3.13. Les commandes suivantes s’exécutent dans PowerShell, à la racine du dépôt.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Le programme régénère les figures et le CSV du rejeu dans `resultats/`. Le rapport et la démo HTML présentent les résultats du rendu. Le dépôt utilise la graine `42` par défaut, ce qui peut faire varier les résultats du MLP par rapport au rapport.

## Structure du dépôt

| Fichier ou dossier | Rôle |
| --- | --- |
| `main.py` | Exécute la chaîne complète |
| `config.py` | Configure la graine d’entraînement |
| `pretraitement_sru.py`, `exploration_sru.py` | Contrôlent et explorent le jeu de données |
| `regresseurs_sru.py`, `modeles_sru.py` | Construisent les entrées et comparent les modèles |
| `evaluation_sru.py` | Évalue le test final, analyse les résidus et simule les pannes |
| `data/` | Contient le CSV source |
| `resultats/` | Contient les figures, le CSV du rejeu et la démo HTML |

**Technologies** — Python, NumPy, pandas, scikit-learn, SciPy, Matplotlib, HTML, CSS et JavaScript.

**Source des données** — [Jeu de données SRU du benchmark InduTS-SS](https://github.com/YuAn-06/Industrial-Time-Series-Soft-Sensor/blob/main/data/SRU/SRU_data.csv).

**Autrice** — Marwa Maqsoudi · Master Technologies Immersives · ENSAM Casablanca