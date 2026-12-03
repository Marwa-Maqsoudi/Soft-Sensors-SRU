from pathlib import Path

import pandas as pd


def construire_regresseurs():
    racine = Path(__file__).resolve().parent
    donnees = pd.read_csv(racine / "data" / "SRU_data_horodate.csv")

    entrees = ["x_1", "x_2", "x_3", "x_4", "x_5"]
    cibles = ["H2S", "SO2"]

    debits_actuels = donnees[entrees]
    debits_precedents = debits_actuels.shift(1).add_suffix("_retard_1")

    # On retire le premier relevé des deux versions pour les comparer
    # ensuite sur exactement les mêmes observations.
    X_sans_retard = debits_actuels.iloc[1:]
    X_avec_retard = pd.concat([debits_actuels, debits_precedents], axis=1).iloc[1:]
    y = donnees[cibles].iloc[1:]
    
    return X_sans_retard, X_avec_retard, y


def main():
    X_sans_retard, X_avec_retard, y = construire_regresseurs()

    print(f"Entrées sans retard : {X_sans_retard.shape}")
    print(f"Entrées avec retard : {X_avec_retard.shape}")
    print(f"Cibles H2S et SO2   : {y.shape}")
    print(f"Valeurs manquantes dans X avec retard : {X_avec_retard.isna().sum().sum()}")

    print("\nVérification de x_1 sur les trois premiers relevés utilisables")
    print(X_avec_retard[["x_1", "x_1_retard_1"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()