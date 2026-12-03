from pathlib import Path

import numpy as np
import pandas as pd


def main():
    chemin = Path(__file__).resolve().parent / "data" / "SRU_data.csv"
    donnees = pd.read_csv(chemin)

    numeriques = donnees.apply(pd.to_numeric, errors="coerce")
    non_numeriques = donnees.notna() & numeriques.isna()
    infinies = numeriques.isin([np.inf, -np.inf])
    finies = numeriques.mask(infinies)

    diagnostic = pd.DataFrame({
        "NaN à la lecture": donnees.isna().sum(),
        "Non numériques": non_numeriques.sum(),
        "Infinies": infinies.sum(),
        "Minimum fini": finies.min(),
        "Maximum fini": finies.max(),
    })

    print(diagnostic.to_string())
    print(f"\nLignes répétées à l'identique : {donnees.duplicated().sum()}")
    
    horodatages = pd.date_range(
        start="2026-01-01 00:00:00",
        periods=len(donnees),
        freq="1min",
    )

    donnees_datees = donnees.copy()
    donnees_datees.insert(0, "Date", horodatages.strftime("%Y-%m-%d"))
    donnees_datees.insert(1, "Time", horodatages.strftime("%H:%M:%S"))

    sortie = chemin.with_name("SRU_data_horodate.csv")
    donnees_datees.to_csv(sortie, index=False)

    print(f"\nCSV horodaté : {sortie.name}")
    print(f"Dimensions : {donnees_datees.shape}")
    print(donnees_datees[["Date", "Time"]].head(3).to_string(index=False))
    
    total = len(donnees_datees)
    fin_apprentissage = total * 70 // 100
    fin_validation = total * 85 // 100

    apprentissage = donnees_datees.iloc[:fin_apprentissage]
    validation = donnees_datees.iloc[fin_apprentissage:fin_validation]
    test = donnees_datees.iloc[fin_validation:]

    print("\nDécoupage chronologique")
    print(f"Apprentissage : {len(apprentissage)} relevés")
    print(f"Validation    : {len(validation)} relevés")
    print(f"Test final    : {len(test)} relevés")
    
    print(donnees_datees[["Date", "Time"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()