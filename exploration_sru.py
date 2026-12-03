from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    racine = Path(__file__).resolve().parent
    donnees = pd.read_csv(racine / "data" / "SRU_data.csv")

    # Les deux panneaux partagent le même axe pour comparer les relevés.
    numeros = range(1, len(donnees) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(numeros, donnees["H2S"], color="tab:blue", linewidth=0.8)
    axes[0].set_ylabel("H₂S")

    axes[1].plot(numeros, donnees["SO2"], color="tab:orange", linewidth=0.8)
    axes[1].set_ylabel("SO₂")
    axes[1].set_xlabel("Numéro de relevé")

    for axe in axes:
        axe.grid(alpha=0.25)

    fig.suptitle("SRU — Mesures brutes de H₂S et SO₂")
    fig.tight_layout()

    chemin = racine / "resultats" / "figures" / "01_exploration_sru.png"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"Graphique enregistré dans {chemin.relative_to(racine)}")
    
    


if __name__ == "__main__":
    main()