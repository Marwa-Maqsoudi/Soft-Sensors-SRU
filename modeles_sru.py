from copy import deepcopy

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from config import GRAINE
from regresseurs_sru import construire_regresseurs


def entrainer_mlp(X_app, y_app, X_val, y_val, neurones):
    """Entraîne un MLP et conserve le modèle de la meilleure époque."""
    scaler = StandardScaler()
    X_app_standardise = scaler.fit_transform(X_app)
    X_val_standardise = scaler.transform(X_val)

    modele = MLPRegressor(
        hidden_layer_sizes=(neurones,),
        solver="adam",
        random_state=GRAINE,
    )

    meilleure_rmse = float("inf")
    meilleur_modele = None
    meilleure_epoque = 0
    courbe = []

    for epoque in range(1, 201):
        modele.partial_fit(X_app_standardise, y_app)
        predictions = modele.predict(X_val_standardise)
        rmse = root_mean_squared_error(y_val, predictions)
        courbe.append(rmse)

        if rmse < meilleure_rmse:
            meilleure_rmse = rmse
            meilleur_modele = deepcopy(modele)
            meilleure_epoque = epoque

        if epoque - meilleure_epoque >= 20:
            break

    return scaler, meilleur_modele, meilleure_epoque, courbe


def enregistrer_courbes_mlp(meilleurs_mlp, references_lineaires):
    dossier = Path(__file__).resolve().parent / "resultats" / "figures"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / "02_apprentissage_mlp_sru.png"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for axe, gaz in zip(axes, ("H2S", "SO2")):
        neurones, meilleure_epoque, courbe = meilleurs_mlp[gaz]
        axe.plot(range(1, len(courbe) + 1), courbe, label="MLP")
        axe.axhline(
            references_lineaires[gaz],
            linestyle="--",
            color="tab:orange",
            label="Linéaire avec retard 1",
        )
        axe.scatter(
            meilleure_epoque,
            courbe[meilleure_epoque - 1],
            color="tab:green",
            label=f"Meilleure époque ({meilleure_epoque})",
        )
        axe.set_title(f"{gaz} — MLP à {neurones} neurones")
        axe.set_xlabel("Époque")
        axe.set_ylabel("RMSE de validation")
        axe.grid(alpha=0.25)
        axe.legend()

    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"\nCourbes enregistrées dans {chemin}")


def main():
    X_sans_retard, X_avec_retard, y = construire_regresseurs()

    # Garder les coupures de la phase 2 sur les indices du CSV original.
    total_original = len(y) + 1
    fin_apprentissage = total_original * 70 // 100
    fin_validation = total_original * 85 // 100

    apprentissage = y.index < fin_apprentissage
    validation = (y.index >= fin_apprentissage) & (y.index < fin_validation)

    print(f"Apprentissage : {apprentissage.sum()} relevés")
    print(f"Validation    : {validation.sum()} relevés")

    versions = (
        ("Sans retard", X_sans_retard),
        ("Avec retard 1", X_avec_retard),
    )
    references_lineaires = {}

    for nom, X in versions:
        print(f"\nLinéaire — {nom}")
        X_app = X.loc[apprentissage]
        X_val = X.loc[validation]

        for gaz in ("H2S", "SO2"):
            y_app = y.loc[apprentissage, gaz]
            y_val = y.loc[validation, gaz]

            modele = LinearRegression()
            modele.fit(X_app, y_app)
            predictions = modele.predict(X_val)
            rmse = root_mean_squared_error(y_val, predictions)

            if nom == "Avec retard 1":
                references_lineaires[gaz] = rmse

            print(f"{gaz} — RMSE validation : {rmse:.6f}")

    print("\nMLP avec retard 1")
    X_app = X_avec_retard.loc[apprentissage]
    X_val = X_avec_retard.loc[validation]
    meilleurs_mlp = {}

    for gaz in ("H2S", "SO2"):
        y_app = y.loc[apprentissage, gaz]
        y_val = y.loc[validation, gaz]
        meilleure_rmse = float("inf")

        for neurones in (8, 16, 32):
            _, _, meilleure_epoque, courbe = entrainer_mlp(
                X_app, y_app, X_val, y_val, neurones
            )
            rmse = courbe[meilleure_epoque - 1]

            if rmse < meilleure_rmse:
                meilleure_rmse = rmse
                meilleurs_mlp[gaz] = (neurones, meilleure_epoque, courbe)

            print(
                f"{gaz} | {neurones:2d} neurones | "
                f"RMSE validation : {rmse:.6f} | "
                f"Meilleure époque : {meilleure_epoque}/{len(courbe)}"
            )

    enregistrer_courbes_mlp(meilleurs_mlp, references_lineaires)


if __name__ == "__main__":
    main()
