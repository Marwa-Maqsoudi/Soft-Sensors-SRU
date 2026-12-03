
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from modeles_sru import entrainer_mlp
from regresseurs_sru import construire_regresseurs
from pathlib import Path
from scipy.stats import probplot
import matplotlib.pyplot as plt

def scores_cusum(residus, centre, echelle, k=0.5):
    """Calcule le score CUSUM bilatéral à chaque relevé."""
    positif = 0.0
    negatif = 0.0
    scores = []

    for residu in residus:
        z = (residu - centre) / echelle
        positif = max(0.0, positif + z - k)
        negatif = max(0.0, negatif - z - k)
        scores.append(max(positif, negatif))

    return np.asarray(scores)

def detecter_gel(valeurs, longueur=10):
    """Signale une suite de valeurs identiques de longueur suffisante."""
    gel = np.zeros(len(valeurs), dtype=bool)
    consecutifs = 1

    for i in range(1, len(valeurs)):
        if valeurs[i] == valeurs[i - 1]:
            consecutifs += 1
        else:
            consecutifs = 1

        gel[i] = consecutifs >= longueur

    return gel

def enregistrer_4plot(numeros_releves, residus, gaz, nom_modele):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sequence, retard, histogramme, qq = axes.ravel()

    sequence.plot(numeros_releves, residus, linewidth=0.8)
    sequence.axhline(0, color="gray", linestyle="--")
    sequence.set_title("Séquence des résidus")
    sequence.set_xlabel("Numéro de relevé dans le CSV")
    sequence.set_ylabel("Estimation − mesure")

    retard.scatter(residus[:-1], residus[1:], s=8, alpha=0.35)
    retard.set_title("Résidus successifs")
    retard.set_xlabel("e(k)")
    retard.set_ylabel("e(k+1)")

    histogramme.hist(residus, bins=35, edgecolor="white")
    histogramme.axvline(0, color="gray", linestyle="--")
    histogramme.set_title("Distribution des résidus")
    histogramme.set_xlabel("Résidu sur l’échelle du CSV")
    histogramme.set_ylabel("Effectif")

    probplot(residus, dist="norm", plot=qq)
    qq.set_title("Q-Q plot normal")
    qq.set_xlabel("Quantiles théoriques")
    qq.set_ylabel("Quantiles observés")

    for axe in axes.ravel():
        axe.grid(alpha=0.2)

    fig.suptitle(f"{gaz} — Diagnostic des résidus — {nom_modele}")
    fig.tight_layout()

    dossier = Path(__file__).resolve().parent / "resultats" / "figures"
    dossier.mkdir(parents=True, exist_ok=True)
    sortie = dossier / f"05_residus_{gaz}.png"
    fig.savefig(sortie, dpi=150)
    plt.close(fig)
    print(f"4-plot enregistré dans {sortie}")
    
def main():
    X_sans_retard, X_avec_retard, y = construire_regresseurs()

    total_original = len(y) + 1
    fin_apprentissage = total_original * 70 // 100
    fin_validation = total_original * 85 // 100

    apprentissage = y.index < fin_apprentissage
    validation = (y.index >= fin_apprentissage) & (y.index < fin_validation)
    test = y.index >= fin_validation

    X_app = X_avec_retard.loc[apprentissage]
    X_val = X_avec_retard.loc[validation]
    X_test = X_avec_retard.loc[test]

    print(f"Test final : {test.sum()} relevés")
    numeros_releves = y.index[test] + 1
    rejeu = pd.DataFrame({"releve": numeros_releves})
    coupure = rejeu["releve"].between(9001, 9120)
    rejeu["source"] = np.where(coupure, "soft_sensor", "analyseur")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    
    for ligne, gaz in enumerate(("H2S", "SO2")):        
        y_app = y.loc[apprentissage, gaz]
        y_val = y.loc[validation, gaz]
        y_test = y.loc[test, gaz].to_numpy()

        if gaz == "H2S":
            modele = LinearRegression().fit(X_app, y_app)
            predictions = modele.predict(X_test)
            predictions_val = modele.predict(X_val)
            nom_modele = "Linéaire avec retard 1"

            reference = LinearRegression().fit(
                X_sans_retard.loc[apprentissage], y_app
            )
            predictions_reference = reference.predict(X_sans_retard.loc[test])
            nom_reference = "Linéaire sans retard"
        else:
            scaler, modele, _, _ = entrainer_mlp(
                X_app, y_app, X_val, y_val, neurones=8
            )
            predictions = modele.predict(scaler.transform(X_test))
            predictions_val = modele.predict(scaler.transform(X_val))
            nom_modele = "MLP 8 neurones avec retard 1"

            reference = LinearRegression().fit(X_app, y_app)
            predictions_reference = reference.predict(X_test)
            nom_reference = "Linéaire avec retard 1"

        rmse = root_mean_squared_error(y_test, predictions)
        rmse_reference = root_mean_squared_error(y_test, predictions_reference)
        mae = mean_absolute_error(y_test, predictions)
        biais = np.mean(predictions - y_test)
        correlation = np.corrcoef(y_test, predictions)[0, 1]
        gain = (1 - rmse / rmse_reference) * 100

        print(f"\n{gaz} — {nom_modele}")
        print(f"RMSE               : {rmse:.6f}")
        print(f"MAE                : {mae:.6f}")
        print(f"Biais              : {biais:+.6f}")
        print(f"Corrélation R      : {correlation:.6f}")
        print(f"RMSE de référence  : {rmse_reference:.6f} ({nom_reference})")
        print(f"Gain de RMSE       : {gain:+.2f} %")
        enregistrer_4plot(
            numeros_releves,
            predictions - y_test,
            gaz,
            nom_modele,
        )
        
        axe_suivi, axe_erreur = axes[ligne]

        axe_suivi.plot(numeros_releves, y_test, label="Mesure", linewidth=0.9)
        axe_suivi.plot(numeros_releves, predictions, label="Estimation", linewidth=0.9)
        axe_suivi.set_title(f"{gaz} — {nom_modele}")
        axe_suivi.set_ylabel("Valeur sur l'échelle du CSV")
        axe_suivi.legend()
        axe_suivi.grid(alpha=0.25)

        axe_erreur.plot(numeros_releves, predictions - y_test, linewidth=0.8)
        axe_erreur.axhline(0, color="gray", linestyle="--")
        axe_erreur.set_title(f"{gaz} — Erreur au fil des relevés")
        axe_erreur.set_ylabel("Estimation − mesure")
        axe_erreur.grid(alpha=0.25)
        
        rejeu[f"{gaz}_mesure_reference"] = y_test
        rejeu[f"{gaz}_estimation"] = predictions
        rejeu[f"{gaz}_analyseur"] = rejeu[f"{gaz}_mesure_reference"].mask(coupure)
        rejeu[f"{gaz}_publie"] = rejeu[f"{gaz}_analyseur"].fillna(
            rejeu[f"{gaz}_estimation"]
        )

        rmse_coupure = root_mean_squared_error(
            rejeu.loc[coupure, f"{gaz}_mesure_reference"],
            rejeu.loc[coupure, f"{gaz}_publie"],
        )
        print(f"RMSE pendant la coupure : {rmse_coupure:.6f}")

        residus_val = y_val.to_numpy() - predictions_val
        centre = np.median(residus_val)
        mad = np.median(np.abs(residus_val - centre))
        echelle = max(1.4826 * mad, 1e-8)

        scores_val = scores_cusum(residus_val, centre, echelle)
        seuil = max(20.0, 1.10 * scores_val.max())

        debut = int(np.flatnonzero(coupure.to_numpy())[0])
        duree = len(y_test) - debut

        print(f"\nSupervision CUSUM {gaz} (seuil : {seuil:.2f})")

        for scenario in ("Sans panne", "Biais", "Dérive", "Gel"):
            analyseur = y_test.copy()

            if scenario == "Biais":
                analyseur[debut:] += 0.10
            elif scenario == "Dérive":
                analyseur[debut:] += np.linspace(0.0, 0.15, duree)
            elif scenario == "Gel":
                analyseur[debut:] = analyseur[debut - 1]

            scores = scores_cusum(analyseur - predictions, centre, echelle)
            # Compter les franchissements, même si le score reste élevé ensuite.
            au_dessus = scores > seuil
            alarmes = np.flatnonzero(au_dessus & ~np.r_[False, au_dessus[:-1]])

            secours = np.logical_or.accumulate(au_dessus)
            publie = np.where(secours, predictions, analyseur)

            rmse_analyseur = root_mean_squared_error(y_test, analyseur)
            rmse_publiee = root_mean_squared_error(y_test, publie)

            print(
                f"  {scenario} — secours : {secours.sum()} relevés | "
                f"RMSE analyseur : {rmse_analyseur:.6f} | "
                f"RMSE publiée : {rmse_publiee:.6f}"
            )
            
            gel_detecte = detecter_gel(analyseur)
            secours_combine = np.logical_or.accumulate(au_dessus | gel_detecte)
            publie_combine = np.where(secours_combine, predictions, analyseur)
            rmse_combinee = root_mean_squared_error(y_test, publie_combine)

            gels = np.flatnonzero(gel_detecte)
            gels_apres_panne = gels[gels >= debut]

            print(
                f"  {scenario} — CUSUM + gel : {secours_combine.sum()} relevés "
                f"en secours | RMSE publiée : {rmse_combinee:.6f}"
            )

            if scenario == "Sans panne":
                print(f"    Relevés signalés gel sans panne : {gels.size}")
            elif scenario == "Gel" and gels_apres_panne.size:
                premier_gel = int(gels_apres_panne[0])
                print(
                    f"    Gel signalé au relevé {numeros_releves[premier_gel]} | "
                    f"délai : {premier_gel - debut} relevés"
                )
            
            if scenario == "Sans panne":
                print(f"  {scenario} : {alarmes.size} fausse(s) alarme(s)")
                continue

            avant = alarmes[alarmes < debut]
            apres = alarmes[alarmes >= debut]
            print(f"  {scenario} : {avant.size} fausse(s) alarme(s) avant la panne")

            if apres.size:
                premiere = int(apres[0])
                print(
                    f"    Alarme au relevé {numeros_releves[premiere]}, "
                    f"délai : {premiere - debut} relevés"
                )
            elif au_dessus[debut]:
                print("    Alarme déjà active au début, aucun nouveau déclenchement")
            else:
                print("    Aucune alarme après le début de la panne")
        
    for axe in axes[-1]:
        axe.set_xlabel("Numéro de relevé dans le CSV")

    fig.tight_layout()
    chemin = (
        Path(__file__).resolve().parent
        / "resultats" / "figures" / "03_evaluation_sru.png"
    )
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"\nFigure enregistrée dans {chemin}")
    
    chemin_rejeu = chemin.parent.parent / "04_rejeu_coupure_sru.csv"
    rejeu.to_csv(chemin_rejeu, index=False)

    print(f"\nRelevés en mode secours : {coupure.sum()}")
    print(f"Rejeu enregistré dans {chemin_rejeu}")
    
    zoom = rejeu.loc[rejeu["releve"].between(8970, 9150)]
    fig_rejeu, axes_rejeu = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    for axe, gaz in zip(axes_rejeu, ("H2S", "SO2")):
        axe.axvspan(9000.5, 9120.5, color="gray", alpha=0.18, label="Coupure simulée")
        axe.plot(
            zoom["releve"], zoom[f"{gaz}_mesure_reference"],
            linestyle="--", color="tab:blue", label="Mesure de référence",
        )
        axe.plot(
            zoom["releve"], zoom[f"{gaz}_publie"],
            color="tab:orange", label="Valeur publiée",
        )
        axe.set_ylabel(f"{gaz} — échelle du CSV")
        axe.grid(alpha=0.25)
        axe.legend()

    axes_rejeu[-1].set_xlabel("Numéro de relevé dans le CSV")
    fig_rejeu.suptitle("SRU — Rejeu d'une coupure commune de l'analyseur")
    fig_rejeu.tight_layout()

    chemin_figure_rejeu = chemin.parent / "04_rejeu_coupure_sru.png"
    fig_rejeu.savefig(chemin_figure_rejeu, dpi=150)
    plt.close(fig_rejeu)
    print(f"Figure du rejeu enregistrée dans {chemin_figure_rejeu}")


if __name__ == "__main__":
    main()
