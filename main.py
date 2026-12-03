from evaluation_sru import main as evaluer_et_simuler
from exploration_sru import main as explorer
from modeles_sru import main as comparer_modeles
from pretraitement_sru import main as preparer_donnees


def main():
    preparer_donnees()
    explorer()
    comparer_modeles()
    evaluer_et_simuler()


if __name__ == "__main__":
    main()