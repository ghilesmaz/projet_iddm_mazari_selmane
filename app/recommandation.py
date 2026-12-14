import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent


def _trouver_modeles():
    """Cherche le dossier modeles/ à côté de ce fichier ou dans le dossier parent."""
    for racine in (BASE_DIR, BASE_DIR.parent):
        if (racine / "modeles" / "config.json").exists():
            return racine / "modeles"
    raise FileNotFoundError(
        "Dossier 'modeles' introuvable : faire 'git pull', ou exécuter la partie "
        "« Préparation des modèles » du notebook projet_principal.ipynb."
    )


MODELES = _trouver_modeles()
sys.path.insert(0, str(MODELES))
from moteur_recherche import Moteur, fusion, top_k_sans_doublon  # noqa: E402


@lru_cache(maxsize=1)
def get_moteur():
    """Charge le moteur une seule fois. CLIP (environ 600 Mo) ne se charge qu'à la première requête image."""
    return Moteur(str(MODELES), charger_clip=False)


def _ajouter_image_path(res):
    """Ajoute le chemin complet de l'image (None quand le produit n'a pas d'image)."""
    res = res.copy()
    res["image_path"] = [
        str(MODELES / "images" / f) if isinstance(f, str) and f else None
        for f in res["image_file"]
    ]
    return res


# ---------- encodage ----------
def encode_image(image):
    """Image PIL -> vecteur CLIP (512,) normalisé."""
    return get_moteur().encoder_image(image)


def encode_text(text):
    """Texte -> vecteur TF-IDF caractères (matrice creuse 1 x n)."""
    return get_moteur().encoder_texte(text)


# ---------- les trois recommandations ----------
def recommend_image(image, top_k=10):
    """Option 1 : les produits les plus proches visuellement (CLIP, similarité cosinus)."""
    return _ajouter_image_path(get_moteur().recherche_image(image, k=top_k))


def recommend_text(text, top_k=10):
    """Option 2 : les produits dont le titre est le plus proche (TF-IDF caractères, similarité cosinus).
    Renvoie un tableau vide si le texte est vide ou ne contient aucune lettre connue."""
    return _ajouter_image_path(get_moteur().recherche_texte(text, k=top_k))


def recommend_combined(image, text, alpha=None, top_k=10):
    """Option 3 : fusion image + texte. alpha = poids de l'image (0 = texte seul, 1 = image seule).
    Par défaut alpha = 0,7, valeur retenue dans le notebook (config.json).
    Les scores sont normalisés (z-score) : score n'est PAS un cosinus, voir score_image et score_text."""
    m = get_moteur()
    a = m.alpha if alpha is None else float(alpha)

    s_img = m.sim_image(m.encoder_image(image))                    # (919,)
    s_txt = m.sim_texte(m.encoder_texte(text))[m.avec_image]       # titres des 919 produits avec image
    s = fusion(s_img, s_txt, a)

    titres_img = [m.titres[i] for i in m.avec_image]
    idx = top_k_sans_doublon(s, titres_img, top_k)

    res = m.cat.iloc[m.avec_image[idx]].copy().reset_index(drop=True)
    res["score_image"] = s_img[idx]
    res["score_text"] = s_txt[idx]
    res["score"] = s[idx]
    return _ajouter_image_path(res)


if __name__ == "__main__":
    m = get_moteur()
    produit = m.cat.iloc[m.avec_image[0]]
    image = Image.open(MODELES / "images" / produit["image_file"])
    colonnes = ["title", "category1_code", "category2_code", "score"]

    print("\nRecommandations par image :")
    print(recommend_image(image)[colonnes])

    texte = "Schwarzes Lammleder"
    print("\nRecommandations par texte :")
    print(recommend_text(texte)[colonnes])

    print("\nRecommandations combinées :")
    print(recommend_combined(image, texte)[colonnes + ["score_image", "score_text"]])