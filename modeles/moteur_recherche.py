import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

CLIP_NAME = "openai/clip-vit-base-patch32"


def resize_pad(im, size=224):
    """Même prétraitement que dans le notebook : redimensionnement sans déformation, fond blanc."""
    from PIL import Image
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)                       # transparence -> blanc
    im = bg.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def zscore_ligne(s):
    """Centre et réduit un vecteur de similarités (une requête contre tout le catalogue)."""
    return (s - s.mean()) / (s.std() + 1e-9)


def fusion(sim_img, sim_txt, alpha):
    """Fusion retenue : somme pondérée après z-score. alpha = poids de l'image (0 = texte seul, 1 = image seule)."""
    return alpha * zscore_ligne(sim_img) + (1 - alpha) * zscore_ligne(sim_txt)


def top_k_sans_doublon(scores, titres, k=10, exclure=None):
    """Indices des k meilleurs scores, en gardant un seul produit par titre identique
    (les variantes d'un même produit encombreraient sinon les résultats)."""
    scores = np.asarray(scores, dtype=float).copy()
    if exclure is not None:
        scores[exclure] = -np.inf
    vus, out = set(), []
    for i in np.argsort(-scores):
        if not np.isfinite(scores[i]):
            break
        t = titres[i]
        if t in vus:
            continue
        vus.add(t)
        out.append(int(i))
        if len(out) == k:
            break
    return out


class Moteur:
    def __init__(self, dossier="modeles", charger_clip=True):
        self.dir = Path(dossier)
        self.cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.cat = pd.read_csv(self.dir / "catalogue.csv")
        self.titres = self.cat["title_clean"].fillna("").astype(str).tolist()
        self.alpha = float(self.cfg["alpha"])

        # produits qui ont une image : ligne de la matrice image <-> ligne du catalogue
        self.avec_image = np.where(self.cat["row_img"].values >= 0)[0]
        order = np.argsort(self.cat.loc[self.avec_image, "row_img"].values)
        self.avec_image = self.avec_image[order]                     # self.avec_image[j] = ligne catalogue de l'image j
        self.X_img = np.load(self.dir / "clip_image.npy")
        assert len(self.X_img) == len(self.avec_image), "matrice image et catalogue désalignés"

        self.vec_txt = joblib.load(self.dir / "tfidf_caracteres_vectorizer.pkl")
        self.X_txt = sp.load_npz(self.dir / "tfidf_caracteres.npz").tocsr()
        assert self.X_txt.shape[0] == len(self.cat), "matrice texte et catalogue désalignés"

        self._clip = None
        if charger_clip:
            self._charger_clip()

    # ---------- encodage des requêtes ----------
    def _charger_clip(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self._torch = torch
        self._clip = CLIPModel.from_pretrained(CLIP_NAME).eval()
        self._proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    def encoder_image(self, pil_image):
        """Image -> vecteur CLIP (512,) normalisé, avec le même pipeline que le notebook."""
        if self._clip is None:
            self._charger_clip()
        x = self._proc(images=[resize_pad(pil_image)], return_tensors="pt")["pixel_values"]
        with self._torch.no_grad():
            h = self._clip.vision_model(pixel_values=x)
            v = self._clip.visual_projection(h.pooler_output)[0].numpy()
        return v / (np.linalg.norm(v) + 1e-12)

    def encoder_texte(self, texte):
        """Texte -> vecteur TF-IDF caractères (même nettoyage que le notebook : minuscules, espaces simples)."""
        t = " ".join(str(texte).lower().split())
        return self.vec_txt.transform([t])

    # ---------- similarités sur tout le catalogue ----------
    def sim_image(self, v_img):
        """Similarité cosinus requête-image contre les 919 images -> vecteur (919,)."""
        return self.X_img @ v_img

    def sim_texte(self, v_txt):
        """Similarité cosinus requête-texte contre les 1382 titres -> vecteur (1382,)."""
        return np.asarray((self.X_txt @ v_txt.T).todense()).ravel()

    # ---------- les trois fonctions de l'application ----------
    def _resultat(self, idx_cat, scores):
        r = self.cat.iloc[idx_cat].copy()
        r["score"] = scores
        return r.reset_index(drop=True)

    def recherche_texte(self, texte, k=10):
        """Option 2 : 1382 produits cherchables (avec ou sans image)."""
        v = self.encoder_texte(texte)
        if v.nnz == 0:                       # requête vide ou sans aucune séquence de lettres connue
            return self.cat.iloc[0:0].assign(score=[])
        s = self.sim_texte(v)
        idx = top_k_sans_doublon(s, self.titres, k)
        return self._resultat(idx, s[idx])

    def recherche_image(self, pil_image, k=10):
        """Option 1 : 919 produits cherchables (ceux qui ont une image)."""
        s = self.sim_image(self.encoder_image(pil_image))
        titres_img = [self.titres[i] for i in self.avec_image]
        idx = top_k_sans_doublon(s, titres_img, k)
        return self._resultat(self.avec_image[idx], s[idx])

    def recherche_combinee(self, pil_image, texte, k=10, alpha=None):
        """Option 3 : fusion z-score sur les 919 produits qui ont image et titre."""
        a = self.alpha if alpha is None else float(alpha)
        s_i = self.sim_image(self.encoder_image(pil_image))
        s_t = self.sim_texte(self.encoder_texte(texte))[self.avec_image]
        s = fusion(s_i, s_t, a)
        titres_img = [self.titres[i] for i in self.avec_image]
        idx = top_k_sans_doublon(s, titres_img, k)
        return self._resultat(self.avec_image[idx], s[idx])
