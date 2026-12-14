import streamlit as st
from PIL import Image

import recommandation as rec

st.set_page_config(page_title="Recommandation Chanel", layout="wide")
st.title("Recommandation de produits Chanel")
st.caption("Recherche par image, par texte ou combinée : les 10 produits les plus similaires.")

TOP_K = 10


@st.cache_resource(show_spinner="Chargement du moteur...")
def moteur():
    return rec.get_moteur()


def afficher(res, combine=False):
    """Affiche les résultats : image, titre, catégorie, prix, score, lien."""
    if res.empty:
        st.warning("Aucun résultat : saisissez une description plus précise.")
        return
    for debut in range(0, len(res), 5):                       # 2 lignes de 5 produits
        cols = st.columns(5)
        for col, (rang, p) in zip(cols, res.iloc[debut:debut + 5].iterrows()):
            with col:
                if p["image_path"]:
                    st.image(p["image_path"])
                else:
                    st.markdown("*(pas d'image disponible)*")
                st.markdown(f"**{rang + 1}. {p['title']}**")
                st.caption(f"{p['category2_code']} · {p['price_eur']:.0f} €")
                if combine:
                    st.caption(f"image {p['score_image']:.2f} · texte {p['score_text']:.2f}")
                else:
                    st.caption(f"similarité cosinus : {p['score']:.2f}")
                if isinstance(p["itemurl"], str) and p["itemurl"].startswith("http"):
                    st.markdown(f"[Voir le produit]({p['itemurl']})")


def lire_image(fichier):
    return Image.open(fichier) if fichier is not None else None


moteur()
onglet_img, onglet_txt, onglet_comb = st.tabs(["Recherche par image", "Recherche par texte", "Recherche combinée"])

with onglet_img:
    f = st.file_uploader("Chargez une image de produit", type=["jpg", "jpeg", "png", "webp"], key="img")
    if f is not None:
        img = lire_image(f)
        st.image(img, caption="Image requête", width=200)
        with st.spinner("Recherche..."):
            afficher(rec.recommend_image(img, TOP_K))

with onglet_txt:
    txt = st.text_input("Décrivez le produit (ex : Schwarze Handtasche aus Lammleder)", key="txt")
    if st.button("Rechercher", key="btn_txt") and txt.strip():
        afficher(rec.recommend_text(txt, TOP_K))

with onglet_comb:
    f2 = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"], key="img2")
    txt2 = st.text_input("Description", key="txt2")
    alpha = st.slider("Poids de l'image (le reste va au texte)", 0.0, 1.0, 0.7, 0.05,
                      help="0,7 = valeur validée par validation croisée dans le notebook")
    if st.button("Rechercher", key="btn_comb"):
        if f2 is None or not txt2.strip():
            st.warning("Fournissez une image ET un texte.")
        else:
            img2 = lire_image(f2)
            with st.spinner("Recherche..."):
                afficher(rec.recommend_combined(img2, txt2, alpha, TOP_K), combine=True)
            st.caption("Les résultats sont classés par score fusionné (z-score image/texte), pas par un cosinus.")