import streamlit as st
from PIL import Image

import recommandation as rec

TOP_K = 10
EXEMPLES = ["18 Karat Weißgold Diamanten", "Schwarz Gläser Grau", "Handtasche Lammleder schwarz", "Parfum"]

st.set_page_config(page_title="Chanel · Recommandation", page_icon="◼", layout="wide")
#un peu d'ergonomie :)
st.markdown("""
<style>
html, body, [class*="css"] { font-family: "Helvetica Neue", Arial, sans-serif; }
.block-container { padding-top: 2rem; max-width: 1300px; }
h1 { font-family: Georgia, "Times New Roman", serif; font-weight: 400; letter-spacing: .25em;
     text-transform: uppercase; text-align: center; margin-bottom: 0; }
.sous-titre { text-align: center; color: #8a8a8a; letter-spacing: .12em; font-size: .85rem;
              text-transform: uppercase; margin: .2rem 0 1.5rem 0; }
.stTabs [data-baseweb="tab-list"] { justify-content: center; gap: 2rem; }
.stTabs [data-baseweb="tab"] { letter-spacing: .1em; text-transform: uppercase; font-size: .85rem; }
div[data-testid="stImage"] img { border: 1px solid rgba(128,128,128,.25); border-radius: 4px; }
.rang { display:inline-block; background:#000; color:#fff; font-size:.75rem; border-radius:50%;
        width:1.6rem; height:1.6rem; line-height:1.6rem; text-align:center; margin-right:.4rem; }
.titre { font-size:.9rem; font-weight:600; line-height:1.25; min-height:2.3rem; }
.tag { display:inline-block; font-size:.68rem; letter-spacing:.06em; text-transform:uppercase;
       border:1px solid rgba(128,128,128,.5); border-radius:3px; padding:.05rem .4rem; margin:.25rem 0; }
.prix { font-size:.95rem; font-family: Georgia, serif; }
.barre { height:4px; background:rgba(128,128,128,.25); border-radius:2px; margin:.35rem 0 .1rem 0; }
.barre > div { height:4px; background:#000; border-radius:2px; }
@media (prefers-color-scheme: dark) { .rang { background:#fff; color:#000; } .barre > div { background:#fff; } }
.vide { text-align:center; color:#8a8a8a; padding:3rem 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement des modèles (la première fois, CLIP se télécharge : environ 600 Mo)...")
def moteur():
    """Charge le moteur ET CLIP une seule fois : les recherches par image sont ensuite rapides."""
    m = rec.get_moteur()
    if m._clip is None:
        m._charger_clip()
    return m


m = moteur()


# ---------- affichage ----------
def afficher(res, combine=False):
    if res.empty:
        st.markdown('<div class="vide">Aucun résultat. Essayez une description plus précise.</div>',
                    unsafe_allow_html=True)
        return
    st.subheader(f"{len(res)} produits recommandés")
    smin, smax = float(res["score"].min()), float(res["score"].max())
    for debut in range(0, len(res), 5):
        cols = st.columns(5, gap="medium")
        for col, (i, p) in zip(cols, res.iloc[debut:debut + 5].iterrows()):
            with col:
                if isinstance(p["image_path"], str):
                    st.image(p["image_path"])
                else:
                    st.markdown('<div class="vide">Pas d\'image<br>disponible</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="titre"><span class="rang">{i + 1}</span>{p["title"]}</div>',
                            unsafe_allow_html=True)
                st.markdown(f'<span class="tag">{p["category2_code"]}</span>', unsafe_allow_html=True)
                st.markdown(f'<div class="prix">{p["price_eur"]:,.0f} €</div>'.replace(",", " "),
                            unsafe_allow_html=True)
                part = 1.0 if smax == smin else (p["score"] - smin) / (smax - smin)
                st.markdown(f'<div class="barre"><div style="width:{20 + 80 * part:.0f}%"></div></div>',
                            unsafe_allow_html=True)
                if combine:
                    st.caption(f"image {p['score_image']:.2f} · texte {p['score_text']:.2f}")
                else:
                    st.caption(f"cosinus {p['score']:.2f}")
                if isinstance(p["itemurl"], str) and p["itemurl"].startswith("http"):
                    st.markdown(f"[Voir sur chanel.com]({p['itemurl']})")
    if combine:
        st.caption("Classement par score fusionné (z-score image + texte) : ce n'est pas un cosinus.")


def lire_image(fichier):
    try:
        return Image.open(fichier)
    except Exception:
        st.error("Fichier image illisible. Utilisez un JPG, PNG ou WEBP.")
        return None


st.title("Chanel")
st.markdown('<div class="sous-titre">Recommandation de produits par image et par texte</div>',
            unsafe_allow_html=True)

onglet_img, onglet_txt, onglet_comb = st.tabs(["Par image", "Par texte", "Image + texte"])

# ---- Option 1 ----
with onglet_img:
    f = st.file_uploader("Chargez une image de produit", type=["jpg", "jpeg", "png", "webp"], key="img")
    if f is not None:
        img = lire_image(f)
        if img is not None:
            g, d = st.columns([1, 4])
            g.image(img, caption="Votre image")
            with d:
                with st.spinner("Recherche des produits les plus proches..."):
                    res = rec.recommend_image(img, TOP_K)
            afficher(res)
    else:
        st.markdown('<div class="vide">Chargez une image pour voir les 10 produits les plus proches visuellement.</div>',
                    unsafe_allow_html=True)

# ---- Option 2 ----
with onglet_txt:
    if "txt" not in st.session_state:
        st.session_state["txt"] = ""
    st.caption("Exemples (les titres du catalogue sont en allemand) :")
    cols = st.columns(len(EXEMPLES))
    for c, ex in zip(cols, EXEMPLES):
        if c.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["txt"] = ex
    with st.form("form_texte"):
        saisie = st.text_input("Décrivez le produit recherché", value=st.session_state["txt"])
        ok = st.form_submit_button("Rechercher")
    requete = saisie.strip() if ok else st.session_state["txt"].strip()
    if requete:
        with st.spinner("Recherche..."):
            res = rec.recommend_text(requete, TOP_K)
        st.caption(f"Requête : « {requete} »")
        afficher(res)

# ---- Option 3 ----
with onglet_comb:
    g, d = st.columns(2)
    f2 = g.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"], key="img2")
    txt2 = d.text_input("Description", key="txt2", placeholder="ex : Schwarz Gläser Grau")
    alpha = d.slider("Poids de l'image", 0.0, 1.0, 0.7, 0.05,
                     help="0 = texte seul, 1 = image seule. 0,7 est la valeur validée par validation croisée.")
    d.caption(f"Image {alpha:.0%} · Texte {1 - alpha:.0%}")
    if f2 is not None and txt2.strip():
        img2 = lire_image(f2)
        if img2 is not None:
            with st.spinner("Fusion des similarités image et texte..."):
                res = rec.recommend_combined(img2, txt2, alpha, TOP_K)
            afficher(res, combine=True)
    else:
        st.markdown('<div class="vide">Fournissez une image ET un texte.</div>', unsafe_allow_html=True)