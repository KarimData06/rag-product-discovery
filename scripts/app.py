"""Interface web de démonstration (Streamlit).
Lancement : streamlit run scripts/app.py --server.headless true"""
import sys
import time
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))     # pour trouver assistant.py, retriever.py, grounded.py
from assistant import Assistant, GATE, OUT_GATE

st.set_page_config(page_title="Assistant produits", page_icon="🛍️", layout="wide")


@st.cache_resource(show_spinner="Chargement du système (environ 40 secondes)...")
def charger_le_systeme():
    systeme = Assistant()                   # moteur de recherche + modèle de langage
    systeme.search_base("phone case")       # échauffement : la première recherche est plus lente
    systeme.g.rewrite("phone cooling")      # échauffement du modèle de langage
    return systeme


A = charger_le_systeme()


def texte_sur(texte):
    """Neutralise les caractères que Streamlit prendrait pour du formatage ($, *, _ ...)."""
    for caractere in ["$", "*", "_", "`", "#"]:
        texte = texte.replace(caractere, "\\" + caractere)
    return texte


# ---------- barre latérale ----------
st.sidebar.title("🛍️ Assistant produits")
st.sidebar.write("Catalogue : 37 386 accessoires de téléphone et de montre (Amazon Reviews 2023).")
montrer_images = st.sidebar.checkbox("Afficher les images (internet requis)", value=True)
st.sidebar.markdown("**Exemples de demandes**")
exemples = ["rugged case for iPhone 11",
            "wireless charger under $30 for Galaxy S21, at least 4 stars",
            "something to keep my phone cool while gaming",
            "cell phone cleaning kit",
            "wireless earbuds",
            "running shoes for men"]
for exemple in exemples:
    if st.sidebar.button(exemple, key="exemple_" + exemple):
        st.session_state["a_lancer"] = exemple


# ---------- affichage ----------
def afficher_avis(asin):
    avis = A.g.complaints(asin)
    if avis.get("note"):
        st.info(avis["note"])
        return
    if len(avis["points"]) == 0:
        st.write("Aucun extrait exploitable (les avis parlent surtout du vendeur).")
        return
    st.caption(f"Extraits copiés tels quels, d'après {avis['n_reviews']} avis à 1-2 étoiles conservés")
    for point in avis["points"]:
        st.markdown(f"> ({point['stars']} étoile(s)) " + texte_sur(point["quote"]))


def afficher_carte(ligne, recommande):
    with st.container(border=True):
        colonne_image, colonne_texte = st.columns([1, 7])
        with colonne_image:
            adresse = A.r.P.image_url.iloc[int(ligne.row)]
            if montrer_images and isinstance(adresse, str):
                st.image(adresse, width=90)
        with colonne_texte:
            if recommande:
                st.markdown("**⭐ Recommandé**")
            st.markdown("**" + texte_sur(ligne.title[:120]) + "**")
            if pd.notna(ligne.price):
                prix = f"{ligne.price:.2f} $"
            else:
                prix = "prix non indiqué"
            st.caption(texte_sur(f"{prix}  |  {ligne.rating} étoiles ({ligne.n_reviews} avis)  {ligne.price_note}"))
            if st.button("Voir les avis critiques", key=f"avis_{ligne.rank}_{ligne.parent_asin}"):
                afficher_avis(ligne.parent_asin)


def afficher_resultat(resultat):
    info = resultat["info"]
    parse = info["parsed"]
    st.subheader("Demande : " + texte_sur(resultat["demande"]))

    # ce que les règles ont compris
    contraintes = []
    if parse.max_price is not None:
        contraintes.append(f"prix max {parse.max_price:.0f} $")
    if parse.min_rating is not None:
        contraintes.append(f"au moins {parse.min_rating:.0f} étoiles")
    for modele, _ in parse.models:
        contraintes.append("modèle : " + modele)
    if len(contraintes) == 0:
        contraintes.append("aucune contrainte détectée")
    st.caption(texte_sur("Contraintes comprises par les règles : " + ", ".join(contraintes)
                         + f"  |  similarité du meilleur produit : {info['top_dense']:.2f}"
                         + f"  |  durée totale : {resultat['duree_totale']:.0f} s"))

    if resultat["zone"] == "vide":
        st.warning("Aucun produit ne respecte ces filtres (prix, étoiles).")
        return

    if resultat["zone"] == "hors_catalogue":
        st.info("Ce catalogue contient surtout des accessoires de téléphone et de montre. "
                "Je n'ai rien trouvé de proche de cette demande.")
        st.write("Produits les plus proches (probablement pas ce que vous cherchez) :")
        for ligne in resultat["cartes"].itertuples():
            afficher_carte(ligne, False)
        return

    if resultat["mots"]:
        st.caption(texte_sur(f"Demande floue : reformulée par le modèle de langage en « {resultat['mots']} »"))

    # la recommandation
    reco = resultat["reco"]
    meilleur = None
    if not reco["ok"]:
        st.warning("Le modèle n'a pas donné de réponse exploitable.")
    elif reco["best"] == "none":
        st.info("Aucun produit ne correspond clairement à cette demande. Les plus proches sont listés ci-dessous.")
    else:
        meilleur = reco["best_row"]
        titre = A.r.P.title.iloc[meilleur]
        st.success("**Meilleur choix :** " + texte_sur(titre[:120]))
        for raison in reco["reasons"]:
            st.markdown("- " + texte_sur(raison["quote"]))
        if len(reco["reasons"]) == 0:
            st.caption("Cette fiche contient peu de détails en dehors de son titre.")

    # les cartes
    st.subheader("Résultats")
    for ligne in resultat["cartes"].itertuples():
        afficher_carte(ligne, int(ligne.row) == meilleur)


# ---------- la recherche ----------
def lancer_recherche(demande):
    debut = time.time()
    resultat = {"demande": demande, "zone": "ok", "mots": None}
    with st.status("Analyse de la demande...", expanded=True) as etat:
        st.write("1. Recherche par mots et par sens dans 37 386 produits")
        res0, info, duree = A.search_base(demande)
        resultat["info"] = info
        if res0.empty:
            resultat["zone"] = "vide"
            etat.update(label="Aucun produit ne correspond", state="complete")
            resultat["duree_totale"] = time.time() - debut
            return resultat
        if info["top_dense"] < OUT_GATE:
            resultat["zone"] = "hors_catalogue"
            resultat["cartes"] = res0.head(3)
            etat.update(label="Demande hors catalogue", state="complete")
            resultat["duree_totale"] = time.time() - debut
            return resultat

        res = res0.head(8)
        if info["top_dense"] < GATE:
            st.write("2. Demande floue : reformulation par le modèle de langage (10 à 25 secondes)")
            res, mots, _ = A.refine(demande, res0, info)
            resultat["mots"] = mots

        candidats = res                       # avec un budget, les produits à prix connu passent devant
        if info["parsed"].max_price is not None:
            avec_prix = res[res.price_known == True]
            sans_prix = res[res.price_known == False]
            candidats = pd.concat([avec_prix, sans_prix]).reset_index(drop=True)

        question = info["parsed"].text
        if resultat["mots"]:
            question = question + ". " + resultat["mots"]

        st.write("3. Choix du meilleur produit par le modèle de langage (10 à 15 secondes)")
        resultat["reco"] = A.g.pick_best(demande, candidats, reason_query=question)
        resultat["cartes"] = candidats.head(5)
        etat.update(label="Terminé", state="complete", expanded=False)
    resultat["duree_totale"] = time.time() - debut
    return resultat


# ---------- page principale ----------
st.title("🛍️ Assistant de recherche de produits")
st.caption("Recherche par mots et par sens, filtres exacts, modèle de langage local, "
           "preuves copiées depuis les fiches et les avis")

with st.form("formulaire"):
    saisie = st.text_input("Votre demande (en anglais)", placeholder="rugged case for iPhone 11")
    envoyer = st.form_submit_button("Rechercher", type="primary")

a_lancer = st.session_state.pop("a_lancer", None)
if a_lancer:
    saisie = a_lancer
    envoyer = True

if envoyer and saisie.strip():
    st.session_state["resultat"] = lancer_recherche(saisie.strip())

if st.session_state.get("resultat") is not None:
    afficher_resultat(st.session_state["resultat"])