"""Couche de réponse v9.1.
Le LLM fait deux choses : reformuler une demande floue, et choisir 1 produit parmi 3.
Tout le texte montré à l'utilisateur est copié tel quel depuis les fiches et les avis."""
import re, json, time, html
import numpy as np, pandas as pd
from llama_cpp import Llama, LlamaRAMCache
from retriever import DATA, PREFIX, parse_query, norm, tokens, model_regex

try:
    from better_profanity import profanity
    profanity.load_censor_words()
except Exception:
    profanity = None
    print("ATTENTION : better-profanity n'est pas installé, les avis ne sont pas filtrés")

REPO, PAT = "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"
SYM = re.compile(r"[^\w\s\-\+\.,:;/&\(\)'\"%#@!?\[\]]")
DETAIL_PREFIXES = ("Compatible with:", "Form Factor:", "Material:", "Color:")
MOTS_VENDEUR = ["seller", "refund", "shipping", "delivery", "customer service", "amazon"]
MOTS_A_EVITER = re.compile(r"\b(chinese|china|asian|indian|mexican|african|arab|jewish|muslim)\b", re.I)
TITLE_PENALTY = 0.12        # pénalité si une phrase répète le titre
SEUIL_RADICAL = 0.10        # un radical présent dans 10 % des puces ou plus est trop courant
LONGUEUR_EXTRAIT = 35       # nombre de mots affichés pour un avis
SEUIL_COHERENCE = 0.56      # en dessous, les avis ne ressemblent pas à la fiche (mesuré en Z2 : 0,51 et 0,55 = décalés, 0,57 et plus = corrects)


# ---------- petites fonctions ----------
def clean_text(texte):
    texte = html.unescape(SYM.sub(" ", str(texte)))
    return re.sub(r"\s+", " ", texte).strip()


def to_list(valeur):
    if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
        return []
    return list(valeur)


def couper(phrase, max_caracteres=160):
    """Raccourcit une phrase trop longue (par exemple une chaîne de specs collées)."""
    if len(phrase) > max_caracteres:
        return phrase[:max_caracteres].rstrip() + "…"
    return phrase


def split_sentences(texte, min_w=5, max_w=30):
    """Découpe en phrases, copiées telles quelles. Une phrase trop longue est coupée et finit par …"""
    phrases = []
    for morceau in re.split(r"(?<=[.!?])\s+|\n+", str(texte)):
        phrase = morceau.strip(" -\u2022*")
        mots = phrase.split()
        if len(mots) < min_w or phrase.endswith("?"):
            continue
        phrases.append(" ".join(mots[:max_w]) + ("…" if len(mots) > max_w else ""))
    return phrases


def parle_vendeur(texte):
    texte = texte.lower()
    for mot in MOTS_VENDEUR:
        if mot in texte:
            return True
    return False


def est_choquant(texte):
    if MOTS_A_EVITER.search(texte):
        return True
    if profanity is not None and profanity.contains_profanity(texte):
        return True
    return False


def listing_candidates(puces, description, dense_text, title, limite=40):
    """Phrases candidates d'une fiche produit + leur recouvrement avec le titre (0 = aucun mot du titre)."""
    phrases = []
    for puce in puces:                                   # une puce de 2 mots ou plus compte
        phrases += split_sentences(clean_text(puce), min_w=2, max_w=28)
    phrases += split_sentences(clean_text(description or ""), min_w=4, max_w=28)
    for ligne in str(dense_text).split("\n"):            # compatibilité, forme, matière, couleur
        if ligne.startswith(DETAIL_PREFIXES):
            mots = clean_text(ligne).split()
            phrases.append(" ".join(mots[:28]) + ("…" if len(mots) > 28 else ""))

    titre_norm = " " + norm(title) + " "
    mots_titre = set(norm(title).split())
    gardees, recouvrements = [], []
    for phrase in dict.fromkeys(phrases):                # sans doublons
        texte = norm(phrase)
        if texte == "":
            continue
        if " " + texte + " " in titre_norm:              # répète exactement un bout du titre
            continue
        mots = texte.split()
        en_commun = 0
        for mot in mots:
            if mot in mots_titre:
                en_commun = en_commun + 1
        gardees.append(couper(phrase))
        recouvrements.append(en_commun / len(mots))
    return gardees[:limite], np.array(recouvrements[:limite])


# ---------- instructions du LLM ----------
REWRITE_SCHEMA = {"type": "object", "properties": {"search_terms": {"type": "string"}}, "required": ["search_terms"]}
SYS_REWRITE = ("You rewrite a shopper's request into a short search query for an online store that sells phone "
               "accessories (cases, chargers, cables, mounts, stands, screen protectors, watch bands and similar). "
               "Name the product type the shopper needs, using words a product title would contain. "
               "Keep phone or watch model names exactly as written. Maximum 10 words.")
SHOT_Q = "I need something to hold my tablet while I cook"
SHOT_A = '{"search_terms": "tablet stand holder kitchen"}'

SYS_PICK = ("You help a shopper choose. The context lists up to 3 product names. best = the product whose TYPE "
            "matches the shopper's request (a case is not a holster, a charger is not a mount, a phone is not an "
            "accessory). fits = true only if that product is really the kind of product the shopper asked for, "
            "otherwise false.")


def pick_schema(ids):
    return {"type": "object", "properties": {"best": {"enum": ids}, "fits": {"type": "boolean"}},
            "required": ["best", "fits"]}


def block(src):
    return "\n".join(f"[{k}] {v}" for k, v in src.items())


class Grounded:
    def __init__(self, retriever, n_threads=4):
        self.r = retriever
        self.R = pd.read_parquet(DATA / "final_reviews.parquet",
                                 columns=["parent_asin", "rating", "title", "text", "helpful_vote"])
        F = pd.read_parquet(DATA / "final_products.parquet", columns=["parent_asin", "features", "description"])
        self.puces = {}
        toutes = []
        for asin, liste in zip(F.parent_asin, F.features):
            liste = [str(x) for x in to_list(liste)]
            self.puces[asin] = liste
            for puce in liste[:2]:
                toutes.append(norm(puce))
        self.desc = dict(zip(F.parent_asin, F.description.fillna("")))
        tirage = np.random.default_rng(0).choice(len(toutes), 3000, replace=False)
        self.echantillon = [toutes[i] for i in tirage]   # 3000 puces au hasard pour mesurer les mots courants
        self.ligne_de = {}                               # identifiant du produit -> numéro de ligne dans l'index
        for numero, asin in enumerate(self.r.P.parent_asin):
            self.ligne_de[asin] = numero
        self.llm = Llama.from_pretrained(repo_id=REPO, filename=PAT, n_ctx=2048,
                                         n_threads=n_threads, verbose=False)
        self.llm.set_cache(LlamaRAMCache(capacity_bytes=1 << 30))

    # ---------- parties avec le LLM ----------
    def _json(self, system, user, schema, max_tokens=40):
        debut = time.time()
        sortie = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0, max_tokens=max_tokens,
            response_format={"type": "json_object", "schema": schema})
        duree = time.time() - debut
        try:
            return json.loads(sortie["choices"][0]["message"]["content"]), duree
        except Exception:
            return None, duree

    def rewrite(self, text):
        messages = [{"role": "system", "content": SYS_REWRITE}, {"role": "user", "content": SHOT_Q},
                    {"role": "assistant", "content": SHOT_A}, {"role": "user", "content": text}]
        try:
            sortie = self.llm.create_chat_completion(
                messages=messages, temperature=0.0, max_tokens=40,
                response_format={"type": "json_object", "schema": REWRITE_SCHEMA})
            return json.loads(sortie["choices"][0]["message"]["content"])["search_terms"].strip() or text
        except Exception:
            return text

    def pick_best(self, query, rows, reason_query=None):
        """rows : résultats de la recherche (colonne 'row'). Le LLM voit les 3 premiers titres."""
        debut = time.time()
        besoin = parse_query(query).text                 # la demande sans prix ni étoiles
        question = reason_query or besoin
        rows = rows.head(3)
        noms = {}
        for numero, i in enumerate(rows.row, 1):
            noms[f"P{numero}"] = " ".join(str(self.r.P.title.iloc[int(i)]).split()[:16])
        reponse, duree = self._json(SYS_PICK, f"Products:\n{block(noms)}\n\nShopper's request: {besoin}",
                                    pick_schema(list(noms)))
        if reponse is None:
            return dict(ok=False, seconds=duree, src=noms, reasons=[], best=None, best_row=None)
        if not reponse["fits"]:
            return dict(ok=True, best="none", closest=reponse["best"], best_row=None, reasons=[],
                        seconds=duree, src=noms)
        best_row = int(rows.row.iloc[int(reponse["best"][1:]) - 1])
        P = self.r.P
        raisons = self.reasons(question, query, P.parent_asin.iloc[best_row], P.title.iloc[best_row],
                               P.dense_text.iloc[best_row], P.compat_fixed.iloc[best_row])
        return dict(ok=True, best=reponse["best"], best_row=best_row, reasons=raisons,
                    seconds=time.time() - debut, llm_seconds=duree, src=noms)

    # ---------- parties sans LLM ----------
    def _enc(self, textes):
        return self.r.embedder.encode(textes, normalize_embeddings=True, batch_size=32)

    def _qenc(self, question):
        return self.r.embedder.encode([PREFIX + question], normalize_embeddings=True)[0]

    def radicaux_rares(self, question):
        """Les 4 premières lettres des mots de la demande, sauf ceux présents dans 10 % des puces ou plus."""
        gardes = []
        for mot in tokens(question):
            radical = mot[:4]
            nombre = 0
            for puce in self.echantillon:
                if radical in puce:
                    nombre = nombre + 1
            if nombre / len(self.echantillon) < SEUIL_RADICAL:
                gardes.append(radical)
        return gardes

    def note_compatibilite(self, demande, titre, compat):
        """Vérification exacte : la fiche cite-t-elle le modèle de téléphone demandé ?"""
        modeles = parse_query(demande).models
        if len(modeles) == 0:
            return None
        titre_norm = norm(titre)
        compat_norm = norm(compat) if isinstance(compat, str) else ""
        trouves = []
        for modele, strict in modeles:
            regle = model_regex(modele, strict)
            if re.search(regle, titre_norm):
                trouves.append(modele + " (in the title)")
            elif re.search(regle, compat_norm):
                trouves.append(modele + " (in the compatibility list)")
        if len(trouves) == 0:
            return None
        return "Listing names: " + ", ".join(trouves)

    def reasons(self, question, demande, asin, title, dense_text, compat_text, n=2):
        resultat = []
        note = self.note_compatibilite(demande, title, compat_text)
        if note is not None:                             # la contrainte principale passe en premier
            resultat.append(dict(quote=note, source="check", ok=True, why="ok", score=1.0))
            n = n - 1

        radicaux = self.radicaux_rares(question)
        phrases, recouvrement = listing_candidates(self.puces.get(asin, []), self.desc.get(asin, ""),
                                                   dense_text, title)
        # on ne garde que les phrases qui contiennent un radical rare de la demande
        retenues, penalites = [], []
        for phrase, recouvre in zip(phrases, recouvrement):
            texte = norm(phrase)
            for radical in radicaux:
                if radical in texte:
                    retenues.append(phrase)
                    penalites.append(TITLE_PENALTY * recouvre)
                    break
        if len(retenues) == 0 or n <= 0:
            return resultat                              # fiche peu détaillée : on n'invente pas de raison

        # parmi les phrases retenues, on classe par proximité avec la demande
        vecteurs = self._enc(retenues)
        scores = vecteurs @ self._qenc(question) - np.array(penalites)
        choisies = []
        for j in np.argsort(-scores):
            doublon = False
            for k in choisies:
                if vecteurs[j] @ vecteurs[k] > 0.9:
                    doublon = True
            if not doublon:
                choisies.append(int(j))
            if len(choisies) == n:
                break
        for j in choisies:
            resultat.append(dict(quote=retenues[j], source="listing", ok=True, why="ok", score=float(scores[j])))
        return resultat

    def avis_coherents(self, parent_asin):
        """Les avis stockés de ce produit ressemblent-ils à sa fiche ? (même mesure que la cellule Z2)"""
        avis = self.R[self.R.parent_asin == parent_asin]
        if len(avis) == 0:
            return True, 1.0
        textes = []
        for ligne in avis.itertuples():
            debut = " ".join(str(ligne.text).split()[:60])
            textes.append(str(ligne.title) + ". " + debut)
        ancienne_longueur = self.r.embedder.max_seq_length
        self.r.embedder.max_seq_length = 128             # même réglage que pour la mesure de calibration
        vecteurs = self._enc(textes)
        self.r.embedder.max_seq_length = ancienne_longueur
        fiche = self.r.E[self.ligne_de[parent_asin]]
        score = float((vecteurs @ fiche).mean())
        return score >= SEUIL_COHERENCE, score

    def complaints(self, parent_asin, n_avis=2):
        """Début des avis les plus utiles à 1-2 étoiles. Aucune analyse : le texte est copié tel quel."""
        debut = time.time()
        coherent, score = self.avis_coherents(parent_asin)
        if not coherent:
            return dict(ok=True, found=False, points=[], seconds=time.time() - debut, cached=False, n_reviews=0,
                        note=(f"The stored reviews of this product do not seem to match its listing "
                              f"(similarity {score:.2f} < {SEUIL_COHERENCE}), so they are not shown."))

        avis = self.R[(self.R.parent_asin == parent_asin) & (self.R.rating <= 2)]
        avis = avis.sort_values("helpful_vote", ascending=False)
        total = len(avis)
        if total == 0:
            return dict(ok=True, found=False, points=[], seconds=time.time() - debut, cached=False, n_reviews=0,
                        note="No review with 1-2 stars among the stored reviews of this product.")
        points = []
        for ligne in avis.itertuples():
            mots = ligne.text.split()
            extrait = " ".join(mots[:LONGUEUR_EXTRAIT]) + ("…" if len(mots) > LONGUEUR_EXTRAIT else "")
            if parle_vendeur(extrait) or est_choquant(extrait):
                continue                                 # on passe à l'avis suivant
            points.append(dict(theme="", quote=extrait, source="review", stars=int(ligne.rating),
                               ok=True, why="ok", score=0.0))
            if len(points) == n_avis:
                break
        return dict(ok=True, found=len(points) > 0, points=points, seconds=time.time() - debut,
                    cached=False, n_reviews=total)