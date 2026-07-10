#!/usr/bin/env python3
"""
Chatbot avec mémoire sémantique bilingue.
- Extraction de faits par motifs grammaticaux (français & anglais)
- Stockage structuré (sujet, prédicat canonique, objet, polarité)
- Recherche floue avec tolérance aux fautes de frappe
- Gestion des synonymes (multilingue)
- Mise à jour et oubli de connaissances
- Couche secondaire : blagues, devinettes, calculs
"""

import re
import random
import datetime
from typing import List, Dict, Optional, Tuple, Union

# ----------------------------------------------------------------------
# 1. OUTILS DE SIMILARITÉ FLOUE (Levenshtein)
# ----------------------------------------------------------------------
def levenshtein_ratio(s1: str, s2: str) -> float:
    """Ratio de similarité entre deux chaînes (0.0 à 1.0)."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    len1, len2 = len(s1), len(s2)
    # matrice (len1+1) x (len2+1)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1,      # suppression
                           dp[i][j - 1] + 1,      # insertion
                           dp[i - 1][j - 1] + cost)  # substitution
    max_len = max(len1, len2)
    return 1.0 - dp[len1][len2] / max_len


# ----------------------------------------------------------------------
# 2. GESTION DES SYNONYMES ET CANONISATION
# ----------------------------------------------------------------------
# Dictionnaire de surface -> prédicat canonique (anglais interne)
# Clés : formes normalisées en français et anglais
# On étend au fur et à mesure.
_SURFACE_TO_CANONICAL = {
    # identité
    "name": "name", "nom": "name",
    "prénom": "name", "first name": "name",
    "âge": "age", "age": "age",
    "anniversaire": "birthday", "birthday": "birthday",
    # goûts
    "couleur préférée": "favorite_color",
    "couleur favorite": "favorite_color",
    "favorite color": "favorite_color",
    "fav color": "favorite_color",
    "plat préféré": "favorite_food",
    "nourriture préférée": "favorite_food",
    "favorite food": "favorite_food",
    "fav food": "favorite_food",
    "boisson préférée": "favorite_drink",
    "favorite drink": "favorite_drink",
    "animal préféré": "favorite_animal",
    "favorite animal": "favorite_animal",
    "film préféré": "favorite_movie",
    "favorite movie": "favorite_movie",
    "livre préféré": "favorite_book",
    "favorite book": "favorite_book",
    "chanson préférée": "favorite_song",
    "favorite song": "favorite_song",
    # humeur / état
    "humeur": "mood", "mood": "mood",
    "état": "state", "state": "state",
    # autres
    "travail": "job", "job": "job", "métier": "job",
    "pays": "country", "country": "country",
    "ville": "city", "city": "city",
    "langue": "language", "language": "language",
}

# Cache reverse pour lookup rapide
_REVERSE_CANONICAL = {k: v for k, v in _SURFACE_TO_CANONICAL.items()}

# Prédicats qui n'acceptent qu'une seule valeur (mise à jour automatique)
UNIQUE_PREDICATES = {
    "name", "age", "birthday", "favorite_color", "favorite_food",
    "favorite_drink", "favorite_animal", "favorite_movie",
    "favorite_book", "favorite_song", "mood", "job", "country",
    "city", "language", "state"
}

# Mapping des verbes vers un prédicat canonique
_VERB_CANONICAL = {
    # anglais
    "am": "is", "are": "is", "is": "is",
    "like": "like", "love": "like", "enjoy": "like", "adore": "like",
    "have": "has", "has": "has", "got": "has",
    # français
    "suis": "is", "es": "is", "est": "is", "êtes": "is", "sont": "is",
    "aime": "like", "adore": "like", "kiffe": "like",
    "ai": "has", "as": "has", "a": "has", "avons": "has", "avez": "has", "ont": "has",
}

def canonicalize_predicate(surface: str, threshold: float = 0.75) -> Optional[str]:
    """Convertit une chaîne de surface en prédicat canonique (avec tolérance floue)."""
    surface = surface.strip().lower()
    # correspondance exacte
    if surface in _REVERSE_CANONICAL:
        return _REVERSE_CANONICAL[surface]
    # recherche floue parmi les clés connues
    best_ratio = 0.0
    best_canon = None
    for key, canon in _REVERSE_CANONICAL.items():
        ratio = levenshtein_ratio(surface, key)
        if ratio > best_ratio:
            best_ratio = ratio
            best_canon = canon
    if best_ratio >= threshold:
        return best_canon
    # si aucune correspondance, on garde la forme normalisée (permet des prédicats libres)
    return surface.replace(" ", "_")


def canonicalize_verb(verb: str) -> str:
    """Convertit un verbe (conjugué) en prédicat canonique."""
    verb = verb.strip().lower()
    return _VERB_CANONICAL.get(verb, verb)


# ----------------------------------------------------------------------
# 3. MODÈLE DE FAIT ET MOTEUR DE MÉMOIRE
# ----------------------------------------------------------------------
class Fact:
    """Un fait stocké : sujet, prédicat (canonique), objet, polarité, langue, horodatage."""
    def __init__(self, subject: str, predicate: str, obj: str, polarity: bool = True,
                 language: str = "en", timestamp: Optional[datetime.datetime] = None):
        self.subject = subject          # "user" ou "bot"
        self.predicate = predicate      # canonique (ex: "like", "name", "favorite_color")
        self.object = obj.strip().lower() if obj else ""
        self.polarity = polarity
        self.language = language
        self.timestamp = timestamp or datetime.datetime.now()

    def __repr__(self):
        pol = "+" if self.polarity else "-"
        return f"Fact({self.subject}, {self.predicate}, {self.object}, {pol})"


class MemoryEngine:
    """Moteur de stockage et recherche de faits."""
    def __init__(self):
        self.facts: List[Fact] = []

    def add_fact(self, subject: str, predicate: str, obj: str,
                 polarity: bool = True, language: str = "en"):
        """Ajoute un fait. Gère l'unicité de certains prédicats et la mise à jour."""
        # Nettoyage
        obj = obj.strip().lower()
        predicate = predicate.strip().lower()

        # Mise à jour d'un prédicat unique (un seul fait par sujet/prédicat)
        if predicate in UNIQUE_PREDICATES:
            # Supprime tous les faits existants pour ce sujet et ce prédicat
            self.facts = [f for f in self.facts
                          if not (f.subject == subject and f.predicate == predicate)]
        else:
            # Pour les prédicats non-uniques, on vérifie si un fait identique existe déjà
            # (même sujet, prédicat, objet) -> mise à jour de la polarité
            for fact in self.facts:
                if (fact.subject == subject and fact.predicate == predicate
                        and fact.object == obj):
                    fact.polarity = polarity
                    fact.timestamp = datetime.datetime.now()
                    return

        # Ajout du nouveau fait
        new_fact = Fact(subject, predicate, obj, polarity, language)
        self.facts.append(new_fact)

    def query_facts(self, subject: str, predicate: str, obj: Optional[str] = None,
                    fuzzy_obj: bool = False, obj_threshold: float = 0.8) -> List[Fact]:
        """
        Recherche des faits.
        - subject : exact
        - predicate : exact (déjà canonique)
        - obj : si fourni, recherche exacte ou floue
        Retourne la liste des faits correspondants.
        """
        results = []
        for fact in self.facts:
            if fact.subject != subject:
                continue
            if fact.predicate != predicate:
                continue
            if obj is not None:
                if fuzzy_obj:
                    ratio = levenshtein_ratio(obj.lower(), fact.object)
                    if ratio < obj_threshold:
                        continue
                else:
                    if fact.object != obj.lower():
                        continue
            results.append(fact)
        return results

    def get_all_subject_facts(self, subject: str) -> List[Fact]:
        """Retourne tous les faits d'un sujet."""
        return [f for f in self.facts if f.subject == subject]

    def forget_facts(self, subject: str, predicate: Optional[str] = None,
                     obj: Optional[str] = None, fuzzy_obj: bool = False,
                     obj_threshold: float = 0.8):
        """Supprime des faits selon critères."""
        to_keep = []
        for fact in self.facts:
            if fact.subject != subject:
                to_keep.append(fact)
                continue
            if predicate is not None and fact.predicate != predicate:
                to_keep.append(fact)
                continue
            if obj is not None:
                if fuzzy_obj:
                    ratio = levenshtein_ratio(obj.lower(), fact.object)
                    if ratio >= obj_threshold:
                        continue  # on supprime
                    else:
                        to_keep.append(fact)
                else:
                    if fact.object != obj.lower():
                        to_keep.append(fact)
                    # else on supprime
            else:
                # pas de restriction objet -> suppression
                continue
        self.facts = to_keep

    def forget_all_subject(self, subject: str):
        """Oublie tout sur un sujet."""
        self.facts = [f for f in self.facts if f.subject != subject]


# ----------------------------------------------------------------------
# 4. ANALYSE GRAMMATICALE (PATTERNS D'EXTRACTION)
# ----------------------------------------------------------------------
# Chaque pattern est un tuple (regex compilée, mapping sujet, mapping verbe/prédicat, groupes)
# Les groupes nommés : subj, pred, obj, verb, poss (pour les possessifs)
# On extrait et on canonalise.

EXTRACTION_PATTERNS = []

def _add_patterns(patterns):
    for pat, subj, verb_or_pred, obj_group, polarity, lang in patterns:
        EXTRACTION_PATTERNS.append((re.compile(pat, re.IGNORECASE), subj, verb_or_pred, obj_group, polarity, lang))

# --- Français ---
_add_patterns([
    # je suis [adjectif]
    (r"je suis (?P<obj>.+)", "user", "is", "obj", True, "fr"),
    (r"je ne suis pas (?P<obj>.+)", "user", "is", "obj", False, "fr"),
    (r"j'suis (?P<obj>.+)", "user", "is", "obj", True, "fr"),
    (r"j'suis pas (?P<obj>.+)", "user", "is", "obj", False, "fr"),
    # tu es ...
    (r"tu es (?P<obj>.+)", "bot", "is", "obj", True, "fr"),
    (r"tu n'es pas (?P<obj>.+)", "bot", "is", "obj", False, "fr"),
    (r"t'es (?P<obj>.+)", "bot", "is", "obj", True, "fr"),
    (r"t'es pas (?P<obj>.+)", "bot", "is", "obj", False, "fr"),
    # j'aime ...
    (r"j'aime (?P<obj>.+)", "user", "like", "obj", True, "fr"),
    (r"je n'aime pas (?P<obj>.+)", "user", "like", "obj", False, "fr"),
    (r"j'adore (?P<obj>.+)", "user", "like", "obj", True, "fr"),
    (r"je n'adore pas (?P<obj>.+)", "user", "like", "obj", False, "fr"),
    # tu aimes ...
    (r"tu aimes (?P<obj>.+)", "bot", "like", "obj", True, "fr"),
    (r"tu n'aimes pas (?P<obj>.+)", "bot", "like", "obj", False, "fr"),
    # j'ai ...
    (r"j'ai (?P<obj>.+)", "user", "has", "obj", True, "fr"),
    (r"je n'ai pas (?P<obj>.+)", "user", "has", "obj", False, "fr"),
    # tu as ...
    (r"tu as (?P<obj>.+)", "bot", "has", "obj", True, "fr"),
    (r"tu n'as pas (?P<obj>.+)", "bot", "has", "obj", False, "fr"),
    # mon/ma/mes X est/sont Y
    (r"mon (?P<poss>.+?) est (?P<obj>.+)", "user", "poss", "obj", True, "fr"),
    (r"ma (?P<poss>.+?) est (?P<obj>.+)", "user", "poss", "obj", True, "fr"),
    (r"mes (?P<poss>.+?) sont (?P<obj>.+)", "user", "poss", "obj", True, "fr"),
    # ton/ta/tes X est/sont Y
    (r"ton (?P<poss>.+?) est (?P<obj>.+)", "bot", "poss", "obj", True, "fr"),
    (r"ta (?P<poss>.+?) est (?P<obj>.+)", "bot", "poss", "obj", True, "fr"),
    (r"tes (?P<poss>.+?) sont (?P<obj>.+)", "bot", "poss", "obj", True, "fr"),
])

# --- Anglais ---
_add_patterns([
    (r"i am (?P<obj>.+)", "user", "is", "obj", True, "en"),
    (r"i'm (?P<obj>.+)", "user", "is", "obj", True, "en"),
    (r"i am not (?P<obj>.+)", "user", "is", "obj", False, "en"),
    (r"i'm not (?P<obj>.+)", "user", "is", "obj", False, "en"),
    (r"you are (?P<obj>.+)", "bot", "is", "obj", True, "en"),
    (r"you're (?P<obj>.+)", "bot", "is", "obj", True, "en"),
    (r"you are not (?P<obj>.+)", "bot", "is", "obj", False, "en"),
    (r"you aren't (?P<obj>.+)", "bot", "is", "obj", False, "en"),
    # I like / love / enjoy ...
    (r"i (?:like|love|enjoy|adore) (?P<obj>.+)", "user", "like", "obj", True, "en"),
    (r"i (?:don't|do not) (?:like|love|enjoy|adore) (?P<obj>.+)", "user", "like", "obj", False, "en"),
    # you like ...
    (r"you (?:like|love|enjoy|adore) (?P<obj>.+)", "bot", "like", "obj", True, "en"),
    (r"you (?:don't|do not) (?:like|love|enjoy|adore) (?P<obj>.+)", "bot", "like", "obj", False, "en"),
    # I have ...
    (r"i have (?P<obj>.+)", "user", "has", "obj", True, "en"),
    (r"i don't have (?P<obj>.+)", "user", "has", "obj", False, "en"),
    (r"i do not have (?P<obj>.+)", "user", "has", "obj", False, "en"),
    # you have ...
    (r"you have (?P<obj>.+)", "bot", "has", "obj", True, "en"),
    (r"you don't have (?P<obj>.+)", "bot", "has", "obj", False, "en"),
    # my X is Y
    (r"my (?P<poss>.+?) is (?P<obj>.+)", "user", "poss", "obj", True, "en"),
    (r"my (?P<poss>.+?) are (?P<obj>.+)", "user", "poss", "obj", True, "en"),
    # your X is Y
    (r"your (?P<poss>.+?) is (?P<obj>.+)", "bot", "poss", "obj", True, "en"),
    (r"your (?P<poss>.+?) are (?P<obj>.+)", "bot", "poss", "obj", True, "en"),
])


def extract_fact(text: str) -> Optional[Tuple[str, str, str, bool, str]]:
    """
    Tente d'extraire un fait depuis un énoncé.
    Retourne (subject, predicate_canonical, object, polarity, lang) ou None.
    """
    text = text.strip()
    for pattern, subj, verb_or_pred, obj_group, polarity, lang in EXTRACTION_PATTERNS:
        m = pattern.fullmatch(text)
        if not m:
            continue
        if verb_or_pred == "poss":
            # Cas possessif : mon/ma/mes ... est ...
            raw_poss = m.group("poss").strip()
            obj = m.group("obj").strip()
            # Canonicaliser le possessif
            pred = canonicalize_predicate(raw_poss)
            if pred is None:
                pred = raw_poss.replace(" ", "_")
        else:
            # Cas verbe direct
            obj = m.group("obj").strip()
            pred = canonicalize_verb(verb_or_pred)
        # Nettoyage ponctuation éventuelle
        obj = re.sub(r"[.?!;:,]$", "", obj).strip()
        return (subj, pred, obj, polarity, lang)
    return None


# ----------------------------------------------------------------------
# 5. ANALYSE DES QUESTIONS
# ----------------------------------------------------------------------
QUESTION_PATTERNS = []

def _add_qpatterns(patterns):
    for pat, qtype, subj, pred_group, obj_group, lang in patterns:
        QUESTION_PATTERNS.append((re.compile(pat, re.IGNORECASE), qtype, subj, pred_group, obj_group, lang))

# qtype: "get_obj" (trouver l'objet d'un prédicat), "check" (vérifier une propriété)
_add_qpatterns([
    # --- Français ---
    (r"(?:quel(?:le)? est|qu'est-ce que|c'est quoi) mon (?P<pred>.+?) \??", "get_obj", "user", "pred", None, "fr"),
    (r"(?:quel(?:le)? est|qu'est-ce que|c'est quoi) ton (?P<pred>.+?) \??", "get_obj", "bot", "pred", None, "fr"),
    (r"suis-je (?P<obj>.+?) \??", "check", "user", "is", "obj", "fr"),
    (r"est-ce que je suis (?P<obj>.+?) \??", "check", "user", "is", "obj", "fr"),
    (r"es-tu (?P<obj>.+?) \??", "check", "bot", "is", "obj", "fr"),
    (r"est-ce que tu es (?P<obj>.+?) \??", "check", "bot", "is", "obj", "fr"),
    (r"est-ce que j'aime (?P<obj>.+?) \??", "check", "user", "like", "obj", "fr"),
    (r"aimes-tu (?P<obj>.+?) \??", "check", "bot", "like", "obj", "fr"),
    (r"est-ce que j'ai (?P<obj>.+?) \??", "check", "user", "has", "obj", "fr"),
    (r"as-tu (?P<obj>.+?) \??", "check", "bot", "has", "obj", "fr"),
    (r"qu'est-ce que j'aime \??", "get_obj", "user", "like", None, "fr"),
    (r"qu'est-ce que tu aimes \??", "get_obj", "bot", "like", None, "fr"),
    (r"qu'est-ce que j'ai \??", "get_obj", "user", "has", None, "fr"),
    # --- Anglais ---
    (r"what is my (?P<pred>.+?) \??", "get_obj", "user", "pred", None, "en"),
    (r"what's my (?P<pred>.+?) \??", "get_obj", "user", "pred", None, "en"),
    (r"what is your (?P<pred>.+?) \??", "get_obj", "bot", "pred", None, "en"),
    (r"what's your (?P<pred>.+?) \??", "get_obj", "bot", "pred", None, "en"),
    (r"am i (?P<obj>.+?) \??", "check", "user", "is", "obj", "en"),
    (r"are you (?P<obj>.+?) \??", "check", "bot", "is", "obj", "en"),
    (r"do i like (?P<obj>.+?) \??", "check", "user", "like", "obj", "en"),
    (r"do you like (?P<obj>.+?) \??", "check", "bot", "like", "obj", "en"),
    (r"do i have (?P<obj>.+?) \??", "check", "user", "has", "obj", "en"),
    (r"do you have (?P<obj>.+?) \??", "check", "bot", "has", "obj", "en"),
    (r"what do i like \??", "get_obj", "user", "like", None, "en"),
    (r"what do you like \??", "get_obj", "bot", "like", None, "en"),
    (r"what do i have \??", "get_obj", "user", "has", None, "en"),
])


def parse_question(text: str) -> Optional[Tuple[str, str, str, Optional[str], str]]:
    """
    Analyse une question.
    Retourne (qtype, subject, predicate_canonical_or_verb, object_or_None, lang) ou None.
    """
    text = text.strip().rstrip("?")
    for pattern, qtype, subj, pred_group, obj_group, lang in QUESTION_PATTERNS:
        m = pattern.fullmatch(text)
        if not m:
            continue
        if qtype == "get_obj":
            raw_pred = m.group("pred").strip() if pred_group != "pred" else pred_group
            # Si le motif a capturé un prédicat via groupe nommé "pred"
            if pred_group == "pred":
                raw_pred = m.group("pred").strip()
                pred = canonicalize_predicate(raw_pred)
                if pred is None:
                    pred = raw_pred.replace(" ", "_")
            elif pred_group == "like" or pred_group == "has" or pred_group == "is":
                pred = pred_group  # déjà canonique
            else:
                pred = canonicalize_verb(pred_group)
            return (qtype, subj, pred, None, lang)
        elif qtype == "check":
            obj = m.group("obj").strip()
            if pred_group == "is" or pred_group == "like" or pred_group == "has":
                pred = pred_group
            else:
                pred = canonicalize_verb(pred_group)
            return (qtype, subj, pred, obj, lang)
    return None


# ----------------------------------------------------------------------
# 6. COMMANDES (OUBLI, CALCUL, BLAGUES, DEVINETTES)
# ----------------------------------------------------------------------
FORGET_PATTERNS = [
    # Anglais
    (re.compile(r"forget my (?P<pred>.+)", re.I), "user", "pred", None, "en"),
    (re.compile(r"forget that i (?P<verb>like|love|enjoy|have|has) (?P<obj>.+)", re.I), "user", "verb", "obj", "en"),
    (re.compile(r"forget everything about me", re.I), "user", None, None, "en"),
    (re.compile(r"forget about you", re.I), "bot", None, None, "en"),
    # Français
    (re.compile(r"oublie mon (?P<pred>.+)", re.I), "user", "pred", None, "fr"),
    (re.compile(r"oublie que j'aime (?P<obj>.+)", re.I), "user", "like", "obj", "fr"),
    (re.compile(r"oublie que j'ai (?P<obj>.+)", re.I), "user", "has", "obj", "fr"),
    (re.compile(r"oublie tout sur moi", re.I), "user", None, None, "fr"),
    (re.compile(r"oublie tout sur toi", re.I), "bot", None, None, "fr"),
]

JOKES = {
    "en": [
        "Why don't scientists trust atoms? Because they make up everything!",
    
