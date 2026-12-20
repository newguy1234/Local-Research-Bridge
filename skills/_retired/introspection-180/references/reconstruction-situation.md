# Reconstituer la situation

Commence toujours par « Qu’est-ce qui se passe plus de trois fois qui provoque du dysfonctionnement à mes tentatives de solution ? » Distingue un phénomène observé quatre fois, trois fois, deux fois ou indéterminé. Deux échecs suffisent à suspendre l’action. Ne lance pas un essai pour obtenir un chiffre.

Utilise l’outil introspection_180. Exemple de structure pour fixer le dossier.

```json
{"action":"focus","data":{"goal":"Lire le notebook entier","constraints":"Ne rien modifier","criterion":"120 cellules couvertes"}}
```

Avant une tentative, consigne une justification courte et vérifiable.

```json
{"action":"plan","data":{"strategy":"Repérer les cellules","hypothesis":"Le lecteur est paginé","expected":"Nombre de cellules connu","test":"Comparer aux cellules JSON"}}
```

En cas d’écart non détecté, envoie failure avec data.ref repris de status.last.ref et data.gap. Sans outil, renseigne data.strategy, data.actual et data.gap. Les observations doivent venir des actions réellement entreprises.

À l’alarme, relis la demande, l’état initial, les contraintes, les mesures et les résultats dans l’ordre. Compare aux traces de history et à la conversation. Prépare la fiche en plusieurs appels. Exemple illustratif abrégé.

```json
{"action":"draft","data":{"fields":{"initial":"Notebook de 120 cellules, aucun changement autorisé","constraints":"Lecture seule","criterion":"Toutes les cellules couvertes","recurrence":"Deux tentatives relisent le même début. Aucune troisième occurrence établie."}}}
```

```json
{"action":"draft","data":{"fields":{"attempts":[{"observation":"Première page rendue","hypothesis":"Une lecture suffit","basis":"Fichier valide","action":"Lecture initiale","expected":"120 cellules","actual":"Extrait","gap":"Fin absente","impact":"Carte incomplète","feedback":"Augmentation de la taille demandée"},{"observation":"Budget indiqué","hypothesis":"Une demande plus grande suffira","basis":"Limite en lignes","action":"Augmenter la limite","expected":"Fin atteinte","actual":"Même extrait","gap":"Curseur inchangé","impact":"Travail dupliqué","feedback":"La répétition entretient la lacune"}]}}}
```

Les champs fournis remplacent ceux du même nom. Renvoie une liste complète pour la corriger. Regarde status.draft_fields pour éviter les doublons. Si une justification antérieure manque, indique « non consignée » et distingue les hypothèses reconstruites des faits. Ne produis aucun monologue interne.
