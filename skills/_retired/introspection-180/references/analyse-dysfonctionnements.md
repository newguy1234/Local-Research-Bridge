# Confrontation

Passe en revue perception, interprétation, logique, communication, stratégie, exécution, validation. Pour chaque problème établi, relie-le à une tentative, aux faits, au but et à ses conséquences. Distingue une condition initiale d’un problème introduit par la solution. Note aussi les effets sur les autres composants. Examine les contre-exemples et les dimensions sans anomalie dans confrontation.

```json
{"action":"draft","data":{"fields":{"problems":[{"attempt":1,"category":"perception","problem":"Indicateur de troncature ignoré","cause":"Hypothèse de réponse exhaustive","effect":"Fin omise","evidence":"truncated=true","root_link":"Fixation sur le début"},{"attempt":2,"category":"strategie","problem":"Même page renvoyée","cause":"offset inchangé","effect":"Aucun gain","evidence":"Même dernière ligne","root_link":"Fixation sur le même point de départ"}],"links":[{"from":1,"to":2,"sign":1,"evidence":"Le premier indicateur ignoré a laissé le curseur inchangé"}],"confrontation":"La même première page explique les deux écarts. Les autres dimensions ont été vérifiées sans anomalie établie."}}}
```

Valeurs admises pour category : `perception`, `interpretation`, `logique`, `communication`, `strategie`, `execution`, `validation`. Les indices de from et to commencent à 1 dans problems. Le signe +1 signifie entretien et −1 atténuation. Sans observation, omets le lien, la matrice gardera 0. Un lien incertain doit rester une hypothèse explicite. Ne force pas une causalité pour remplir la matrice.
