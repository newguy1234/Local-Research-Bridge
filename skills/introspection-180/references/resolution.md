# Reprise et consolidation

Repars du but d’origine avec les faits fiables et les contraintes préservées. Rejette les hypothèses réfutées et teste le changement le plus discriminant.

```json
{"action":"draft","data":{"fields":{"strategy":"Couverture par curseurs vérifiés","plan":["Identifier le carnet et son empreinte","Lire les segments dans l’ordre","Contrôler le nombre et la continuité"],"stop":"Le curseur ne progresse plus","test":"Comparer la couverture finale avec le nombre attendu","preserve":"Ouvrir les sources en lecture seule"}}}
```

Appelle ensuite `{"action":"reverse"}`. Si la fiche est incomplète, corrige le champ signalé. En S10, exécute le nouveau plan, vérifie la cible puis contrôle les invariants. Pour une action désormais nécessaire mais déjà rejetée, reassess requiert une observation postérieure au retournement (ref), la signature concernée et une explication précise du changement (change). Ce mécanisme ne sert jamais à répéter à l’identique une action sans changement réel.

Si les tests sont autorisés, exécute via terminal une seule commande python -m pytest -v --color=no avec le cas de régression et un cas indépendant. Vérifie leur pertinence pour la demande. Les deux noms doivent être distincts et visibles. Consulte status et envoie validate avec data contenant uniquement ref du dernier test du tour. Pour une demande composée d’un calcul rationnel simple, fournis uniquement expected sous forme de nombre ou fraction irréductible. Hermes recalcule le résultat à partir du message initial.

Un retour nul, une lecture, une déclaration ou une égalité recopiée ne suffisent jamais. Aucune exécution implicite en lecture seule. Sans preuve prise en charge, conserve le dossier à vérifier et indique les limites. L’historique conserve le diagnostic proposé. La mesure porte uniquement sur les tests observés. Pour invalider une règle utilise invalidate avec id et reason.

## Contrôle du tour

L’action contract affiche les critères déduits de la demande, les cibles, les éléments observés, les références scientifiques et les vérifications manquantes. En cas de doute, décrire les limites du contrôle. Un désaccord entre deux exigences interdit d’annoncer une réussite globale. Une lecture partielle ne prouve aucune couverture complète.

Pour une tâche scientifique, examiner les notes locales autorisées, puis lire les publications originales avec web_extract si le réseau est permis. Rechercher aussi des corrections, limites et réplications avec web_search. Pour le code, lire une documentation versionnée ou un dépôt à une révision précise. Vérifier l’auteur et la licence. Ne jamais transmettre de contenu privé. Hors ligne, indiquer les vérifications externes impossibles.

Pour study, fournir dans data deux fiches dans papers. Chaque fiche contient id issu de contract, condition et result, deux courts extraits exacts distincts de 18 à 240 caractères. Ajouter equation si la demande concerne une équation. Donner comparison, une confrontation des différences concrètes de 40 à 900 caractères, puis decision parmi compatible, incompatible et incertain. En cas de contradiction, obtenir de nouvelles preuves. L’accord du modèle ne prouve pas la validité scientifique. Pour développer une méthode, prévoir un test de reproduction ou de référence, identifié par reference, oracle, baseline, replication ou reproduction.

Lire intégralement les fichiers de tests avant pytest. Relier au moins deux tests distincts par cible à leurs assertions et aux fonctions exercées. Une suite verte sans rapport est insuffisante. Les contrôles statiques ne couvrent pas toutes les constructions de Python. Documenter ce qui n’a pas été démontré. Pour une optimisation, consulter un benchmark.csv réel avec case, before_ms, after_ms, before_value, after_value et plusieurs mesures par cas. Ne jamais fabriquer un tableau.

Pour les CSV, utiliser les fichiers complets, une clé explicite et les formules demandées, par exemple total = prix * quantite. Les contrôles exacts du superviseur complètent les audits numériques existants. Si le cas exige une tolérance, des pages ou des calculs supplémentaires, indiquer ces limites. Les exports et les invariants métier nécessitent leurs vérifications spécialisées.

La validation et toute proposition d’archivage externe sont provisoires. Le superviseur compare à nouveau le contrat à la fin du tour. Une modification, une nouvelle erreur ou une preuve périmée peuvent annuler la proposition. Aucun résultat provisoire ne doit être présenté comme acquis. Seuls les résultats contrôlés sont réutilisables. Une proposition libre reste soumise à revue.
