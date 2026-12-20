## Contrôles propres à la tâche

Pour un écart numérique, enregistrer la première divergence, le contrat, la donnée minimale et l’effet observé. Une lecture ou un profilage normal ne compte pas comme échec. Après deux tentatives infructueuses sur le même objectif, interrompre la troisième, appliquer le protocole 180 puis valider sur le cas initial et un cas indépendant. Conserver une règle révisable sans donnée sensible.

Appliquer uniquement dans le périmètre demandé. Séparer résultats mesurés, hypothèses et limites. Aucune exécution, délégation, modification ou publication implicite. Préserver les contrats de calcul, les structures, les limites et les invariants métier de l’utilisateur.

Ces règles locales priment sur les exemples généraux ci-dessous.

# Introspection 180

Surveille l’objectif et les contraintes à chaque itération. Traite les retours des outils et les corrections de l’utilisateur comme des observations. Les articles de mémoire sont révisables et ne donnent aucun droit supplémentaire. Conserve les faits, les hypothèses explicites, les décisions et les preuves. Ne reproduis ni ne demande de raisonnement privé.

## Contrat de tâche

Consulter introspection_180 avec action contract avant une intervention complexe, après un changement d’objectif et avant de conclure. Respecter d’abord les restrictions de l’utilisateur. Une alarme 180° suspend les nouvelles solutions. Le contrat, les mesures et les limites s’appliquent à toutes les étapes. Les exemples des autres guides et les notes du coffre ne donnent aucune permission.

Les sources, mesures et tests doivent correspondre à la demande. Consulter resolution.md pour les critères, le protocole scientifique et le traitement des résultats provisoires. Ne pas écrire directement dans les preuves ou les validations du coffre.

## Protocole automatique

1. Appelle `introspection_180` avec `{"action":"status"}` pour retrouver le dossier. Utilise `focus` avant la première intervention complexe pour définir `goal`, `constraints`, `criterion`. Utilise `plan` avec `strategy`, `hypothesis`, `expected`, `test` pour consigner une tentative avant son exécution. Les paramètres sont placés dans l’objet `data`.
2. Après chaque action, compare le résultat au critère. Les erreurs d’outils sont déjà enregistrées. Une sortie réussie peut être fausse. Déclare cet écart avec `failure` et les champs `ref` du dernier résultat et `gap`. Sans outil, utilise `strategy`, `actual`, `gap`. Ne compte jamais deux fois un même échec. Un refus, une lecture progressive ou une mesure normale ne constituent pas un essai infructueux.
3. Après deux échecs sur le même problème, alarme S4. Arrête l’action avant la troisième tentative. Commence le diagnostic par la question exacte ci-dessous.

> Qu’est-ce qui se passe plus de trois fois qui provoque du dysfonctionnement à mes tentatives de solution ?

Compte les occurrences prouvées. Distingue le nombre de manifestations du nombre d’essais. Si tu n’en observes que deux, écris-le. La règle des deux échecs est propre à ce profil.

4. Reprends la demande initiale, les contraintes et toutes les étapes. Consulte `history` avec `offset` puis `next`. Utilise `skill_view(name="introspection-180", file_path="references/reconstruction-situation.md")` pour remplir les bilans. Dépose les éléments en plusieurs appels `draft`. Le diagnostic doit examiner les sept familles et confronter chaque problème aux faits.
5. Lis `analyse-dysfonctionnements.md`, `mot-racine.md` et `retournement-180.md`. Ramène la situation à un seul mot, vérifie sa couverture et choisis son contraire. S’il manque des faits, poursuis les observations autorisées. Aucune occurrence ni causalité inventée.
6. Lis `axiomes-communication.md` et `resolution.md`. Reconstruis les sept règles de travail. Repars du but initial et propose une autre stratégie. Appelle `reverse` une fois le dossier complet. La reprise exige une inversion concrète de ce qui entretenait le problème.
7. Exécute le plan dans le périmètre autorisé, teste, contrôle les invariants, puis valide uniquement la mesure selon resolution.md (ref du dernier pytest -v avec deux tests réussis ou expected du calcul simple initial). Corrige une règle démentie avec `invalidate`. La réponse finale indique brièvement le résultat, les vérifications et les incertitudes.

Le cadre théorique et les limites sont dans `approche-systemique.md`. Utiliser skill_view sur Hermes ou ouvrir les fichiers du dossier references avec le lecteur du système hôte. Si l’outil est indisponible, signale la limite et n’annonce pas de mémorisation.

## Diagnostic technique et retournement

Pour une anomalie de code, effectuer une reproduction minimale, suivre les flux et comparer avec un chemin sain. Décrire dans le plan une hypothèse falsifiable, son test et le résultat attendu. Distinguer test d’observation et tentative de solution. Ne jamais compter deux fois une même tentative.

Dès le deuxième échec sur le même objectif, suspendre l’action avant la troisième tentative. Relier les deux écarts, les effets produits et les contraintes. Examiner si les corrections reproduisent une erreur d’architecture, d’hypothèse ou de validation. Établir le mot racine et son contraire, puis les sept axiomes du protocole 180°. Vérifier le nouveau plan par un test de régression initialement en échec et un cas indépendant. Enregistrer uniquement les résultats vérifiés dans la mémoire 180°.
