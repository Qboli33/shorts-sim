# shorts-sim : chaîne YouTube Shorts de simulations physiques

Dépôt = mémoire du projet. Chaque session repart de zéro : lire ce fichier, `state/log.json` et `state/performance.md`.

## Démarrage de session
```bash
git clone --depth 1 https://github.com/Qboli33/shorts-sim && cd shorts-sim
./setup.sh                    # vérifie numpy/Pillow/OpenCV/ffmpeg ; installe opencv-python-headless si pip marche
```
Fin de session : `git fetch origin main && git rebase origin/main`, puis commit + `git push -u origin main`.

## Lancer un lot
```bash
python3 -m generator.batch --date 2026-12-21 --count 6 --candidates 15     # 6 par jour depuis le 21/12
python3 -m generator.batch --date 2026-10-27 --count 10 --weights grow_ball=2,merge_balls=0.5
```
- Simule les candidates en parallèle (tous les cœurs), garde les meilleures selon `score()`, rend, puis ffprobe + planche de 3 images dans `out/<date>/qc/` (non versionnée, à regarder avec Read).
- Ajoute chaque vidéo à `state/log.json` (statut `rendered`, ou `qc_failed`).
- Graine de base = hash de la date (reproductible) ; `--seed` pour forcer. `--index-start` pour numéroter un 2e passage le même jour.
- **6 Shorts par jour, soit 42 par semaine** (choix de vassili du 14/12, à partir du lot du 21/12), même si la tâche hebdo parle encore de 70 : 2 lane_race, 2 strings, 2 tests (crusher retiré le 29/12).
- **Mix par défaut (bilan du 14/12)** : sans `--weights`, le lot suit `batch.DEFAULT_WEIGHTS` (lane_race 3, strings 3, grow_ball 1, le reste à 0 ; crusher retiré le 29/12) plus 2 vidéos « test » par jour (`--tests`, tournante dans `TEST_POOL` selon la date ; `--test-pool color_takeover,...` pour tester une nouveauté). `--weights` remet toutes les mécaniques à 1 sauf celles citées (utile pour refaire une vidéo : `--count 1 --weights a=0,b=1`, pas de créneau test avec `--count 1`).
- Une mécanique ne dépasse jamais 30 % d'un lot de 10 : `quotas()` refuse le lot s'il n'y a pas assez de mécaniques (il en faut au moins 4).
- Sons : par défaut, le lot répartit les 4 instruments doux (`soft:<instrument>`, en cycle mélangé). `--sfx meow,boing,classic` impose d'autres packs en cycle.

## Format « rétention » (par défaut depuis le 2026-11-03, validé par vassili après l'essai 2)
`generator.batch` applique les consignes de rendu de vassili à chaque vidéo (`--classic` pour revenir à l'ancien format 28-38 s) :
- **Durée 12,5 à 15,7 s** : fin de simulation entre 10,3 et 13,5 s (`retention.BATCH_WINDOW`), ralenti de 0,8 s à x0,4, 1 s de suite. Pas de carton de fin. Au-delà de 16 s, le fichier dépasse 25 Mo (limite d'envoi vers le Drive).
- **Accroche dès la 1re image** (3 à 7 mots, Poppins 100 px, y = 345, hors des 15 % du haut) : `retention.HOOKS`, 4 types (question, défi, compte, pari) en cycle mélangé dans le lot. Elle disparaît quand le résultat s'affiche. Compteur ou score de la mécanique toujours visible.
- **Moment fort à 1 s de la fin**, puis les 0,35 dernières secondes se fondent dans la 1re image (boucle). Aucune intro ni fondu au début.
- **Caméra** : zoom lent (7 %) qui se resserre vers la fin, tremblement sur les pops et l'impact final, flash.
- **Audio** : une note douce par impact, hauteur qui monte avec la tension (+4 degrés), beat discret (`audio._bed` : kick, clap, charleston à 96-124 BPM, environ un tiers du niveau des effets) qui s'arrête au ralenti, accord final, fondu de 60 ms pour la boucle.
- **Encodage** : 1080x1920, 60 i/s, H.264 en débit constant à 12,3 Mb/s (`nal-hrd=cbr`), AAC 192k.
- **Variété** : palette (8 thèmes en cycle mélangé, sauf la presse au fond noir), type d'accroche, instrument et durée changent d'une vidéo à l'autre ; `retention.combo()` signale une combinaison déjà vue dans les 30 dernières vidéos du log.
- **Titre < 50 caractères** avec « simulation », « satisfying » ou « physics » (`short_title` ajoute « | Simulation », « | Physics sim » ou « | Satisfying ») ; description = 1 phrase + 4 hashtags (#shorts #simulation #satisfying + celui de la mécanique).
- **Checklist automatique** (`retention.check`, résultat dans `log[...]["retention"]["checks"]`) : format, débit, audio présent, durée 12-22 s, aucun plan figé > 1 s, moment fort dans les 2 dernières secondes, boucle (dernière image ≈ première), 1re image non noire. Une vidéo qui échoue passe en `qc_failed` : la refaire avec `--count 1 --seed <autre>`.
- Boucle d'apprentissage hebdo (étape bilan) : classer les Shorts par vues et « vu jusqu'au bout », repérer ce que partagent les 3 meilleurs et les 3 pires, pondérer le lot (`--weights`) : 60 % de variantes de ce qui marche, 30 % de concepts proches, 10 % de tests ; écarter ce qui plafonne sous 70 % de « vu jusqu'au bout ».

## Mesures (2026-10-24, 4 CPU, 60 i/s)
- Simulation : 0,3 à 8 s par candidate.
- Rendu : environ 88 s par vidéo de 45 s sur un worker ; 2 workers en parallèle donnent environ 44 s par vidéo. Un lot de 70 prend environ 55 min. Si ça ne tient pas, passer `--fps 30` (rendu environ 2 fois plus rapide).
- Taille : 6 à 22 Mo par vidéo (la course de couleurs avec beaucoup de particules est la plus lourde). 70 vidéos font environ 0,7 Go par semaine.
- Audio : -14 à -19 LUFS, crête à -1,5 dB environ, sans saturation.

## Architecture
- `generator/physics.py` : balles (`Balls`), collisions balle-balle vectorisées (impulsions + correction de position), paroi circulaire avec ouverture (les extrémités de l'arc sont des obstacles ponctuels), détection d'évasion.
- `generator/scene.py` : `Timeline` / `Frame` / `Event`, le format entre simulation et rendu. Simulation toujours à 60 i/s. Cercle centré en (520, 1060), R = 410 (légèrement à gauche, car le bord droit et les 300 px du bas sont masqués par l'interface).
- `generator/render.py` : fond en dégradé avec vignette, anneau néon, halo (couche 1/4 floutée), balles avec reflet, traînées, particules, titre, interface, texte final animé, carton de fin de 2,8 s (objet final en grand au centre pour les fusions et les chats). Encodage via un tube vers ffmpeg (libx264 veryfast CRF 20, yuv420p, AAC 160k, faststart).
- `generator/audio.py` : rebond, choc, pop, carillon, explosion, arpège de victoire, nappe ; gamme pentatonique avec une tonique aléatoire ; 6 voix max ; normalisation + tanh.
- `generator/text.py` : Poppins Bold (`assets/fonts`, licence OFL ; DejaVu en secours), sprites en cache.
- `generator/mechanics/<nom>.py` : `NAME`, `TITLES`, `DESCRIPTIONS`, `HASHTAGS`, `sample(rng)`, `simulate(seed, params) -> Timeline|None`, `score(tl)`, `comment(tl, rng)`. À enregistrer dans `mechanics/__init__.py`.
- La durée cible est garantie par construction : l'événement final doit tomber entre 22 et 32 s de simulation (26 à 53 s avant le 01/11). S'y ajoutent 2,2 s de ralenti, 1 s de suite et 2,8 s de carton, soit une vidéo de 28 à 38 s.
- Suspense : les 1,2 s de simulation avant l'événement final passent au ralenti (x0,35, positions interpolées), avec un assombrissement des bords et des battements de cœur.

## Mécaniques
| Nom | Principe | Fins | Astuce durée |
|---|---|---|---|
| grow_ball | grossit de `growth` px à chaque rebond ; variante `escape` avec ouverture tournante | FULL! / ESCAPED! / TOO BIG! | `growth` réajusté jusqu'à 6 fois (escape : 30 sous-graines) |
| color_escape | chaque évasion = +1 point et 2 balles de cette couleur (plafond par couleur pour éviter l'emballement) | « X WINS! » | N (premier à N) choisi après la simulation pour une fin dans la fenêtre, serrée de préférence |
| merge_balls | deux objets de même niveau fusionnent (planètes de la Lune au Soleil, dessinées par code dans `generator/objects.py`) ; rangée de niveaux « ? » | « JUPITER! » / FULL! | niveau objectif = le plus haut atteint dans la fenêtre (minimum 5) |
| bounce_spawn | chaque rebond de la balle blanche « mère » ajoute une balle | « 128! » | objectif (50…200) choisi après la simulation |
| crusher | presse hydraulique (style NexusBox, fond noir `flat`) : **seul le plateau écrase** (enfoncement cumulé `squeeze` sur une balle soutenue) ; une balle écrasée donne 4 éclats de rayon x0,42 (la pile se tasse), la plus petite taille part en poussière ; chaque coup descend plus bas jusqu'au fond. Aucun compteur | FLAT! | profondeur des coups planifiée (`t_full`, `curve`), fin = coup le plus profond |
| rings_escape | une balle (ou un chat) doit sortir de 7 à 13 anneaux concentriques tournants avec ouverture ; chaque anneau franchi éclate | FREE! | ouvertures élargies ou resserrées entre essais (`gap_scale`) |
| strings | 2 ou 3 balles ou chats (anneau de couleur autour des chats), **attachés à la paroi par des fils** (ancre sur la paroi, autre bout sur la balle ; retours de vassili du 2026-10-25). Règles strictes : chaque rebond sur la paroi accroche un nouveau fil ; une balle qui touche le fil visible d'une autre couleur le coupe ; plus de fil = éliminé. Aucune probabilité ni temps de repos | « RED WINS! » | fenêtre propre à cette mécanique : fin entre 12 et 30 s (vidéo de 18 à 36 s, le qc signale « durée » : normal), jusqu'à 25 sous-graines. Les parties attachées sont courtes par nature (un passage près d'une balle coupe tout son faisceau) |
| lane_race | deux couloirs côte à côte fermés par 5 à 7 barrières à points de vie croissants ; chaque frappe retire 1 point ; barrière cassée = règle du couloir (×2/×3 : chaque balle se multiplie ; +a : a balles de plus). Le couloir ×m part d'1 balle, le +a de 4 à 12 (idée du reel envoyé par vassili le 2026-10-26, recréée par code). Seuls chiffres : les points de vie des barrières, qui baissent à chaque frappe | « ×3 WINS! » / « +2 WINS! » | jusqu'à 10 essais : points de vie mis à l'échelle (durée) et croissance corrigée selon le vainqueur et l'écart (arrivée serrée) |
| melody_bounce | une balle joue un air connu : chaque rebond sur une plateforme = la note suivante, pile sur le temps (vol balistique résolu de note en note, gravité fixe ; attente sur la plateforme pour les notes longues). Hauteur de plateforme = hauteur de la note, couleur = classe de hauteur. Airs du domaine public uniquement (`SONGS` : Ode à la joie, Lettre à Élise, Marche turque, Eine kleine Nachtmusik, Antre du roi de la montagne avec accélération, Twinkle, Jingle Bells, Frère Jacques, Mary). Une fois sur deux : beat original style Gen Z (`generator/beats.py` : trap, phonk avec cloche, drill ; nouveau refrain de 2 mesures à chaque vidéo, batterie et basse 808 synthétisées, le beat tombe après 2 mesures), demandé par vassili le 2026-10-26 à la place de vrais morceaux de rap (refusés : droits d'auteur, Content ID). Idée de vassili du 2026-10-26 | nom de l'air (« ODE TO JOY! ») ou du style (« PHONK! ») | l'air est repris jusqu'à au moins 28 s ; tempo tiré dans la plage de l'air |

Score qualité : durée proche de 42 s, fin serrée, changements de leader, type de fin. Pour color_escape, on favorise fortement la victoire d'un point et un dernier changement de leader tardif (paramètre `cap` bas pour éviter l'emballement).

## Style (retour utilisateur du 2026-10-24)
- **Texte à l'écran quasi absent** : `overlay` très court ou vide (`OVERLAYS` dans chaque mécanique ; vide une fois sur deux). Interface réduite à un chiffre (%, compteur, scores) ; texte final court (FULL!, OUT!, STUCK!, MAX!, RED!, 128!) ; pas de sous-titre. Le titre YouTube (`title`) garde la question en anglais.
- **Sons doux et variés** (retour de vassili du 2026-10-26 : les sons rigolos « agressent les oreilles ») : instruments synthétisés (`audio.SOFT` : kalimba, marimba, piano feutré, boîte à musique ; harpe et gouttes retirées à la demande de vassili), gamme, octave et réverbération tirées à chaque vidéo (`params["sound"]`), au plus 10 notes par seconde et 4 voix, filtre des aigus, fin en accord au lieu d'une explosion, environ -18/-19 LUFS. Les vidéos de chats gardent le miaou une fois sur trois. Les packs rigolos (miaou, boing, coin-coin, couic) restent disponibles via `--sfx`.
- **Suspense jusqu'au bout** : ralenti final, fins serrées.
- **Fin en boucle** : les 0,45 dernières secondes du carton de 2,8 s se fondent dans la première image (`LOOP_FADE`), pour que la relecture enchaîne sans coupure.
- **Premier commentaire automatique** : `comment(tl, rng)` dans chaque mécanique, une question adaptée à la vidéo (champ `first_comment` du log), envoyée comme `firstCommentText` à Metricool. Metricool ne peut pas l'épingler.
- **Image de chaîne** : `python3 -m generator.branding` génère `assets/branding/avatar.png` et `banner.png`. Textes de chaîne dans `assets/branding/channel.md`.
- **Objets plutôt que balles pour la fusion** (demande du 2026-10-24) : série tirée au hasard dans `objects.SETS`, soit des planètes procédurales, soit des chats de dessin animé dessinés par code (du chaton au King Cat, avec un miaou dont la hauteur suit la taille). Dans grow_ball, 35 % des vidéos utilisent un chat. En fusion de chats, 70 % des vidéos finissent sur « CHAD CAT » (`objects.CHAD`, chat bodybuildé dessiné par code, `params["chad_level"]` = niveau objectif). Chute lente (gravité de 650 à 1100).
- Mélodies : uniquement du domaine public (compositeurs classiques, comptines traditionnelles) ou composées par code (`beats.py`), jamais de chanson récente ni de son d'un autre créateur, même rejouée note à note (Content ID reconnaît la mélodie).
- Mèmes et sons viraux d'autres créateurs : refusés (droits d'auteur et contenu réutilisé non monétisable). On recrée l'esprit par code. Idées de formats : `state/ideas.md`. D'autres séries d'objets dessinées par code pourront s'ajouter (gemmes, fruits stylisés…), sans aucune marque ni personnage.

## Métadonnées
Titre anglais en question ou défi (dans `TITLES`, cohérent avec ce qui est affiché). Description : 1 ligne + hashtags (`#shorts #satisfying #simulation …`).
Metricool : type short, privacy public, category GAMING, isAiGeneratedContent false, madeForKids false.

## Publication
- `state/settings.json` : `autopublish` false = posts créés avec createScheduledPostForReview (validation par l'utilisateur dans Metricool) ; true = createScheduledPost direct.
- Pousser les vidéos par paquets d'un jour (environ 10 vidéos par commit et par push) pour éviter les refus de push trop gros.
- Depuis le 2026-10-24, le mode auto refuse toute création de post Metricool (en validation, brouillon ou direct). On génère donc `python3 -m generator.metricool_csv --date <date>`, qui écrit `/mnt/project-files/metricool/<date>.csv`, et l'utilisateur l'importe lui-même (calendrier > Import CSV). Ne jamais passer par le navigateur ou une session remote pour contourner ce refus (l'utilisateur l'a demandé, et on a refusé).
- **Mode actuel (choix de l'utilisateur du 2026-10-24)** : publication manuelle dans YouTube Studio (Metricool gratuit plafonne à 20 vidéos par mois). Pour chaque jour du lot, copier les vidéos renommées avec leur titre dans `/mnt/project-files/a-publier/<date>/`, avec une `fiche.md` (heure, description + question du premier commentaire). Guide : `/mnt/project-files/a-publier/guide-youtube-studio.md`. Un fil accepte au plus 6 pièces jointes par message et 24 au total : ne pas joindre les vidéos, renvoyer vers la Bibliothèque (dossier `a-publier/<date>`) et joindre seulement la fiche.
- **Google Drive (demande du 2026-10-24, remplace Metricool dans l'étape 4 de la tâche hebdo)** : Google Drive pour ordinateur est installé sur le PC de vassili (LAPTOP-9OTGA0F0), son Drive est en `G:\Mon Drive`. Dossier principal « Vidéos » (id `1qdVsERucrRgdEZAFCqgluo8-_bsnSN-u`, `G:\Mon Drive\Vidéos`), un sous-dossier par semaine « Semaine du <premier jour du lot> » (le premier : « Semaine du 2026-10-25 », id `1SGv075LmNRY9LdNvpk94dJcBUizBwsY_`). Chaque semaine, après le rendu :
  1. Connecteur Google Drive : créer le sous-dossier (`create_file`, mimeType `application/vnd.google-apps.folder`, parentId du dossier « Vidéos »), puis une Google Sheet « Fiche <date> » (colonnes Date, Heure (WITA), Titre, Description à coller (description + question), Fichier vidéo, Publiée ?), une ligne par vidéo.
  2. Vidéos : le connecteur ne peut pas les envoyer (contenu en base64 dans l'appel). On passe par le PC : `device_commit_files` (stagedPath sous `/mnt/project-files/drive-staging/<date>/`) vers `G:\Mon Drive\Vidéos\Semaine du <date>\<titre>.mp4`. Retirer `? \ / : * " < > |` des noms (Windows), le titre exact reste dans la fiche. Au plus 25 Mo par fichier en pratique (refus HTTP 400 au-dessus ; réencoder au-dessus de 24 Mo : `ffmpeg -c:v libx264 -preset medium -crf 28 -c:a copy -movflags +faststart`). Nom de fichier « <titre exact, avec ? et ponctuation> h:mm AM|PM.mp4 » dans un sous-dossier par jour (« 1 Lundi 02 »), heure WITA en AM/PM demandée par vassili le 2026-11-01, colonne Heure de la fiche aussi en AM/PM ; le titre YouTube reste sans heure et 100 Mo par appel. Le shell `device_bash` ne voit pas `G:` et n'a pas accès à raw.githubusercontent.com. Si le PC est injoignable, le dire dans le mail et renvoyer vers la Bibliothèque.
  3. Mettre à la corbeille les vidéos de la semaine précédente (connecteur Drive : `search_files` avec parentId du sous-dossier précédent, puis `trash_file` sur chaque vidéo ; garder la fiche).
  4. Envoyer un mail à vassili (vass.bierardain@gmail.com, Gmail `send_message`, demandé par lui le 2026-10-24) : objet « N nouveaux Shorts à publier (semaine du <date>) », liens du dossier et de la fiche, rappel de remettre le « ? » dans les titres, programme jour par jour.
- 2026-10-24 : Short de test non répertorié programmé (Metricool 405051945). Metricool récupère bien l'URL raw et la recopie sur static.metricool.com.

## Comptes
- Metricool : blogId 7627641, fuseau Asia/Makassar, chaîne YouTube UCMu0izz7oXj-ZFSW08sIyOQ.
- vidIQ : compte connecté, chaîne YouTube non liée au 2026-10-24.
- Média publié = URL raw : `https://raw.githubusercontent.com/Qboli33/shorts-sim/main/<file>` (vérifier HTTP 200 et la taille avant de programmer).

## Tâche planifiée
« Lot hebdo Shorts simulations » : chaque dimanche à 18:47 (Asia/Makassar), elle reprend la session de mise en place et exécute le cycle complet (bilan, mix, 70 Shorts, Metricool en validation, récapitulatif).

## Ménage du dépôt
Supprimer de `out/` les vidéos publiées depuis plus de 14 jours. Au-delà d'environ 1 Go, réécrire l'historique avec une branche orpheline qui ne garde que l'état courant (`git checkout --orphan fresh && git add -A && git commit && git branch -M main && git push -f origin main`), (autorisé par le brief de l'utilisateur).

## Décisions
- 2026-10-24 : OpenCV et Poppins n'étaient pas préinstallés. pip fonctionne : `setup.sh` installe OpenCV, et la police est versionnée dans le dépôt.
- 2026-10-24 : les balles évadées disparaissent avec un pop, au lieu de tomber hors du cercle (plus lisible et moins coûteux).
- 2026-10-24 : les 5 Shorts de test sont dans `out/2026-10-24/` (statut `test` dans le log).
- 2026-10-24 : le mode auto de la session refuse `createScheduledPostForReview` même avec l'accord écrit de l'utilisateur. Règle ajoutée dans `.claude/settings.json` (accord de l'utilisateur), effective dans une nouvelle session. Si c'est encore refusé : écrire la liste des posts dans `/mnt/project-files/metricool/<date>.md` et la donner à l'utilisateur.

## Décisions (suite)
- 2026-10-25 : vassili a signalé que toutes les presses étaient bugguées (le plateau ne touchait presque jamais les balles, qui cassaient toutes seules au fond) et voulait moins de compteurs et des formats plus originaux, comme NexusBox, BallSimule et Atul's Animation. La presse a été réécrite, puis `rings_escape` et `strings` ont été ajoutés. Les 14 presses de la semaine du 26/10 ont été remplacées.

- 2026-11-01 : le lot de la semaine du 02/11 au 08/11 a été fait le 01/11 à la demande de vassili (fil « Créer les vidéos de la semaine »). **Le déclenchement de la tâche hebdo du 01/11 au soir s'arrête au bilan (étape 1) et n'enchaîne ni production ni livraison** ; la tâche reprend le cycle complet le 08/11 (lot du 09/11 au 15/11). Règle générale : si `state/log.json` contient déjà des vidéos `delivered` pour le lundi qui suit, ne pas refaire le lot.
- 2026-11-01 : stats du 29/10 appliquées : vidéos de 28 à 38 s (`MIN_FINALE, MAX_FINALE = 22, 32`, cible 28 s), 3 grow_ball + 3 color_escape par jour, anneaux moins nombreux (5 à 8) et plus rares. Son « bloop » (validé le 29/10) ajouté aux instruments doux, 2 fois dans le cycle. Compteur de grow_ball à partir de 0 %. Le mode « groove » (rythme de morceaux existants) n'est pas repris : vassili ne l'a pas aimé.

- 2026-11-01 : lot du 02/11 au 08/11 : 70 Shorts, rendu environ 6 min par jour de 10 (vidéos de 28 à 38 s, 2 workers), 553 Mo au total. Il ne simule que 18 candidates par jour : 4 courses de couleurs jouées d'avance (score < 0,2) ont été refaites avec `--count 1 --candidates 30 --seed <autre>` (attention, des graines de base proches se recouvrent : écarter d'au moins 1000). Volume : les presses et quelques fusions sortaient à -22/-25 LUFS, remontées à -18 avec `loudnorm` (vidéo copiée). Drive : dossier « Semaine du 2026-11-02 » (id 19dHF3lQfjg-qNSC90veUvQiw_nDo7WpS), fiche id 1QT96VO7-VVu8wW27cuiqExzowXyKM-n_C2NQQ5nQr8k. Corbeille : vidéos du 25/10 et du 26 au 31/10 (celles du 01/11 gardées, à publier le jour même).

- 2026-11-03 : vassili a envoyé des consignes « rétention » (12-22 s, accroche texte dès la 1re image, pas de carton de fin, boucle, compteur visible, beat discret sous les sons, ≥ 12 Mb/s, AAC 192k, checklist). Mode `render(..., retention=...)` et `python3 -m generator.retention` (4 vidéos de `SPECS`, checklist automatique `check()`). Essai 2 : 4 Shorts de 13 à 16 s dans `/mnt/project-files/essai 2/` et `G:\Mon Drive\Vidéos\essai 2`, statut `essai` dans le log, validé par vassili le 03/11 (« c'est bien, intègre-le au script de la semaine ») : format par défaut du lot hebdo.

- 2026-12-14 (fil « Analyser la baisse de vues ») : vues par vidéo relevées sur la page publique de la chaîne (navigateur intégré, lecture seule, 502 Shorts). Du 09/11 au 10/12, 12 % des Shorts (plus de 5 000 vues) font 65 % des vues : lane_race (moyenne 8 800), strings avec chats (« Pick a cat. Who survives? » 14 500, « Cut the strings! Which cat survives? » 19 800) et crusher (« Every crush makes 4 more balls », très inégal). Les autres plafonnent vers 1 000. La baisse vient de journées entières bloquées vers 20-100 vues (05, 06, 10, 12, 13/12 ; déjà le 10/11 après 34 envois en 2 jours) et de moins de gros succès. Mix par défaut changé (voir « Lancer un lot »), titres morts retirés (crusher « 1 crush = 4 balls… », « Hydraulic press vs N balls » ; rings « Escape all N rings? »), 85 % de chats dans strings, grow_ball surtout « fill ». Détail dans `state/performance.md`.

- 2026-12-29 : les presses publiées depuis le 23/12 font 2 à 19 vues et 0 % de flux Shorts (aucune restriction dans Studio, probablement vues comme doublons : même titre, fond noir, même déroulé). crusher retiré du mix par défaut ; `batch` évite un titre déjà utilisé dans les `RECENT_TITLES` (18, variable d'environnement) dernières vidéos du journal ; nouveaux titres pour lane_race et strings. Les presses du 30/12 au 03/01 et la boule qui grossit du 02/01 ont été remplacées (fil « Remplacer les presses du lot »).

## À faire
- bounce_spawn produit des fichiers lourds (environ 40 Mo, avec beaucoup de balles en mouvement). Réduire si le dépôt grossit trop.
- Nouvelles mécaniques (au moins 1 par semaine) : anneaux concentriques qui se brisent, couleurs qui se convertissent, labyrinthe qui rétrécit, etc.
- 2026-11-15 : lot du 16 au 22/11 livré (70 Shorts, dossier « Semaine du 2026-11-16 », une seule fois). `device_commit_files` refuse désormais tout nom contenant « : », « ! », « ? », « . » ou «  - » : noms « titre 8h05 AM.mp4 » (ponctuation et « × » retirés, « 1 ball x3 » à la place). Le titre exact reste dans la fiche, avec la colonne Fichier vidéo recopiée du même nom. Trois vidéos du lot remplacées (boucle) ; une quatrième retirée pour la règle de 3 sur 10 (grow_ball). `out/` est désormais ignoré par git (`.gitignore`).
- 2026-11-22 : lot du 23 au 29/11 livré (70 Shorts, dossier « Semaine du 2026-11-23 » id 1rjHqJfSdTgh3krW36M-BP8ETO6T_697F, fiche id 1k51oohuXXx9Al5zktpSQrHHdqh3FlYGkio_6Bwx8tss, mail envoyé). 6 vidéos refaites (3 qc_failed, 2 courses jouées d'avance, 1 manquante) avec `--count 1 --weights <autres>=0,<mécanique>=1`. Corbeille : jours 16 à 21/11 (le 22 gardé ; « 3 Mercredi 18 » et « 5 Vendredi 20 » déjà supprimés par vassili). Piège : `device_commit_files` a renvoyé un 404 persistant sur un fichier pourtant présent dans /mnt/project-files ; un réencodage sous un autre nom (crf 22, 2,7 Mo) est passé.
