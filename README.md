# garvis

## Configurare l'ambiente
```bash
source ../venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.
```

## Generare gli scenari 2D + tempo


```bash
python -m scenario.scenario2d generate --num 1200 --seed 42 \
  --output data/traiettorie_aerei.csv --types Collision LoS
```

## Visualizzare gli scenari 2D + tempo

Per visualizzare le immagini di 3 scenari nella cartella `data`:

```bash
python -m scenario.scenario2d visualize --input data/traiettorie_aerei.csv
```

## Eseguire l'algoritmo genetico

Tutti i parametri statici del problema sono definiti in `scenario/conf.py`.

```bash
python -m ga.run_nsga2 --population 100 --workers 16
```

Per ogni scenario vengono salvati i fronti alle generazioni 50, 100, 150,
200 e 250, ad esempio `data/0_pareto_front_50.json` e
`data/0_pareto_front_250.json`. Le generazioni si possono configurare con:

```bash
python -m ga.run_nsga2 --snapshots 50 100 150 200 250
```

Per potare tutti gli snapshot e creare lo split per scenario fisico:

```bash
python -m ga.prune_pareto_front data
```

Tutti gli snapshot dello stesso scenario vengono collocati in
`data/pruned/train` oppure in `data/pruned/test`.

Ogni gene mantiene il formato `(tempo_sec, delta_prua_deg, velocita_kmh)`;
le rotte hanno punti `[x, y, tempo_sec]` e la separazione e' calcolata
 nel piano XY.

## MAP-SAC: imitation learning offline per Gen0

MAP-SAC è un actor addestrato
offline con imitation learning (behavioral cloning): osserva le dimostrazioni
storiche delle soluzioni Pareto e impara a ricostruire le azioni dei geni.
Il checkpoint `checkpoint_0_model.zip` viene poi usato per inizializzare la
popolazione Gen0 del GA.

Nel training attuale la quota di individui Gen0 inizializzati dal clone è
controllata da `--sac-fraction`; la parte restante viene campionata casualmente.
Il nome dell’opzione è storico, ma è quello esposto dalla CLI corrente.

Classic BC usa solo la loss di behavioral cloning:

```bash
python -m ga.map_sac.pipeline train \
  --data data/traiettorie_aerei.csv \
  --run-dir results/map_sac_classic \
  --sac-fraction 0.6 \
  --lambda-safety 0
```

Safety-aware BC riusa lo stesso split train/validation del Classic BC tramite
`--split-from` e aggiunge una componente di sicurezza con `--lambda-safety`
positivo, così la loss favorisce la generazione di soluzioni feseable:

```bash
python -m ga.map_sac.pipeline train \
  --data data/traiettorie_aerei.csv \
  --run-dir results/map_sac_safety \
  --sac-fraction 0.6 \
  --split-from results/map_sac_classic/metadata.json \
  --lambda-safety 1
```

Il pilot  Random / Classic BC / Safety-aware BC valuta soltanto Gen0:

```bash
python -m ga.map_sac.run_gen0_pilot \
  --input data/traiettorie_aerei.csv \
  --classic-model results/map_sac_classic/training/checkpoint_0_model.zip \
  --safety-model results/map_sac_safety/training/checkpoint_0_model.zip \
  --population 100 --count 200 --map-sac-oversampling-factor 3
```

`--map-sac-oversampling-factor` aumenta i candidati valutati nel pilot; non
modifica il training del clone. Le opzioni `--demo-fraction`, `--map-fraction`
e `--safety-positive-weight` non fanno parte della CLI attuale.


## Visualizzare i risultati del GA

Legge `data/{i}_pareto_front_{g}.json` e genera la mappa delle rotte e il grafico degli obiettivi.

```bash
python -m ga.pareto_vis --no-annotations --max-candidates 100 --output-dir data/plots
```
Genera la mappa XY delle rotte e il grafico degli obiettivi Pareto.

## Addestrare il contextual bandit con etichette fuzzy

L’ambiente RL legge tutti i fronti Pareto potati presenti in
`data/pruned/train`. Ogni fronte può contenere al massimo 100 rotte; i fronti
più corti vengono completati con il valore di padding `-1` e le azioni vuote
vengono mascherate, quindi non possono essere selezionate dalla policy.

Lo split di validation viene effettuato per gruppo `exp_*`: tutti gli snapshot
derivati dallo stesso incontro fisico restano nello stesso split. In questo
modo le stesse situazioni non possono comparire contemporaneamente in training
e validation. La cartella esterna `data/pruned/test` non viene mai letta
durante il training né usata per scegliere il modello.

```bash
python -m recommender.rlfuzzy train \
  --data data/pruned/train \
  --timesteps 600000 \
  --seed 42 \
  --output-dir .

python -m recommender.rlfuzzy compare \
  --model best_model/best_model.zip \
  --train data/pruned/train \
  --test data/pruned/test \
  --training-seed 42 \
  --evaluation-seed 42 \
  --shuffles 5
```

Il training usa `seed 42`; anche la valutazione viene resa riproducibile con
`--training-seed 42` e `--evaluation-seed 42`. Il comando `compare` va eseguito
solo dopo il training e usa il test esclusivamente per la valutazione finale.


Valuta l'oracolo fuzzy sui JSON potati di train e test:

```bash
python -m recommender.fuzzy_test data/pruned --no-scenario-plots
```

Il comando genera il riepilogo dei voti, le membership function e
`recommender/data/fuzzy_plots/fuzzy_scores.json`. Salva inoltre
`fuzzy_coverage.json`: copertura delle 27 celle degli antecedenti sul dataset.

## Raccolta HITL e fine-tuning

La raccolta HITL supporta scelta umana, profili sintetici `ppo`, `best`,
`median`, `worst` e il mix configurabile con `--decision mixed --mix ...`.
Il fine-tuning usa tali profili come strati del dataset.

```bash
python -m hitl.run --data data/pruned/test --model best_model/best_model.zip \
  --output hitl/datasets/human_labels.jsonl
python -m fine_tuning.train --feedback hitl/datasets/human_labels.jsonl \
  --model best_model/best_model.zip
```

## Distillazione e drift dei PPO

La distillazione approssima i logit dei due ranker (`PPO0` e `PPO10`) con la
stessa base linguistica, così il confronto è un vero drift e non un confronto
tra regole diverse. Gli antecedenti sono fissi e coerenti con `rlfuzzy`; i
conseguenti e i pesi sono invece appresi dai dati. Train e validation sono
separati per scenario fisico, mentre il test serve solo per la valutazione.

TSK di ordine 2: 27 regole condivise e 10 coefficienti quadratici per regola
(270 coefficienti complessivi). I grafici mostrano, per ogni regola, l'effetto
locale delle tre fitness (`path ratio`, `horizontal error`, `bearing error`).

Mamdani: 16 regole linguistiche condivise, conseguente discreto e peso appresi;
il grafico mostra il drift di conseguenti e pesi.

Generare gli artefatti dei due PPO (i file di output sono create-only: usare un
nome nuovo o rimuovere prima un vecchio file):

```bash
python -m interpretability.tsk_quadratic_ridge \
  --model risultati/addestramento/ppo/best_model/best_model.zip \
  --output risultati/interpretability/tsk2/ppo0.json
python -m interpretability.tsk_quadratic_ridge \
  --model risultati/addestramento/fine_tuning_hitl/ppo_10/model.zip \
  --output risultati/interpretability/tsk2/ppo10.json

python -m interpretability.mamdani_linguistic \
  --model risultati/addestramento/ppo/best_model/best_model.zip \
  --search-fronts 0 \
  --output risultati/interpretability/mamdani/ppo0.json
python -m interpretability.mamdani_linguistic \
  --model risultati/addestramento/fine_tuning_hitl/ppo_10/model.zip \
  --search-fronts 0 \
  --output risultati/interpretability/mamdani/ppo10.json
```

Confrontare i due artefatti e creare i grafici del drift:

```bash
python -m interpretability.tsk_rule_drift \
  --ppo0 risultati/interpretability/tsk2/ppo0.json \
  --ppo10 risultati/interpretability/tsk2/ppo10.json \
  --fronts risultati/addestramento/genetico/pruning/test \
  --output-dir risultati/interpretability/drift_tsk2_ppo0_vs_ppo10

python -m interpretability.mamdani_rule_drift \
  --ppo0 risultati/interpretability/mamdani/ppo0.json \
  --ppo10 risultati/interpretability/mamdani/ppo10.json \
  --output-dir risultati/interpretability/drift_mamdani_ppo0_vs_ppo10
```
