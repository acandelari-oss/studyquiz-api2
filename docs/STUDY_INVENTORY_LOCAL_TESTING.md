# Riserva quiz e flashcard — verifica locale (17 dicembre 2026)

## Stato

Implementati migrazione, servizi di preparazione, repository transazionale, worker separato, prelievo dalla riserva, preferenze Study Mode e notifiche. La funzionalità è disattivata per default: richiede `DOUNO_STUDY_INVENTORY=1` nel backend e nel worker. Con flag spento le route di generazione restano sul percorso normale e non interrogano le nuove tabelle.

Nessuna migrazione applicata a Supabase e nessuna generazione a pagamento eseguita durante questi test. La prova manuale del normale percorso quiz/flashcard è stata completata dall'utente; il nuovo percorso con provider reale deve ancora essere provato.

## Comportamento

- Due riserve indipendenti, ciascuna con target 100 e soglia di refill 30. Il worker prepara lotti fino a 10 elementi usando i servizi e i controlli di qualità condivisi.
- All'ingresso in Study Mode si scelgono difficoltà e stile quiz. Le lingue seguono la lingua dell'interfaccia. Le preferenze si possono modificare anche per progetti già in Study Mode.
- Il cambio di profilo conserva il materiale precedente ma disattiva il suo refill. Se il profilo flashcard non cambia, la sua preparazione prosegue.
- La distribuzione continua tra i topic senza ripartire sempre dal primo. La selezione per categoria resta rispettata; i topic senza fonti idonee continuano a essere esclusi.
- Le richieste prenotano materiale compatibile e generano solo quanto manca. Il salvataggio finale è atomico: nessuna attività parziale. Le fonti sono ricontrollate prima della pubblicazione.
- Chiavi di idempotenza e prenotazioni impediscono il doppio consumo concorrente. Le prenotazioni scadute vengono recuperate dal worker.
- Le richieste dello studente hanno precedenza sui nuovi job in background dello stesso progetto; una chiamata AI già iniziata può terminare.
- Un unico popup per progetto quando una delle due riserve raggiunge 30, chiudibile e con scomparsa automatica dopo 8 secondi. Lo stato mostra la disponibilità corrente, che non garantisce copertura di una specifica categoria.
- Credito provider esaurito: arresto dei tentativi interessati e stato di preparazione interrotta. Dopo la ricarica, riconfermare le preferenze per riprendere i job falliti.

## Schema

`migrations/20261216_study_inventory.sql` è additiva e ripetibile. Introduce nove tabelle e colonne nullable `inventory_item_id` nelle attività esistenti. Non avvia generazioni.

I test verificano isolamento dei ruoli client, proprietà del progetto, separazione quiz/flashcard, unicità di consumo, invalidazione delle fonti e cancellazioni. Il database di test ha uno schema minimo: prima dell'attivazione online provare la migrazione su uno staging aggiornato, inclusi privilegi del ruolo backend e policy esistenti.

## Test automatici

Dalla directory `/Users/MOKA/DOUNO/studyquiz-api2`:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_quiz*.py' -q
venv/bin/python -m unittest tests.test_generation_services tests.test_generation_failures tests.test_generation_diagnostics tests.test_topic_generation_coverage tests.test_topic_refill_reassignment -q
DOUNO_TEST_PG_PORT=55439 venv/bin/python -m unittest tests.test_study_inventory_runtime -q
```

Il test PostgreSQL è opt-in: non legge DATABASE_URL né .env, usa esclusivamente 127.0.0.1 e crea/elimina database `douno_inventory_test_*`. Richiede un PostgreSQL locale con permessi di creazione database. Non usare la porta di un tunnel verso produzione.

Verificati refill fino a 100 per entrambe le attività, soglia 30, richieste miste, pubblicazione reale SQL, concorrenza, replay idempotente, modifica fonti, cambio preferenze, bilanciamento stili, lease scadute, quota esaurita e API. Le risposte AI sono simulate: questi test non misurano qualità, costo o latenza del provider reale.

## Avvio del pilot locale

1. Usare un database di sviluppo/staging con un progetto di test e fonti idonee. Verificare che il backend locale punti proprio a quel database: eseguire il codice in locale non rende locale Supabase.
2. Applicare a quel database l'intero file `migrations/20261216_study_inventory.sql`.
3. Avviare il backend con il consueto comando, aggiungendo la variabile `DOUNO_STUDY_INVENTORY=1`, e avviare il frontend aggiornato.
4. In un secondo terminale, dalla directory backend, con la stessa configurazione database/provider:

```bash
DOUNO_STUDY_INVENTORY=1 venv/bin/python -m study_inventory_worker
```

Usare inizialmente un solo processo worker. Questo comando avvia generazioni reali a pagamento quando sono presenti job.

5. Entrare in Study Mode e confermare difficoltà/stile. Per un progetto già in Study Mode aprire il controllo delle preferenze della riserva e salvarle.
6. Verificare il box sotto Recent activity nella dashboard, i contatori nella sidebar e il popup unico. Richiedere un quiz mentre la preparazione continua, poi un quiz su una categoria specifica e delle flashcard. Controllare numero, fonti, spiegazioni e cronologia.
7. Lasciare arrivare le riserve a 100, consumare fino a 30 e verificare il ritorno a 100. Cambiare stile e controllare che le nuove richieste usino il profilo corretto.

Per disattivare: arrestare il worker e riavviare il backend senza il flag (o con valore 0). Le tabelle possono restare; non eliminarle se contengono materiale già usato. Non è stato eseguito alcun push o deploy.

## Lotti incompleti in background

Il worker può conservare un lotto sotto il target (per esempio 9 domande valide su 10), dopo gli stessi controlli di qualità e la preparazione finale. Un lotto vuoto o non valido continua a fallire. Questa eccezione non si applica alle richieste dello studente, neppure quando usano la riserva: il numero richiesto resta obbligatorio.

Per riprendere una riserva interrotta sopra la soglia 30, riavviare backend e worker con il codice aggiornato e riconfermare le medesime preferenze. La conferma esplicita permette di tornare al target 100, senza cancellare il materiale disponibile. Il refill automatico ordinario mantiene la soglia 30.

Dopo la conferma di ingresso in Study Mode si apre sempre la dashboard, anche entrando da un modulo o da un’attività. Il box flottante precedente è stato rimosso. Riavviare backend e worker per la logica della notifica unica; nessuna nuova migrazione SQL.
