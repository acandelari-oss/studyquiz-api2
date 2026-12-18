# Magazzino di studio — schema e flusso proposti

Stato: progettazione, 16 dicembre 2026. Nessuna migrazione applicata, nessuna generazione attivata.
Questo documento definisce il contratto per la successiva implementazione.

## Decisioni di prodotto

- Due riserve indipendenti per utente/progetto: 100 domande quiz e 100 flashcard disponibili.
- Primo riempimento al passaggio in Study Mode, dopo conferma delle preferenze.
- Refill quando gli elementi disponibili sono **30 o meno**, fino a 100; non aggiungere sempre 100.
- Solo topic con fonti idonee appartenenti a moduli approvati per lo studio.
- Quiz: difficoltà easy/medium/hard, stile exam/reasoning/balanced e lingua esplicita.
- Flashcard: lingua, senza applicare difficoltà o stile dei quiz. Manteniamo il comportamento didattico attuale.
- La lingua viene ereditata dalle impostazioni dell'attività/progetto e salvata esplicitamente; non viene dedotta dalla lingua dell'interfaccia.
- Le preferenze sono del progetto, non del singolo modulo. Ai successivi ingressi il modulo mostra i valori già salvati.
- Una richiesta con impostazioni diverse usa una riserva compatibile se esiste, ma non cambia automaticamente le preferenze di preparazione.
- Il materiale anticipato non compare in Previous quizzes/Previous flashcards e non conta come attività svolta.
- Le domande consumate non vengono nuovamente servite dalla riserva; restano normalmente accessibili nella cronologia del quiz.
- La prima disponibilità di 30 elementi viene notificata separatamente per quiz e flashcard. Non promette copertura di una categoria specifica.

## Punti di integrazione verificati

- `main.py`: `begin_project_study`, route progetto e modulo; approvazione del modulo e commit già presenti.
- `main.py`: `generate_quiz` e `generate_flashcards` generano e salvano direttamente il materiale richiesto.
- `topic_generation_coverage.py`: pianificazione per topic, stile balanced, recupero degli slot e copertura storica.
- La copertura attuale legge quiz_questions/quizzes e flashcards: non conosce il materiale anticipato.
- Le flashcard salvano question/answer/topic/topic_id; i riferimenti alle fonti devono essere conservati anche oltre la validazione.
- Frontend: `components/StudyModeGate.tsx` e tutti gli altri punti che invocano begin_study devono usare la stessa conferma delle preferenze.

## Schema dati logico PostgreSQL

I nomi seguenti sono proposti. La migrazione eseguibile verrà preparata dopo verifica dei tipi reali delle PK, delle policy RLS e dei percorsi di cancellazione. UUID per le nuove identità; timestamptz per tutti gli orari.

### study_material_preferences

Una riga per `(user_id, project_id)` univoco. Campi: id, user_id, project_id, quiz_difficulty, quiz_style, quiz_language, flashcard_language, revision, created_at, updated_at.
CHECK sugli enum. revision cresce solo quando cambiano le preferenze. FK al progetto con cancellazione a cascata; autorizzazione verifica il proprietario reale del progetto.

### study_inventory_pools

Campi: id, user_id, project_id, activity (`quiz`/`flashcards`), language, difficulty, style, compatibility_version, auto_refill_enabled, target_count=100, low_watermark=30, readiness_notified_at, created_at, updated_at.

- Quiz: difficulty e style obbligatori. Flashcard: entrambi NULL, imposto da CHECK.
- Indice univoco parziale quiz su user/project/language/difficulty/style/compatibility_version; indice separato flashcard su user/project/language/compatibility_version. Evita il problema di unicità dei NULL.
- Una sola riserva attiva per attività/progetto; le altre conservano il materiale compatibile ma non si riempiono da sole.
- compatibility_version descrive il contratto di generazione/validazione, non cambia a ogni deploy.
- I contatori disponibili sono derivati dagli item, mai fonte autonoma di verità.

### study_inventory_items

Campi: id, pool_id, project_id, topic_id, module_id, state (`available`, `reserved`, `consumed`, `invalidated`), actual_style (exam/reasoning solo quiz), payload_schema_version, payload jsonb, content_fingerprint, source_revision, generator_version, validator_version, job_id, reservation_request_id, reserved_until, created_at, consumed_at, invalidation_reason.

- Quiz payload: domanda, opzioni ordinate, indice corretto, spiegazione completa, evidenze e ragionamento richiesti dallo stile, attribuzione topic e citazioni per la visualizzazione.
- Flashcard payload: domanda, risposta, attribuzione topic e citazioni. Nessun campo di valutazione dello studente.
- Un item diventa available solo dopo normalizzazione, riparazioni e controlli di qualità; il percorso veloce non rimanda queste operazioni al consumo.
- Indice di prelievo `(pool_id, state, topic_id, actual_style, created_at)`; indice sulle prenotazioni scadute.
- Fingerprint univoco per pool come difesa contro replay identici; confronto dei contenuti anche con storico e altri pool compatibili per evitare ripetizioni. Non promette deduplicazione semantica perfetta.
- Collegamento al record finale tramite `inventory_item_id` nullable e UNIQUE aggiunto separatamente a quiz_questions e flashcards. Dati vecchi invariati.

### study_inventory_item_sources

Chiave `(item_id, chunk_id)`; campi document_id, source_revision/hash, page, quote, evidence_role. Il tipo chunk_id deve seguire chunks.id.
La relazione conserva le fonti effettive, senza ricostruirle dal solo titolo del topic. Prima del consumo si ricontrollano accessibilità e revisione.
La rimozione/cambio di fonti invalida gli item disponibili; non modifica retroattivamente le attività già svolte.

### study_inventory_topic_progress

Chiave `(pool_id, topic_id)`. Campi produced_count, pending_slots, last_served_at, tie_break_order, consecutive_failures, retry_after.
Pianificazione con priorità a `produced_count + pending_slots` più basso, ordine di spareggio persistente. Incremento produced_count solo su item validato, mai su tentativo fallito; decremento pending_slots quando uno slot termina.
Il conteggio non viene reincrementato quando un item viene consumato. Inizializzazione dallo storico compatibile una sola volta; i nuovi elementi generati su richiesta aggiornano lo stesso registro.
Questo separa equità della produzione da statistiche di apprendimento e impedisce di contare due volte la riserva dopo il consumo.

### study_generation_jobs e study_generation_job_slots

Job: id, pool_id, kind (`initial`, `refill`, `on_demand`), request_id nullable, priority, status (`queued`, `running`, `retry_wait`, `completed`, `failed`, `cancelled`), attempts, run_after, lease_owner, lease_until, fencing_token, preferences_revision, created_at, updated_at, error_code, usage/cost metadata.
Slot: id, job_id, topic_id, actual_style, state, item_id, attempt_count. Identità dello slot stabile nei retry.

- Indice univoco parziale: un solo job initial/refill attivo per pool (queued/running/retry_wait).
- Unicità item per slot; token di fencing impedisce a un worker con lease scaduta di salvare risultati dopo la riassegnazione.
- Il worker ricalcola il fabbisogno sotto lock prima di ogni piccolo lotto; include gli slot già in lavorazione per non superare il target per concorrenza.
- Job su richiesta hanno priorità. Non si può interrompere una chiamata AI già partita, ma non si avviano altri lotti background davanti a richieste in attesa.
- Limite globale e per progetto della concorrenza, backoff con jitter, tentativi e budget operativi finiti. Nessun ciclo infinito per topic troppo poveri.

### study_material_requests

Campi: id, user_id, project_id, activity, idempotency_key, request_hash, scope_snapshot, pool_id, requested_count, status (`pending`, `running`, `completed`, `failed`), result_reference, error_code, lease_until, created_at, updated_at.
UNIQUE(user_id, project_id, activity, idempotency_key). Stessa chiave con payload diverso viene rifiutata. scope_snapshot contiene categorie/topic id risolti, lingua, difficoltà e stile effettivi.
Serve a recuperare lo stesso risultato dopo timeout/doppio clic, senza creare due quiz né consumare due volte gli item.

### study_material_notifications

Campi: id, user_id, project_id, pool_id, event_type, event_key UNIQUE, created_at, read_at.
Evento prime 30 persistente e deduplicato per pool; un refill ordinario non invia nuovamente la notifica iniziale. Il cambio di lingua/profilo mostra lo stato del nuovo pool.

### Sicurezza e integrità

Tabelle interne scritte solo dal backend/worker; RLS abilitata e nessun accesso client diretto ai payload delle risposte. API di stato restituisce soltanto conteggi e stato, dopo controllo proprietà.
Vincoli/FK composti o controlli transazionali impediscono riferimenti tra pool, progetto, topic e fonti di progetti diversi. Cancellazione progetto in cascata, worker obsoleti fermati dal controllo dello scope. Migrazione e policy devono essere provate su un DB di test.

## Flusso completo

### 1. Entrata in Study Mode

1. UI mostra difficoltà e stile, con preferenze esistenti precompilate; salva anche le lingue effettive.
2. Server autentica, controlla proprietà e stato del modulo come oggi.
3. Nella stessa transazione approva il modulo, salva preferenze, crea/riattiva i due pool ed accoda job persistenti idempotenti.
4. Commit e risposta immediata: «Stiamo preparando il materiale di studio in background». Non attende il modello.
5. Se non ci sono topic idonei non avvia generazioni inutili; Study Mode mantiene i suoi controlli attuali.

### 2. Preparazione

Worker separato, non una semplice FastAPI BackgroundTask: legge la coda PostgreSQL con claim atomico e lease, sopravvive ai riavvii Render.
Lotti iniziali proposti di 10 item (configurabili dopo misure), alternando equamente quiz e flashcard. Nessuna singola chiamata da 100 obbligatoria.
Ogni lotto usa il servizio di generazione comune e le stesse validazioni del percorso su richiesta. Salva gli item approvati; scarti restano nei log e non nella riserva.
Al raggiungimento di 30 disponibili crea l'evento nella stessa transazione. Se lo studente li ha già consumati prima della soglia, non annuncia falsamente che 30 sono disponibili.
Continua fino a 100 disponibili, ricalcolando il fabbisogno. Non forza 10 domande ripetitive da un singolo topic povero per raggiungere il numero.

### 3. Richiesta quiz o flashcard

1. Risolve e autorizza scope e fonti con le regole attuali; salta solo i topic non idonei come già concordato.
2. Crea/recupera la richiesta idempotente. Pianifica gli slot tra i topic selezionati; per balanced mantiene la quota exam/reasoning dell'attuale pianificatore, anche se la riserva è sbilanciata.
3. Sotto transazione breve prenota item compatibili usando `FOR UPDATE SKIP LOCKED`; marca reserved e associa la richiesta. Nessun lock DB durante chiamate AI.
4. Genera solo gli slot mancanti con priorità on_demand. Prima di ogni lotto ricontrolla se il background ha già prodotto item utili. I lotti già in corso possono terminare nella riserva, ma non vengono assegnati due volte.
5. Al completamento salva quiz e tutte le domande, oppure tutte le flashcard, e marca gli item consumed nella stessa transazione. Gli elementi generati al momento seguono lo stesso tracciamento di provenienza.
6. Se non raggiunge il numero richiesto, nessuna attività parziale viene pubblicata: rilascia prenotazioni valide e conserva il nuovo materiale validato in riserva. Restano i controlli di qualità attuali.
7. Dopo il consumo, se available <=30, crea un unico refill fino a 100. Le prenotazioni riducono la disponibilità, ma per il target si considerano anche gli item prenotati che potrebbero tornare: al loro consumo si ricalcola nuovamente.

Esempio: 30 domande richieste su una categoria, solo 8 compatibili pronte → prenota 8, genera 22. Non usa domande di altre categorie e non aspetta il completamento delle 100 globali.

### 4. Distribuzione e refill

40 topic, 100 item validati: due cicli completi e 20 topic al terzo. Il prossimo lotto prosegue dai 20 rimasti, senza ripartire dal topic 1.
Il refill riporta a 100 **disponibili**, non a 100 generati storicamente. La rotazione tiene conto anche della generazione su richiesta e degli slot pendenti.
Topic ripetutamente falliti vanno in cooldown, non vengono esclusi per sempre. Se non c'è materiale sufficiente il job termina con stato diagnostico di riserva incompleta, senza abbassare i criteri qualitativi.
Un nuovo modulo approvato aggiunge topic alla rotazione senza invalidare le fonti vecchie. Se la riserva è già piena, non crea altre 100 domande: i topic nuovi vengono coperti dal successivo refill o su richiesta.

### 5. Cambio preferenze e recupero errori

- Cambio difficoltà/stile: disattiva refill del vecchio pool quiz, attiva quello compatibile nuovo. Flashcard invariate se la lingua non cambia.
- Conserva vecchi item compatibili per un eventuale ritorno alle vecchie preferenze. Retention/limite dei pool inattivi da configurare per evitare crescita senza limite.
- Ferma vecchi job tra i lotti. Risultati già in volo restano nel loro pool, senza notifica riferita al profilo nuovo.
- Richieste già avviate completano con il proprio snapshot, senza cambiare impostazioni a metà.
- Lease scadute recuperate dal worker; prenotazioni rilasciate solo dopo verifica che la richiesta non sia ancora attiva, mai con un semplice timer isolato.
- Fonti eliminate/modificate: invalidazione e controllo finale prima del commit; quiz già salvati non riscritti.
- Provider indisponibile: retry limitati; materiale già pronto continua a essere utilizzabile. Il worker non blocca l'ingresso in Study Mode.

## API e UI da realizzare

- Estendere begin_study con preferenze opzionali per compatibilità con client vecchi. Senza preferenze esplicitamente confermate: nessuna nuova pregenerazione automatica; UI aggiornata le richiede.
- GET/PUT `/projects/{id}/study-material-preferences`.
- GET `/projects/{id}/study-inventory`: stato dei due pool, available, preparing, target, eventuale errore recuperabile; nessun payload domanda.
- GET/PATCH notifiche per lettura e conferma; polling leggero solo durante preparazione (riuso meccanismo esistente se disponibile).
- generate_quiz/generate_flashcards accettano idempotency key e usano il percorso comune. Per richieste lunghe prevedere risposta 202 con request_id e polling risultato, mantenendo compatibilità con il contratto sincrono esistente durante rollout.
- Messaggio IT: «Le prime 30 domande sono disponibili. Puoi avviare un quiz; per categorie specifiche potrebbe servire preparare altre domande.» EN: “Your first 30 questions are ready. You can start a quiz; specific categories may need additional questions.” Equivalente separato per flashcard.

## Interventi e ordine di rilascio

1. Migrazione additiva, vincoli e RLS; feature flag spento. Nessun backfill a pagamento per progetti esistenti.
2. Estrarre da main.py servizi condivisi di generazione/validazione, distinti per quiz e flashcard, separati dal salvataggio delle attività. Nessun allentamento dei controlli, nessuna uniformazione degli stili.
3. Repository inventory e richieste idempotenti; test transazionali su PostgreSQL.
4. Worker persistente Render, limiti di concorrenza, recovery e monitoraggio costi.
5. Form preferenze, stato preparazione e notifiche IT/EN; tutti gli ingressi in Study Mode allineati.
6. Integrazione consumo misto riserva/on-demand e aggiornamento copertura senza doppio conteggio.
7. Pilot su progetto di test, poi beta tramite flag. Progetti già in Study Mode attivabili dalla conferma preferenze, senza obbligare a sbloccare/ribloccare moduli.

## Verifiche necessarie prima del beta

- 40 topic/100 elementi e refill; 150 topic/100 elementi senza esclusione perpetua degli ultimi 50.
- Quiz e flashcard indipendenti; cambio stile quiz non rigenera flashcard; balanced mantiene le quote.
- Soglie 31/30/29; due consumer e due worker concorrenti; nessun doppio consumo/refill.
- Doppio clic e retry dopo timeout restituiscono lo stesso risultato.
- Crash dopo chiamata AI/prima salvataggio, dopo salvataggio/prima risposta, lease scaduta e worker obsoleto.
- Categoria con 8 elementi su 30 richiesti mentre background lavora; controllare numero di chiamate e scope.
- Qualità insufficiente: nessuna attività parziale salvata e nessuna perdita degli item prenotati.
- Eliminazione fonti/progetto, nuovo modulo, cambio preferenze durante generazione; isolamento tra utenti.
- Materiale anticipato assente da cronologia, risultati e statistiche di apprendimento; compare solo dopo richiesta completata.
- Misurare latenza cache completa/parziale/vuota, costo per elemento approvato, scarti, spreco dei pool inattivi e carico concorrente.

## Limiti espliciti

100 quiz + 100 flashcard sono un anticipo di costo reale, non un risparmio garantito: gli elementi mai usati restano uno spreco. La notifica delle prime 30 non garantisce generazione istantanea per qualsiasi selezione. I tempi e i costi vanno misurati nel pilot; nessuna stima economica è stata inventata in questa progettazione.
