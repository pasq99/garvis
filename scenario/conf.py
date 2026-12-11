scn = {
    # --- DIMENSIONI DELLO SPAZIO AEREO ---
    "area_size": 100,                  # Espansa a 100x100 NM come richiesto per evitare debordamenti
    
    # --- PRESTAZIONI DEI VELIVOLI (JET COMMERCIALI) ---
    "speed_min": 600,                 # Innalzata a 600 km/h (velocità minima realistica di crociera)
    "speed_max": 850,                 # Innalzata a 850 km/h (velocità massima realistica di crociera)
    "max_turn_angle_deg": 90,         # Massimo cambio di prua totale accumulabile da una manovra
    
    # --- VINCOLI DI SEPARAZIONE NEL PIANO ---
    "separation_min": 2.5,            # Separazione orizzontale minima in NM
    
    # --- CONFIGURAZIONE SIMULAZIONE E AMBIENTE ---
    "sampling_interval": 5,           # Passo temporale dt sceso a 5s per curve Dubins fluide
    "t_max_sim": 1200,                # AGGIUNTO: Durata massima scenario in secondi (20 min)
    
    # --- PARAMETRI MANOVRE DINAMICHE ---
    "maneuver_duration_default": 90.0, # Durata base di una manovra se non mutata
    "maneuver_duration_min": 30.0,     # Durata minima di una correzione (30s)
    "maneuver_duration_max": 180.0,  
    "min_maneuver_spacing": 30.0,     # Spacing minimo tra due manovre (1 minuto)
    "max_speed_step_kmh": 60.0,       # Massima variazione istantanea tra waypoint
    "speed_change_weight": 0.15,      # Solo metrica diagnostica/XAI, non fitness
    "final_speed_weight": 0.10,       # Solo metrica diagnostica/XAI, non fitness

    # --- PARAMETRI DELL'ALGORITMO GENETICO ---
    "n_experiments": 1200,             # Dataset stratificato: 600 Collision + 600 LoS
    "first_experiment": 0,            
    "pop_size": 100,                   # L'archivio cumulativo resta limitato a 100
    "n_generations": 250,              # Numero di generazioni evolutive
    "pareto_snapshot_generations": [50, 100, 150, 200, 250],
    "n_segments": 2,                  # Un gene in piu' consente famiglie di percorsi realmente differenti
    "target_error_tolerance_nm": 1.0, # Errore orizzontale massimo per raggiungere il target
    "pareto_archive_size": 100,       # Capacita' dell'archivio Pareto canonico
    # La sola crowding distance di NSGA-II separa le fitness, non le traiettorie:
    # con obiettivi quasi uguali puo' quindi conservare molte copie geometriche.
    "crossover_probability": 0.75,
    "mutation_probability": 0.65,
    "mutation_gene_probability": 0.55, # Ogni gene puo' mutare, non uno solo per cromosoma
    "mutation_reset_probability": 0.15, # Saltuariamente rigenera un gene per uscire dalla nicchia locale
    "mutation_sigma_time_sec": 45.0,
    "mutation_sigma_heading_deg": 18.0,
    "mutation_sigma_speed_kmh": 45.0,
    "diversity_geometry_nm": 0.35,      # Distanza RMS minima tra percorsi sopravvissuti
    "diversity_samples": 13,
    "random_immigrant_fraction": 0.10, # Nuovo materiale genetico a ogni generazione

    # --- POPOLAZIONE INIZIALE ---
    "initial_population_seeder": "random",
    
    # --- CALCOLO PARALLELO ---
    "n_worker": 16,                 # Profilo veloce; usare --workers 8 se serve limitare la CPU
    
    # --- FILE E CONVERSIONI ---
    "KMH_TO_NM_MIN": 0.539957 / 60,   
    "input_scenarios_file": "data/traiettorie_aerei.csv" 
}
