# P7 experiment evaluating national parties with early stopping

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
import time
from types import SimpleNamespace


SRC_DIR = Path(__file__).resolve().parent
MODULES_DIR = SRC_DIR.parent
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

from genetic_algorithms.genetic_algorithm_early_stop import genetic_election
from genetic_algorithms.genetic_algorithm_plots import create_convergence_plots


# Use the P7 scale as the genetic algorithm bounds
MIN_SCORE = 0
MAX_SCORE = 10


GENETIC_CONFIGURATION = {
    "runs": 3,
    "generations": 150,
    "pop_size": 50,
    "mutation_prob": 0.1,
    "k": None,  # default: number of candidates - 1
    "selection_method": "rank",  # rank or roulette
    "a": 0,
    "b": 10,
    "seed": 20260731,
}


PROJECT_ROOT = SRC_DIR.parent
DATA_CSV = (
    PROJECT_ROOT
    / "general_election_data_2023"
    / "3411_csv"
    / "3411_num.csv"
)
OUTPUT_DIR = SRC_DIR / "results_3"

PARTIES = {
    "PSOE": "PROBPARTIDOS_1",
    "PP": "PROBPARTIDOS_2",
    "VOX": "PROBPARTIDOS_3",
    "Podemos": "PROBPARTIDOS_4",
    "IU": "PROBPARTIDOS_5",
    "Movimiento Sumar": "PROBPARTIDOS_6",
    "Más País": "PROBPARTIDOS_7",
    "En Comú Podem": "PROBPARTIDOS_8",
    "ERC": "PROBPARTIDOS_9",
    "JxCat": "PROBPARTIDOS_10",
    "CUP": "PROBPARTIDOS_11",
    "PdeCat": "PROBPARTIDOS_12",
    "EAJ-PNV": "PROBPARTIDOS_13",
    "EH Bildu": "PROBPARTIDOS_14",
    "BNG": "PROBPARTIDOS_15",
    "En Común - Unidas Podemos": "PROBPARTIDOS_16",
    "CCa": "PROBPARTIDOS_17",
    "NC": "PROBPARTIDOS_18",
    "Compromís": "PROBPARTIDOS_19",
    "UPN": "PROBPARTIDOS_20",
    "FAC": "PROBPARTIDOS_21",
    "PRC": "PROBPARTIDOS_22",
    "Teruel Existe": "PROBPARTIDOS_23",
}

# National parties
NATIONAL_PARTIES = ["PSOE", "PP", "VOX", "Podemos", "IU", "Movimiento Sumar", "Más País"]

_NATIONAL_PARTIES_SET = set(NATIONAL_PARTIES)
REGIONAL_PARTIES = [p for p in PARTIES if p not in _NATIONAL_PARTIES_SET]


TARGET_PARTIES = NATIONAL_PARTIES
PARTY_DIRECTORY_NAMES = {
    "Movimiento Sumar": "sumar_movement",
    "Más País": "more_country",
    "En Comú Podem": "en_comu_podem",
    "En Común - Unidas Podemos": "en_comun_unidas_podemos",
    "Compromís": "compromis",
}

NO_RESPONSE_VALUE = ""
ZERO_SCORE_VALUES = {"98", "99"}


def participant_ranking(row: dict[str, str]) -> list[list[str]]:
    # Convert survey ratings into a ranking by levels
    by_score: dict[int, list[str]] = {
        score: [] for score in range(MAX_SCORE, MIN_SCORE - 1, -1)
    }
    has_response = False
    for party, variable in PARTIES.items():
        value = row[variable].strip()
        if value == NO_RESPONSE_VALUE:
            continue
        if value in ZERO_SCORE_VALUES:
            score = 0
        else:
            score = int(value)
            if not MIN_SCORE <= score <= MAX_SCORE:
                raise ValueError(f"Unexpected value in {variable}: {value!r}")
        by_score[score].append(party)
        has_response = True

    if not has_response:
        return []

    return [by_score[p] for p in range(MAX_SCORE, MIN_SCORE - 1, -1)]


def reduce_to_national_parties(ranking: list[list[str]]) -> list[list[str]]:
    # Remove regional parties and compact the ranking
    reduced = []
    for level in ranking:
        national_level = [p for p in level if p in _NATIONAL_PARTIES_SET]
        if national_level:
            reduced.append(national_level)
    return reduced


def load_rankings(csv_path: Path = DATA_CSV):
    # Load and group participant rankings
    participants = []
    counts = Counter()

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        for row in reader:
            ranking = reduce_to_national_parties(participant_ranking(row))
            participants.append({"record": row["REGISTRO"], "questionnaire": row["CUES"], "ranking": ranking,})
            if ranking:
                key = tuple(tuple(level) for level in ranking)
                counts[key] += 1

    profile = [
        (frequency, [list(level) for level in ranking])
        for ranking, frequency in counts.most_common()
    ]
    return participants, profile


def save_rankings(participants, output_path: Path):
    # Save individual rankings to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        fields = ["record", "questionnaire", "num_parties", "num_levels", "ranking"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for participant in participants:
            ranking = participant["ranking"]
            writer.writerow({"record": participant["record"], "questionnaire": participant["questionnaire"], "num_parties": sum(map(len, ranking)), "num_levels": len(ranking), "ranking": json.dumps(ranking, ensure_ascii=False),})


def run_genetic_algorithm(profile, party, args, run, party_idx):
    # Run the genetic algorithm for a party
    seed = args.seed + party_idx * 100_000 + run - 1
    random.seed(seed)
    start_time = time.perf_counter()
    score, fitness, result, history = genetic_election(ranking=profile, cand=party, generations=args.generations, mutation_prob=args.mutation_prob, pop_size=args.pop_size, k=args.k, a=args.a, b=args.b, return_history=True, selection_method=args.selection_method,)
    duration = time.perf_counter() - start_time
    winner, survivors, candidate_alive, rounds, last_score, winning_round = result

    party_name = PARTY_DIRECTORY_NAMES.get(
        party,
        party.casefold().replace(" ", "_").replace("/", "_").replace("-", "_"),
    )
    directory = (
        args.output_dir
        / "plots"
        / party_name
        / f"run_{run:02d}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    plots = create_convergence_plots(history, directory)
    (directory / "history.csv").write_text("generation,best_fitness,generation_best_fitness,average_fitness\n" + "\n".join(f"{h['generation']},{h['best_fitness']},{h['generation_best_fitness']},{h['average_fitness']}" for h in history) + "\n", encoding="utf-8",)
    return {"run": run, "seed": seed, "party": party, "winning_solution_exists": winner == party, "winner": winner, "fitness": fitness, "candidate_alive": candidate_alive, "rounds_survived": rounds, "winning_round": winning_round, "survivors": json.dumps(survivors, ensure_ascii=False), "last_score": json.dumps(last_score, ensure_ascii=False), "score": json.dumps(score, ensure_ascii=False), "time_seconds": duration, "best_fitness_plot": str(plots["best_fitness_so_far"]), "average_fitness_plot": str(plots["average_fitness_by_generation"]),}


def save_results(results, output_path):
    # Save run results to CSV
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def calculate_aggregate_statistics(results):
    # Summarize runs by party
    summaries = []

    for party in dict.fromkeys(result["party"] for result in results):
        runs = [
            result for result in results
            if result["party"] == party
        ]
        successes = sum(result["winning_solution_exists"] for result in runs)
        fitness = [result["fitness"] for result in runs]
        rounds = [result["rounds_survived"] for result in runs]
        times = [result["time_seconds"] for result in runs]

        summaries.append({"party": party, "runs": len(runs), "winning_solutions": successes, "any_winning_solution_exists": successes > 0, "success_percentage": 100.0 * successes / len(runs), "mean_fitness": mean(fitness), "median_fitness": median(fitness), "maximum_fitness": max(fitness), "mean_rounds": mean(rounds), "median_rounds": median(rounds), "mean_time_seconds": mean(times), "median_time_seconds": median(times), "total_time_seconds": sum(times),})

    return summaries


def display_aggregate_statistics(summaries):
    # Display aggregate statistics
    print("\n" + "=" * 72)
    print("AGGREGATE STATISTICS BY PARTY")
    print("=" * 72)
    for summary in summaries:
        print(f"\nParty: {summary['party']}")
        print(f"  Winning solutions: {summary['winning_solutions']}/" f"{summary['runs']} " f"({summary['success_percentage']:.1f} %)")
        print("  Any winning solution exists: " f"{'yes' if summary['any_winning_solution_exists'] else 'no'}")
        print(f"  Fitness: mean={summary['mean_fitness']:.3f}, " f"median={summary['median_fitness']:.3f}, " f"maximum={summary['maximum_fitness']:.3f}")
        print(f"  Rounds survived: mean={summary['mean_rounds']:.2f}, " f"median={summary['median_rounds']:.2f}")
        print(f"  Time: mean={summary['mean_time_seconds']:.2f} s, " f"median={summary['median_time_seconds']:.2f} s, " f"total={summary['total_time_seconds']:.2f} s")


def main():
    # Run the complete experiment
    args = SimpleNamespace(
        parties=TARGET_PARTIES,
        runs=GENETIC_CONFIGURATION["runs"],
        generations=GENETIC_CONFIGURATION["generations"],
        pop_size=GENETIC_CONFIGURATION["pop_size"],
        mutation_prob=GENETIC_CONFIGURATION["mutation_prob"],
        k=GENETIC_CONFIGURATION["k"],
        selection_method=GENETIC_CONFIGURATION["selection_method"],
        seed=GENETIC_CONFIGURATION["seed"],
        a=GENETIC_CONFIGURATION["a"],
        b=GENETIC_CONFIGURATION["b"],
        data_csv=DATA_CSV,
        output_dir=OUTPUT_DIR,
        rankings_only=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    participants, profile = load_rankings(args.data_csv)
    rankings_path = args.output_dir / "question_7_rankings.csv"
    save_rankings(participants, rankings_path)
    with_response = sum(bool(p["ranking"]) for p in participants)
    print(f"Rankings saved to {rankings_path} " f"({with_response}/{len(participants)} participants with at least one valid response after restricting to national parties).")

    if args.rankings_only:
        return

    results = []
    for party_idx, party in enumerate(args.parties):
        print(f"\nTarget party: {party}")
        for run in range(1, args.runs + 1):
            result = run_genetic_algorithm(profile=profile, party=party, args=args, run=run, party_idx=party_idx,)
            results.append(result)
            print(f"Run {run}/{args.runs}: " f"winning solution=" f"{'yes' if result['winning_solution_exists'] else 'no'}, " f"winner={result['winner']}, " f"fitness={result['fitness']:.3f}")

    results_path = args.output_dir / "run_results.csv"
    save_results(results, results_path)
    print(f"Results saved to {results_path}")

    summaries = calculate_aggregate_statistics(results)
    summary_path = args.output_dir / "results_aggregated_by_party.csv"
    save_results(summaries, summary_path)
    display_aggregate_statistics(summaries)
    print(f"\nAggregate statistics saved to {summary_path}")


if __name__ == "__main__":
    main()
