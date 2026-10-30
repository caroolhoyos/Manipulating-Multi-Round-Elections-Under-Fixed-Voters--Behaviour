# P8 experiment with dense rankings for all parties and values of k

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

from genetic_algorithms.genetic_algorithm import genetic_election
from genetic_algorithms.genetic_algorithm_plots import create_convergence_plots



GENETIC_CONFIGURATION = {
    "runs": 3,
    "generations": 150,
    "pop_size": 50,
    "mutation_prob": 0.10,
    "minimum_k": 1,
    "maximum_k": 4,
    "selection_method": "rank",  # rank or roulette
    "a": 0,
    "b": 4,
    "seed": 20260731,
}

PROJECT_ROOT = SRC_DIR.parent
DATA_CSV = (
    PROJECT_ROOT
    / "andalusia_election_data_2026"
    / "MD3558"
    / "3558_num.csv"
)
OUTPUT_DIR = SRC_DIR / "results_1"

# Map each P8 leader to their political party
PARTIES = {
    "PP": "LIDERES_1: Juan Manuel Moreno",
    "PSOE": "LIDERES_2: María Jesús Montero",
    "VOX": "LIDERES_3: Manuel Gavira",
    "Por Andalucía": "LIDERES_4: Antonio Maíllo",
    "Adelante Andalucía": "LIDERES_5: José Ignacio García",
}

# Every available party is a target
TARGET_PARTIES = list(PARTIES)
PARTY_DIRECTORY_NAMES = {
    "Por Andalucía": "for_andalusia",
    "Adelante Andalucía": "forward_andalusia",
}

# Treat codes 97, 98, and 99 as a score of 0
NO_RESPONSE_VALUE = ""
ZERO_SCORE_VALUES = {"97", "98", "99"}
MIN_SCORE = 0
MAX_SCORE = 10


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

    return [
        by_score[p]
        for p in range(MAX_SCORE, MIN_SCORE - 1, -1)
        if by_score[p]
    ]


def load_rankings(csv_path: Path = DATA_CSV):
    # Load and group participant rankings
    participants = []
    counts = Counter()

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        for row in reader:
            ranking = participant_ranking(row)
            participants.append( { "record": row["REGISTRO: Número de registro"], "questionnaire": row["CUES: Cuestionario"], "ranking": ranking, } )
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
            writer.writerow( { "record": participant["record"], "questionnaire": participant["questionnaire"], "num_parties": sum(map(len, ranking)), "num_levels": len(ranking), "ranking": json.dumps(ranking, ensure_ascii=False), } )


def run_genetic_algorithm(profile, party, k, args, run, party_idx):
    # Run the genetic algorithm for a party
    seed = args.seed + k * 1_000_000 + party_idx * 100_000 + run - 1
    random.seed(seed)
    start_time = time.perf_counter()
    score, fitness, result, history = genetic_election( ranking=profile, cand=party, generations=args.generations, mutation_prob=args.mutation_prob, pop_size=args.pop_size, k=k, a=args.a, b=args.b, return_history=True, selection_method=args.selection_method, )
    duration = time.perf_counter() - start_time
    winner, survivors, candidate_alive, rounds, last_score = result

    party_name = PARTY_DIRECTORY_NAMES.get(
        party,
        party.casefold().replace(" ", "_").replace("/", "_").replace("-", "_"),
    )
    directory = (
        args.output_dir
        / "plots"
        / f"k_{k}"
        / party_name
        / f"run_{run:02d}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    plots = create_convergence_plots(history, directory)
    (directory / "history.csv").write_text( "generation,best_fitness,generation_best_fitness,average_fitness\n" + "\n".join( f"{h['generation']},{h['best_fitness']},{h['generation_best_fitness']},{h['average_fitness']}" for h in history ) + "\n", encoding="utf-8", )
    return {
        "k": k,
        "run": run,
        "seed": seed,
        "party": party,
        "winning_solution_exists": winner == party,
        "winner": winner,
        "fitness": fitness,
        "candidate_alive": candidate_alive,
        "rounds_survived": rounds,
        "survivors": json.dumps(survivors, ensure_ascii=False),
        "last_score": json.dumps(last_score, ensure_ascii=False),
        "score": json.dumps(score, ensure_ascii=False),
        "time_seconds": duration,
        "best_fitness_plot": str(plots["best_fitness_so_far"]),
        "average_fitness_plot": str(plots["average_fitness_by_generation"]),
    }


def save_results(results, output_path):
    # Save run results to CSV
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def calculate_aggregate_statistics(results):
    # Summarize runs by value of k and party
    summaries = []

    combinations = dict.fromkeys( (result["k"], result["party"]) for result in results )
    for k, party in combinations:
        runs = [
            result for result in results
            if result["k"] == k and result["party"] == party
        ]
        successes = sum( result["winning_solution_exists"] for result in runs )
        fitness = [result["fitness"] for result in runs]
        rounds = [result["rounds_survived"] for result in runs]
        times = [result["time_seconds"] for result in runs]

        summaries.append( { "k": k, "party": party, "runs": len(runs), "winning_solutions": successes, "any_winning_solution_exists": successes > 0, "success_percentage": 100.0 * successes / len(runs), "mean_fitness": mean(fitness), "median_fitness": median(fitness), "maximum_fitness": max(fitness), "mean_rounds": mean(rounds), "median_rounds": median(rounds), "mean_time_seconds": mean(times), "median_time_seconds": median(times), "total_time_seconds": sum(times), } )

    return summaries


def display_aggregate_statistics(summaries):
    # Display aggregate statistics
    print("\n" + "=" * 72)
    print("AGGREGATE STATISTICS BY K AND PARTY")
    print("=" * 72)
    for summary in summaries:
        print(f"\nk={summary['k']} | Party: {summary['party']}")
        print( f"  Winning solutions: {summary['winning_solutions']}/" f"{summary['runs']} " f"({summary['success_percentage']:.1f} %)" )
        print( "  Any winning solution exists: " f"{'yes' if summary['any_winning_solution_exists'] else 'no'}" )
        print( f"  Fitness: mean={summary['mean_fitness']:.3f}, " f"median={summary['median_fitness']:.3f}, " f"maximum={summary['maximum_fitness']:.3f}" )
        print( f"  Rounds survived: mean={summary['mean_rounds']:.2f}, " f"median={summary['median_rounds']:.2f}" )
        print( f"  Time: mean={summary['mean_time_seconds']:.2f} s, " f"median={summary['median_time_seconds']:.2f} s, " f"total={summary['total_time_seconds']:.2f} s" )


def escape_latex(text_value):
    # Escape LaTeX special characters
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(c, c) for c in str(text_value))


def create_results_by_k_table(summaries):
    # Generate the LaTeX results table by value of k
    rows = []
    k_previo = None
    for summary in summaries:
        if k_previo is not None and summary["k"] != k_previo:
            rows.append(r"\midrule")
            rows.append("")
        k_previo = summary["k"]

        wins = summary["any_winning_solution_exists"]
        party = escape_latex(summary["party"])
        success = f"{summary['success_percentage']:.1f}"
        fitness = f"{summary['median_fitness']:.3f}"
        if wins:
            party = rf"\textbf{{{party}}}"
            success = rf"\textbf{{{success}}}"
            fitness = rf"\textbf{{{fitness}}}"

        rows.append( f"{summary['k']} & " f"{party.ljust(27)} & " f"{success.ljust(14)} & " f"{fitness.ljust(14)} & " f"{summary['median_rounds']:.1f} & " f"{summary['median_time_seconds']:.2f} \\\\" )

    body = "\n".join(rows)
    return rf"""\begin{{longtable}}{{@{{}}c l c c c c@{{}}}}
\toprule
\textbf{{$k$}} &
\textbf{{Party}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Success\\(\%)\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\fitness\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\rounds\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\time (s)\end{{tabular}}}} \\
\midrule
\endfirsthead

\toprule
\textbf{{$k$}} &
\textbf{{Party}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Success\\(\%)\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\fitness\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\rounds\end{{tabular}}}} &
\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}Median\\time (s)\end{{tabular}}}} \\
\midrule
\endhead

{body}
\bottomrule

\caption{{Results of experiment 3.}}
\label{{tab:results_exp_3}}
\end{{longtable}}
"""


def main():
    # Run the complete experiment
    args = SimpleNamespace(
        parties=TARGET_PARTIES,
        runs=GENETIC_CONFIGURATION["runs"],
        generations=GENETIC_CONFIGURATION["generations"],
        pop_size=GENETIC_CONFIGURATION["pop_size"],
        mutation_prob=GENETIC_CONFIGURATION["mutation_prob"],
        minimum_k=GENETIC_CONFIGURATION["minimum_k"],
        maximum_k=GENETIC_CONFIGURATION["maximum_k"],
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
    rankings_path = args.output_dir / "question_8_rankings.csv"
    save_rankings(participants, rankings_path)
    with_response = sum(bool(p["ranking"]) for p in participants)
    print( f"Rankings saved to {rankings_path} " f"({with_response}/{len(participants)} participants with a valid response)." )

    if args.rankings_only:
        return

    results = []
    for k in range(args.minimum_k, args.maximum_k + 1):
        print(f"\n{'=' * 72}\nk = {k}\n{'=' * 72}")
        for party_idx, party in enumerate(args.parties):
            print(f"\nTarget party: {party}")
            for run in range(1, args.runs + 1):
                result = run_genetic_algorithm( profile, party, k, args, run, party_idx )
                results.append(result)
                print( f"Run {run}/{args.runs}: " f"winning solution=" f"{'yes' if result['winning_solution_exists'] else 'no'}, " f"winner={result['winner']}, " f"fitness={result['fitness']:.3f}" )

    results_path = args.output_dir / "run_results.csv"
    save_results(results, results_path)
    print(f"Results saved to {results_path}")

    summaries = calculate_aggregate_statistics(results)
    summary_path = args.output_dir / "results_aggregated_by_party.csv"
    save_results(summaries, summary_path)
    table_path = args.output_dir / "results_table_by_k.tex"
    table_path.write_text( create_results_by_k_table(summaries), encoding="utf-8" )
    display_aggregate_statistics(summaries)
    print(f"\nAggregate statistics saved to {summary_path}")
    print(f"LaTeX table by k saved to {table_path}")


if __name__ == "__main__":
    main()
