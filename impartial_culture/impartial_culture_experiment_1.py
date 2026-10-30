from collections import Counter
import csv
import json
import math
from pathlib import Path
from random import Random
import random
from statistics import median
import time
import sys
from types import SimpleNamespace


SRC_DIR = Path(__file__).resolve().parent
MODULES_DIR = SRC_DIR.parent
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))
from genetic_algorithms.genetic_algorithm import genetic_election
from genetic_algorithms.genetic_algorithm_plots import create_convergence_plots
from impartial_culture_heatmap import create_latex_heatmap

# General configuration

CANDIDATES = list("ABCDEFGHIJ")
NUM_INSTANCES = 20
VOTERS_PER_INSTANCE = 2000
RUNS_PER_CASE = 3
SEED_BASE = 20260726


GENETIC_CONFIGURATION = {
    "name": "reduced",
    "generations": 150,
    "mutation_prob": 0.10,
    "pop_size": 50,
    "k": None,  # default: number of candidates - 1
}

FIXED_PARAMETERS = {
    "a": 0,
    "b": 10,
}

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "impartial_culture_experiment"
)



def generate_ic_ranking(candidates, num_voters, seed):
    # Generate random strict rankings and group duplicates
    rng = Random(seed)
    counts = Counter()

    for _ in range(num_voters):
        order = tuple(rng.sample(candidates, len(candidates)))
        counts[order] += 1

    return [(votes, [[candidate] for candidate in order]) for order, votes in counts.most_common()]


def position_matrix(ranking, candidates):
    # Count each candidate's votes at every position
    matrix = {
        candidate: [0 for _ in range(len(candidates))]
        for candidate in candidates
    }

    for votes, preferences in ranking:
        for position, level in enumerate(preferences):
            for candidate in level:
                matrix[candidate][position] += votes

    total = sum(sum(frequencies) for frequencies in matrix.values())
    if total == 0:
        raise ValueError("The instance contains no voters.")

    return matrix


def calculate_position_statistics(matrix, candidates, num_voters):
    # Calculate mean position and standardized deviation under IC
    m = len(candidates)
    ic_expectation = (m + 1) / 2
    ic_standard_deviation = math.sqrt((m**2 - 1) / (12 * num_voters))

    statistics = {}

    for candidate in candidates:
        frequencies = matrix[candidate]
        mean_position = sum((position + 1) * frequency for position, frequency in enumerate(frequencies)) / num_voters

        statistics[candidate] = {
            "mean_position": mean_position,
            "ic_expectation": ic_expectation,
            "ic_standard_deviation": ic_standard_deviation,
            "favorable_deviation": ic_expectation - mean_position,
            "z_ic": (
                (ic_expectation - mean_position) / ic_standard_deviation
                if ic_standard_deviation > 0
                else 0.0
            ),
        }

    # Rank 1 = best mean position, rank m = worst mean position
    ordered = sorted(candidates, key=lambda c: (statistics[c]["mean_position"], candidates.index(c),),)

    for rank_value, candidate in enumerate(ordered, start=1):
        statistics[candidate]["mean_position_rank"] = rank_value

    return statistics


def select_target_candidates(statistics, candidates):
    # Select the best, neutral, and worst candidates by mean position
    if len(candidates) < 3:
        raise ValueError("At least three candidates are required.")

    best = min(candidates, key=lambda c: (statistics[c]["mean_position"], candidates.index(c),),)

    worst = max(candidates, key=lambda c: (statistics[c]["mean_position"], -candidates.index(c),),)

    neutral_candidates = [
        candidate
        for candidate in candidates
        if candidate not in {best, worst}
    ]

    neutral = min(neutral_candidates, key=lambda c: (abs(statistics[c]["mean_position"] - statistics[c]["ic_expectation"]), candidates.index(c),),)

    selection = [
        ("best", best),
        ("neutral", neutral),
        ("worst", worst),
    ]

    targets = []
    for category, candidate in selection:
        data = statistics[candidate]
        targets.append({"candidate": candidate, "category": category, "mean_position": data["mean_position"], "ic_expectation": data["ic_expectation"], "favorable_deviation": data["favorable_deviation"], "z_ic": data["z_ic"], "mean_position_rank": data["mean_position_rank"],})

    return targets



def generate_heatmap(matrix, candidates, statistics, instance_id, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / f"instance_heatmap_{instance_id:02d}"
    mean_positions = {
        candidate: statistics[candidate]["mean_position"]
        for candidate in candidates
    }

    return create_latex_heatmap(matrix=matrix, candidates=candidates, output_base=base, mean_positions=mean_positions, compile_pdf=False,)


def genetic_parameters(configuration):
    parameters = FIXED_PARAMETERS.copy()
    parameters.update({"generations": configuration["generations"], "mutation_prob": configuration["mutation_prob"], "pop_size": configuration["pop_size"], "k": configuration["k"],})
    return parameters


def run_once(ranking, target_candidate, parameters, run_seed, output_dir):
    random.seed(run_seed)
    start_time = time.perf_counter()

    best_candidate, best_fitness, result, history = genetic_election(ranking=ranking, cand=target_candidate, return_history=True, **parameters,)

    elapsed_time = time.perf_counter() - start_time
    winner, survivors, candidate_alive, rounds_survived, last_score = result

    output_dir.mkdir(parents=True, exist_ok=True)
    create_convergence_plots(history, output_dir)

    return {"score": best_candidate, "best_fitness": best_fitness, "elapsed_time": elapsed_time, "winner": winner, "candidate_alive": candidate_alive, "rounds_survived": rounds_survived, "survivors": survivors, "last_score": last_score, "success": winner == target_candidate,}


def serialize_score(score):
    return json.dumps(score, ensure_ascii=False, separators=(",", ":"),)


def run_case(ranking, instance_id, total_instances, num_voters, configuration, target, target_idx, runs, instance_seed, output_dir):
    # Run the genetic algorithm several times and summarize the case
    target_candidate = target["candidate"]
    parameters = genetic_parameters(configuration)
    results = []

    print()
    print("-" * 80, flush=True)
    print(f"Instance {instance_id}/{total_instances} | " f"target={target_candidate} | " f"category={target['category']} | " f"mean position={target['mean_position']:.4f} | " f"z_IC={target['z_ic']:.3f}", flush=True,)
    print(f"GA parameters: {parameters}", flush=True)

    for run_idx in range(runs):
        run_seed = (
            instance_seed * 1_000_000
            + target_idx * 10_000
            + run_idx
        )

        plots_dir = (
            output_dir
            / "plots"
            / f"{target['category']}_{target_candidate}"
            / f"run_{run_idx + 1:02d}"
        )
        result = run_once(ranking=ranking, target_candidate=target_candidate, parameters=parameters, run_seed=run_seed, output_dir=plots_dir,)
        results.append(result)

        print(f"  Run {run_idx + 1:02d}/{runs}: " f"winner={result['winner']} | " f"success={'yes' if result['success'] else 'no'} | " f"rounds={result['rounds_survived']} | " f"fitness={result['best_fitness']:.3f} | " f"time={result['elapsed_time']:.2f}s", flush=True,)

    successes = sum(result["success"] for result in results)
    best_result = max(results, key=lambda result: result["best_fitness"],)

    summary = {
        "instance": instance_id,
        "C": len(CANDIDATES),
        "v": num_voters,
        "distinct_rankings": len(ranking),
        "configuration": configuration["name"],
        "generations": configuration["generations"],
        "pop_size": configuration["pop_size"],
        "mutation_prob": configuration["mutation_prob"],
        "c_star": target_candidate,
        "category": target["category"],
        "mean_position_rank": target["mean_position_rank"],
        "mean_position": target["mean_position"],
        "ic_expectation": target["ic_expectation"],
        "favorable_deviation": target["favorable_deviation"],
        "z_ic": target["z_ic"],
        "runs": runs,
        "successes": successes,
        "success_percentage": 100.0 * successes / runs,
        "median_fitness": median(result["best_fitness"] for result in results),
        "median_rounds_survived": median(result["rounds_survived"] for result in results),
        "median_time": median(result["elapsed_time"] for result in results),
        "best_fitness": best_result["best_fitness"],
        "best_score": serialize_score(best_result["score"]),
    }

    details = []
    for run_idx, result in enumerate(results, start=1):
        details.append({"instance": instance_id, "configuration": configuration["name"], "c_star": target_candidate, "category": target["category"], "mean_position_rank": target["mean_position_rank"], "mean_position": target["mean_position"], "z_ic": target["z_ic"], "run": run_idx, "success": result["success"], "winner": result["winner"], "candidate_alive": result["candidate_alive"], "rounds_survived": result["rounds_survived"], "best_fitness": result["best_fitness"], "score": serialize_score(result["score"]), "elapsed_time": result["elapsed_time"],})

    print("Case summary: " f"success={summary['success_percentage']:.1f}% | " f"median fitness={summary['median_fitness']:.1f} | " f"median rounds={summary['median_rounds_survived']:.1f} | " f"median time={summary['median_time']:.2f}s", flush=True,)

    return summary, details


# Output

def save_csv(records, output_path, fields):
    with output_path.open("w", newline="", encoding="utf-8",) as file:
        writer = csv.DictWriter(file, fieldnames=fields,)
        writer.writeheader()
        writer.writerows(records)


def escape_latex(text_value):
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
    return "".join(replacements.get(character, character) for character in str(text_value))


def create_latex_table(summaries):
    rows = []
    previous_instance = None

    for summary in summaries:
        if (
            previous_instance is not None
            and summary["instance"] != previous_instance
        ):
            rows.append(r"\addlinespace")

        rows.append(f"{summary['instance']} & " f"${summary['c_star']}$ & " f"{escape_latex(summary['category'])} & " f"{summary['mean_position']:.3f} & " f"{summary['z_ic']:.2f} & " f"{summary['runs']} & " f"{summary['success_percentage']:.1f} & " f"{summary['median_fitness']:.1f} & " f"{summary['best_fitness']:.1f} & " f"{summary['median_rounds_survived']:.1f} & " f"{summary['median_time']:.2f} \\\\")

        previous_instance = summary["instance"]

    body = "\n".join(rows)

    return rf"""\begin{{longtable}}{{@{{}}c c l c c c c c c c c@{{}}}}
\caption{{Genetic algorithm results on impartial-culture instances. In each instance, the candidates with the best, a neutral, and the worst mean position are selected as targets.}}
\label{{tab:results_ic_mean_position}} \\
\toprule
\textbf{{Inst.}}
& \textbf{{$c^\star$}}
& \textbf{{Category}}
& \textbf{{Mean pos.}}
& \textbf{{$z_{{IC}}$}}
& \textbf{{Runs}}
& \textbf{{Success (\%)}}
& \textbf{{Median fitness}}
& \textbf{{Best fitness}}
& \textbf{{Median rounds}}
& \textbf{{Median time (s)}} \\
\midrule
\endfirsthead

\toprule
\textbf{{Inst.}}
& \textbf{{$c^\star$}}
& \textbf{{Category}}
& \textbf{{Mean pos.}}
& \textbf{{$z_{{IC}}$}}
& \textbf{{Runs}}
& \textbf{{Success (\%)}}
& \textbf{{Median fitness}}
& \textbf{{Best fitness}}
& \textbf{{Median rounds}}
& \textbf{{Median time (s)}} \\
\midrule
\endhead

{body}
\bottomrule
\end{{longtable}}
"""


def create_category_summary(details):
    # Summarize runs by candidate category
    categories = ["best", "neutral", "worst"]
    summary = []

    for category in categories:
        group = [
            record
            for record in details
            if record["category"] == category
        ]

        if not group:
            continue

        successes = sum(bool(record["success"]) for record in group)

        summary.append({"category": category, "runs": len(group), "successes": successes, "success_percentage": 100.0 * successes / len(group), "median_mean_position": median(record["mean_position"] for record in group), "median_ic_z_score": median(record["z_ic"] for record in group), "median_fitness": median(record["best_fitness"] for record in group), "median_rounds_survived": median(record["rounds_survived"] for record in group), "median_time": median(record["elapsed_time"] for record in group),})

    return summary


def save_results(summaries, details, positions, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "results_summary.csv"
    details_path = output_dir / "run_results.csv"
    positions_path = output_dir / "mean_positions.csv"
    categories_path = output_dir / "category_summary.csv"
    table_path = output_dir / "results_table.tex"

    summary_fields = [
        "instance",
        "C",
        "v",
        "distinct_rankings",
        "configuration",
        "generations",
        "pop_size",
        "mutation_prob",
        "c_star",
        "category",
        "mean_position_rank",
        "mean_position",
        "ic_expectation",
        "favorable_deviation",
        "z_ic",
        "runs",
        "successes",
        "success_percentage",
        "median_fitness",
        "median_rounds_survived",
        "median_time",
        "best_fitness",
        "best_score",
    ]

    detail_fields = [
        "instance",
        "configuration",
        "c_star",
        "category",
        "mean_position_rank",
        "mean_position",
        "z_ic",
        "run",
        "success",
        "winner",
        "candidate_alive",
        "rounds_survived",
        "best_fitness",
        "score",
        "elapsed_time",
    ]

    position_fields = [
        "instance",
        "instance_seed",
        "candidate",
        "mean_position",
        "mean_position_rank",
        "ic_expectation",
        "favorable_deviation",
        "z_ic",
        "target_category",
    ]

    category_summary = create_category_summary(details)
    category_fields = [
        "category",
        "runs",
        "successes",
        "success_percentage",
        "median_mean_position",
        "median_ic_z_score",
        "median_fitness",
        "median_rounds_survived",
        "median_time",
    ]

    save_csv(summaries, summary_path, summary_fields,)
    save_csv(details, details_path, detail_fields,)
    save_csv(positions, positions_path, position_fields,)
    save_csv(category_summary, categories_path, category_fields,)

    table_path.write_text(create_latex_table(summaries), encoding="utf-8",)

    return (summary_path, details_path, positions_path, categories_path, table_path,)


def main():
    args = SimpleNamespace(
        voters=VOTERS_PER_INSTANCE,
        instances=NUM_INSTANCES,
        runs=RUNS_PER_CASE,
        generations=GENETIC_CONFIGURATION["generations"],
        pop_size=GENETIC_CONFIGURATION["pop_size"],
        mutation_prob=GENETIC_CONFIGURATION["mutation_prob"],
        k=GENETIC_CONFIGURATION["k"],
    )

    if args.voters <= 0:
        raise ValueError("The number of voters must be positive.")
    if args.instances <= 0:
        raise ValueError("The number of instances must be positive.")
    if args.runs <= 0:
        raise ValueError("The number of runs must be positive.")
    if args.generations <= 0:
        raise ValueError("The number of generations must be positive.")
    if args.pop_size <= 0:
        raise ValueError("The population size must be positive.")
    if not 0 <= args.mutation_prob <= 1:
        raise ValueError("The mutation probability must be in [0,1].")
    if args.k is not None and args.k < 0:
        raise ValueError("k must be greater than or equal to 0.")

    configuration = {
        "name": "fixed",
        "generations": args.generations,
        "mutation_prob": args.mutation_prob,
        "pop_size": args.pop_size,
        "k": args.k,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    details = []
    positions = []

    total_cases = args.instances * 3
    current_case = 0

    print("Starting the IC experiment by mean position", flush=True,)
    print(f"Output: {OUTPUT_DIR}", flush=True)
    print(f"Candidates: {CANDIDATES}", flush=True)
    print(f"Instances: {args.instances}", flush=True)
    print(f"Voters per instance: {args.voters}", flush=True)
    print(f"Runs per case: {args.runs}", flush=True)
    print(f"GA configuration: {configuration}", flush=True)
    print(f"Total number of cases: {total_cases}", flush=True)
    print("Total genetic algorithm runs: " f"{total_cases * args.runs}", flush=True,)

    for instance_idx in range(args.instances):
        instance_id = instance_idx + 1
        instance_seed = SEED_BASE + instance_idx
        instance_dir = OUTPUT_DIR / f"instance_{instance_id:02d}"
        instance_summaries = []
        instance_details = []
        instance_positions = []

        ranking = generate_ic_ranking(candidates=CANDIDATES, num_voters=args.voters, seed=instance_seed,)

        matrix = position_matrix(ranking, CANDIDATES,)

        statistics = calculate_position_statistics(matrix=matrix, candidates=CANDIDATES, num_voters=args.voters,)

        targets = select_target_candidates(statistics=statistics, candidates=CANDIDATES,)

        category_by_candidate = {
            target["candidate"]: target["category"]
            for target in targets
        }

        for candidate in CANDIDATES:
            data = statistics[candidate]
            position_record = {"instance": instance_id, "instance_seed": instance_seed, "candidate": candidate, "mean_position": data["mean_position"], "mean_position_rank": data["mean_position_rank"], "ic_expectation": data["ic_expectation"], "favorable_deviation": data["favorable_deviation"], "z_ic": data["z_ic"], "target_category": (category_by_candidate.get(candidate, "")),}
            positions.append(position_record)
            instance_positions.append(position_record)

        print()
        print("=" * 80, flush=True)
        print(f"Instance {instance_id}/{args.instances}: " f"seed={instance_seed}, " f"distinct rankings={len(ranking)}", flush=True,)

        print("Selected targets:", flush=True)
        for target in targets:
            print(f"  {target['category']:>7}: " f"{target['candidate']} | " f"mean position={target['mean_position']:.4f} | " f"z_IC={target['z_ic']:.3f}", flush=True,)

        _pdf_path, svg_path, tex_path = generate_heatmap(matrix=matrix, candidates=CANDIDATES, statistics=statistics, instance_id=instance_id, output_dir=instance_dir,)

        print(f"SVG heatmap: {svg_path}", flush=True)
        print(f"TikZ heatmap: {tex_path}", flush=True)

        for target_idx, target in enumerate(targets):
            current_case += 1
            print(f"Case {current_case}/{total_cases}", flush=True,)

            summary, case_details = run_case(ranking=ranking, instance_id=instance_id, total_instances=args.instances, num_voters=args.voters, configuration=configuration, target=target, target_idx=target_idx, runs=args.runs, instance_seed=instance_seed, output_dir=instance_dir,)

            summaries.append(summary)
            details.extend(case_details)
            instance_summaries.append(summary)
            instance_details.extend(case_details)

            # Save partial results for safety.
            save_results(summaries=summaries, details=details, positions=positions, output_dir=OUTPUT_DIR,)
            save_results(summaries=instance_summaries, details=instance_details, positions=instance_positions, output_dir=instance_dir,)

    (
        summary_path,
        details_path,
        positions_path,
        categories_path,
        table_path,
    ) = save_results(summaries=summaries, details=details, positions=positions, output_dir=OUTPUT_DIR,)

    print()
    print("=" * 80, flush=True)
    print("Experiment finished.", flush=True)
    print(f"Summary by case: {summary_path}", flush=True)
    print(f"Detailed runs: {details_path}", flush=True)
    print(f"Mean positions: {positions_path}", flush=True)
    print(f"Summary by category: {categories_path}", flush=True)
    print(f"LaTeX table: {table_path}", flush=True)


if __name__ == "__main__":
    main()
