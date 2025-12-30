# %%
import pickle
from typing import Dict, List
import math

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import mannwhitneyu

# %%
with open("prognostic_metrics_conditioned_random.pkl", "rb") as f:
    prognostic_metrics_conditioned_random: NDArray[np.float32] = pickle.load(f)

# %%
with open("prognostic_metrics_conditioned_random_stratified.pkl", "rb") as f:
    prognostic_metrics_conditioned_random_stratified: NDArray[np.float32] = pickle.load(f)

# %%
with open("prognostic_metrics_unconditioned.pkl", "rb") as f:
    prognostic_metrics_unconditioned: NDArray[np.float32] = pickle.load(f)

# %%
with open("real_prognostic_metrics.pkl", "rb") as f:
    prognostic_metrics_real: Dict[int, List[float]] = pickle.load(f)

# %%
prognostic_metrics_real = np.array([
    prognostic_metrics_real[endpoint] for endpoint in sorted(prognostic_metrics_real.keys())
])

# %%
NUM_SAMPLES_PROGRESSION = np.array(
    [1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000]
)
REAL_DATASET_SIZE = 1370

# Task names for better labeling
TASK_NAMES = ["C1", "C2", "C3", "C4", "C5"]

# %%
def create_prognosis_scaling_plot_sns(
    task_idx: int = 0,
    star_x_offset: float = 0.033,
    star_y_offset: float = 0.002,
    figsize=(14, 8),
    dpi=300,
    font_scale=1.0,
    has_title: bool = False,
    has_legend: bool = False,
):
    """Create a comprehensive scaling law visualization for prognosis metrics using Seaborn."""
    
    # Set high-quality display settings for publication
    plt.rcParams['figure.dpi'] = dpi
    plt.rcParams['savefig.dpi'] = dpi
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 12 * font_scale
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['grid.linewidth'] = 0.8
    plt.rcParams['lines.linewidth'] = 2.5
    plt.rcParams['patch.linewidth'] = 1.5
    
    # Set minimal style for publication
    sns.set_style("whitegrid", {
        'grid.linewidth': 0.6,
        'grid.alpha': 0.4,
        'axes.edgecolor': 'black',
        'axes.linewidth': 1.5,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.bottom': True,
        'xtick.top': False,
        'ytick.left': True,
        'ytick.right': False
    })
    
    # Color schemes for publication (more distinct and colorblind-friendly)
    colors = {
        'conditioned_stratified': '#2E8B57',  # Sea green
        'conditioned': '#DC143C',  # Crimson red
        'unconditioned': '#FF8C00',  # Dark orange
        'real': '#708090'  # Slate gray
    }
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculate box width based on log scale (more proportional)
    log_real_size = math.log10(REAL_DATASET_SIZE)
    box_width_log = 0.08  # Width in log space
    box_width_linear = (10**(log_real_size + box_width_log/2) - 10**(log_real_size - box_width_log/2))
    
    # Plot real data boxplot with publication styling
    box_plot = ax.boxplot(
        prognostic_metrics_real[task_idx, :], 
        positions=[REAL_DATASET_SIZE], 
        widths=[box_width_linear],
        patch_artist=True,
        boxprops=dict(facecolor=colors['real'], alpha=0.7, linewidth=1.5, edgecolor='black'),
        medianprops=dict(color='black', linewidth=2.5),
        whiskerprops=dict(color='black', linewidth=1.5),
        capprops=dict(color='black', linewidth=1.5),
        flierprops=dict(marker='o', markerfacecolor=colors['real'], markersize=4, alpha=0.7, 
                       markeredgecolor='black', markeredgewidth=0.5),
        showfliers=True
    )

    real_legend_element = Rectangle(
        (0, 0), 1, 1,
        facecolor=colors['real'],
        edgecolor='black',
        linewidth=1.5,
        alpha=0.7,
        label="Real Data"
    )
    
    # Plot synthetic data groups and track best scores
    synthetic_groups = [
        (prognostic_metrics_conditioned_random_stratified, colors['conditioned_stratified'], "Conditioned (rand strat.)"),
        (prognostic_metrics_conditioned_random, colors['conditioned'], "Conditioned (rand)"),
        (prognostic_metrics_unconditioned, colors['unconditioned'], "Unconditioned")
    ]
    
    # Track all means and their corresponding info for finding the global best
    all_means_info = []
    
    for data, color, group_name in synthetic_groups:
        # Calculate means and standard deviations
        means = np.mean(data[task_idx, :, :], axis=1)
        stds = np.std(data[task_idx, :, :], axis=1)
        
        # Store means info for later comparison
        for i, (x, mean_val) in enumerate(zip(NUM_SAMPLES_PROGRESSION, means)):
            all_means_info.append({
                'x': x,
                'y': mean_val,
                'color': color,
                'group_name': group_name
            })
        
        # Main line plot with error bars - publication styling
        line = ax.errorbar(
            NUM_SAMPLES_PROGRESSION,
            means,
            yerr=stds,
            marker='o',
            markersize=8,
            linewidth=3,
            capsize=5,
            capthick=2,
            color=color,
            markeredgecolor='white',
            markeredgewidth=1.5,
            label=f"{group_name}",  # Simplified label
            zorder=5,
            alpha=0.9
        )
    
    # Find the best (highest) mean score
    best_score_info = max(all_means_info, key=lambda x: x['y'])
    
    # Add star marker for the best score
    # Position it slightly to the right and up from the actual point
    log_x = math.log10(best_score_info['x'])
    log_x_offset = log_x + star_x_offset
    star_x = 10 ** log_x_offset
    star_y = best_score_info['y'] + star_y_offset
    
    # Add star marker for the best score (no legend entry)
    star_x = 10 ** log_x_offset
    star_y = best_score_info['y'] + star_y_offset
    
    ax.scatter(
        [star_x],
        [star_y],
        marker='*',
        s=500,  # Publication-appropriate star size
        color=best_score_info['color'],
        edgecolors='black',
        linewidth=1.5,
        zorder=15,  # Ensure star appears on top
        alpha=0.9
        # No label = no legend entry
    )
    
    # Set log scale for x-axis
    ax.set_xscale('log')
    
    # Configure x-axis ticks
    tick_positions = [1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000, REAL_DATASET_SIZE]
    tick_labels = ["1K", "2K", "5K", "10K", "25K", "50K", "75K", "100K", f"Real\n({REAL_DATASET_SIZE})"]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=12 * font_scale, rotation=0, ha='center')
    ax.tick_params(axis='y', labelsize=12 * font_scale)
    
    # Labels and title
    ax.set_xlabel("Dataset Size", fontsize=16 * font_scale, fontweight='bold', labelpad=10)
    ax.set_ylabel("Prognosis Metric Score", fontsize=16 * font_scale, fontweight='bold', labelpad=10)
    if has_title:
        ax.set_title(f"Prognosis Metric Scaling Laws: Real vs Synthetic Data (C{task_idx + 1})", 
                    fontsize=22 * font_scale, fontweight='bold', pad=25)
    
    # Configure grid with better visibility
    ax.grid(True, alpha=0.4, linewidth=1, linestyle='-')
    ax.set_axisbelow(True)
    
    # Legend with better styling
    if has_legend:
        handles, labels = ax.get_legend_handles_labels()
        legend = ax.legend(
            bbox_to_anchor=(1.01, 1),
            loc='upper left',
            fontsize=9 * font_scale,
            frameon=True,
            fancybox=False,
            shadow=False,
            borderpad=0.5,
            handlelength=1.5,
            handletextpad=0.5,
            labelspacing=0.4,
            handles=handles + [real_legend_element],
            labels=labels + ["Real Data"]
        )
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_alpha(0.95)
        legend.get_frame().set_linewidth(1.2)
    
    # Adjust tick font sizes and styling
    ax.tick_params(axis='both', which='major', labelsize=10 * font_scale, width=1.2, length=6)
    ax.tick_params(axis='both', which='minor', width=1, length=4)
    
    # Set background color
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Improve axis limits for better spacing
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    ax.set_ylim(y_min - 0.02 * y_range, y_max + 0.05 * y_range)

    # Adjust layout with more precise spacing
    plt.tight_layout()
    if has_legend:
        plt.subplots_adjust(right=0.82, top=0.95, bottom=0.12, left=0.08)
    else:
        plt.subplots_adjust(top=0.95, bottom=0.12, left=0.08)

    
    return fig, ax

# %%
FONT_SCALE = 1.5

# %%
fig, ax = create_prognosis_scaling_plot_sns(0, star_x_offset=0.04, star_y_offset=0.005, figsize=(18, 8), font_scale=FONT_SCALE)
plt.show()
fig.savefig("prognosis_scaling_c1.pdf")

# %%
fig, ax = create_prognosis_scaling_plot_sns(1, star_x_offset=0.04, star_y_offset=0.005, figsize=(18, 8), font_scale=FONT_SCALE)
plt.show()
fig.savefig("prognosis_scaling_c2.pdf")

# %%
fig, ax = create_prognosis_scaling_plot_sns(2, star_x_offset=0.04, star_y_offset=0.0032, figsize=(18, 8), font_scale=FONT_SCALE)
plt.show()
fig.savefig("prognosis_scaling_c3.pdf")

# %%
fig, ax = create_prognosis_scaling_plot_sns(3, star_x_offset=0.04, star_y_offset=0.0065, figsize=(18, 8), font_scale=FONT_SCALE)
plt.show()
fig.savefig("prognosis_scaling_c4.pdf")

# %%
fig, ax = create_prognosis_scaling_plot_sns(4, star_x_offset=0.04, star_y_offset=0.0065, figsize=(18, 8), font_scale=1.4, has_legend=True)
plt.show()
fig.savefig("prognosis_scaling_c5.pdf")

# %%
# Statistical Significance Testing

def perform_statistical_tests_all_tasks(
    alpha_levels: List[float] = [0.05, 0.01, 0.001]
) -> pd.DataFrame:
    """
    Perform statistical significance tests for all tasks.

    Args:
        alpha_levels: List of significance levels to test

    Returns:
        DataFrame with all test results
    """

    all_results = []

    # For each task
    for task_idx in range(5):
        # For each dataset size
        for size_idx, dataset_size in enumerate(NUM_SAMPLES_PROGRESSION):

            # Extract data for this dataset size
            uncond_data = prognostic_metrics_unconditioned[task_idx, size_idx, :]
            cond_rand_data = prognostic_metrics_conditioned_random[task_idx, size_idx, :]
            cond_strat_data = prognostic_metrics_conditioned_random_stratified[task_idx, size_idx, :]
            real_data = prognostic_metrics_real[task_idx, :]

            # ===== Test 1: Synthetic vs Synthetic comparisons =====
            synthetic_comparisons = [
                ('Uncond vs Cond(rand)', 'Synthetic vs Synthetic', uncond_data, cond_rand_data),
                ('Uncond vs Cond(strat)', 'Synthetic vs Synthetic', uncond_data, cond_strat_data),
                ('Cond(rand) vs Cond(strat)', 'Synthetic vs Synthetic', cond_rand_data, cond_strat_data)
            ]

            # Bonferroni correction: 3 comparisons
            n_comparisons_synthetic = 3

            for comparison_name, test_type, data1, data2 in synthetic_comparisons:
                # Perform Mann-Whitney U test
                _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')

                # Check significance at different alpha levels (with Bonferroni correction)
                sig_results = {}
                for alpha in alpha_levels:
                    corrected_alpha = alpha / n_comparisons_synthetic
                    sig_results[f'sig_alpha_{alpha}'] = p_value < corrected_alpha

                # Determine strongest significance level
                if sig_results['sig_alpha_0.001']:
                    sig_marker = '***'
                elif sig_results['sig_alpha_0.01']:
                    sig_marker = '**'
                elif sig_results['sig_alpha_0.05']:
                    sig_marker = '*'
                else:
                    sig_marker = '-'

                all_results.append({
                    'task': f'C{task_idx + 1}',
                    'dataset_size': dataset_size,
                    'test_type': test_type,
                    'comparison': comparison_name,
                    'p_value': p_value,
                    'significance': sig_marker,
                    **sig_results,
                    'bonferroni_n': n_comparisons_synthetic
                })

            # ===== Test 2: Synthetic vs Real comparisons =====
            real_comparisons = [
                ('Uncond vs Real', 'Synthetic vs Real', uncond_data, real_data),
                ('Cond(rand) vs Real', 'Synthetic vs Real', cond_rand_data, real_data),
                ('Cond(strat) vs Real', 'Synthetic vs Real', cond_strat_data, real_data)
            ]

            # Bonferroni correction: 3 comparisons
            n_comparisons_real = 3

            for comparison_name, test_type, data_method, data_real in real_comparisons:
                # Perform Mann-Whitney U test
                _, p_value = mannwhitneyu(data_method, data_real, alternative='two-sided')

                # Check significance at different alpha levels (with Bonferroni correction)
                sig_results = {}
                for alpha in alpha_levels:
                    corrected_alpha = alpha / n_comparisons_real
                    sig_results[f'sig_alpha_{alpha}'] = p_value < corrected_alpha

                # Determine strongest significance level
                if sig_results['sig_alpha_0.001']:
                    sig_marker = '***'
                elif sig_results['sig_alpha_0.01']:
                    sig_marker = '**'
                elif sig_results['sig_alpha_0.05']:
                    sig_marker = '*'
                else:
                    sig_marker = '-'

                all_results.append({
                    'task': f'C{task_idx + 1}',
                    'dataset_size': dataset_size,
                    'test_type': test_type,
                    'comparison': comparison_name,
                    'p_value': p_value,
                    'significance': sig_marker,
                    **sig_results,
                    'bonferroni_n': n_comparisons_real
                })

    return pd.DataFrame(all_results)

def generate_comprehensive_latex_table(df: pd.DataFrame) -> str:
    """Generate a LaTeX table with two sections: Synthetic Comparison and Synthetic vs. Real."""

    latex_lines = []
    latex_lines.append(r"\begin{table}[htbp]")
    latex_lines.append(r"\centering")
    latex_lines.append(r"\caption{Statistical significance tests (Mann-Whitney U test, Bonferroni corrected). Significance levels: * $p < 0.05/3$, ** $p < 0.01/3$, *** $p < 0.001/3$, NS = non-significant.}")
    latex_lines.append(r"\label{tab:statistical_tests}")
    latex_lines.append(r"\begin{tabular}{l|ccccc}")
    latex_lines.append(r"\hline")
    latex_lines.append(r"Dataset Size & C1 & C2 & C3 & C4 & C5 \\")
    latex_lines.append(r"\hline")

    latex_lines.append(r"\multicolumn{6}{c}{\textbf{CT-PatientFlow Variants Comparison}} \\")
    latex_lines.append(r"\hline")

    for dataset_size in NUM_SAMPLES_PROGRESSION:
        size_str = f"{dataset_size//1000}K"
        row_cells = []

        # For each task
        for task_idx in range(5):
            task = f'C{task_idx + 1}'

            # Get only synthetic vs synthetic comparisons
            size_data = df[(df['task'] == task) &
                          (df['dataset_size'] == dataset_size) &
                          (df['test_type'] == 'Synthetic vs Synthetic')]

            # Find the strongest significance level
            if len(size_data) > 0:
                has_triple_star = size_data['sig_alpha_0.001'].any()
                has_double_star = size_data['sig_alpha_0.01'].any()
                has_single_star = size_data['sig_alpha_0.05'].any()

                if has_triple_star:
                    cell = '***'
                elif has_double_star:
                    cell = '**'
                elif has_single_star:
                    cell = '*'
                else:
                    cell = 'NS'
            else:
                cell = 'NS'

            row_cells.append(cell)

        latex_lines.append(f"{size_str} & {' & '.join(row_cells)} \\\\")

    # Section 2: Synthetic vs. Real
    latex_lines.append(r"\hline")
    latex_lines.append(r"\multicolumn{6}{c}{\textbf{CT-PatientFlow Synthetic vs. Real Data}} \\")
    latex_lines.append(r"\hline")

    for dataset_size in NUM_SAMPLES_PROGRESSION:
        size_str = f"{dataset_size//1000}K"
        row_cells = []

        # For each task
        for task_idx in range(5):
            task = f'C{task_idx + 1}'

            # Get only synthetic vs real comparisons
            size_data = df[(df['task'] == task) &
                          (df['dataset_size'] == dataset_size) &
                          (df['test_type'] == 'Synthetic vs Real')]

            # Find the strongest significance level
            if len(size_data) > 0:
                has_triple_star = size_data['sig_alpha_0.001'].any()
                has_double_star = size_data['sig_alpha_0.01'].any()
                has_single_star = size_data['sig_alpha_0.05'].any()

                if has_triple_star:
                    cell = '***'
                elif has_double_star:
                    cell = '**'
                elif has_single_star:
                    cell = '*'
                else:
                    cell = 'NS'
            else:
                cell = 'NS'

            row_cells.append(cell)

        latex_lines.append(f"{size_str} & {' & '.join(row_cells)} \\\\")

    latex_lines.append(r"\hline")
    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\end{table}")

    return "\n".join(latex_lines)

# %%
# Run statistical tests for all tasks
print("=" * 80)
print("STATISTICAL SIGNIFICANCE TESTING")
print("=" * 80)

# Perform all tests
df_all = perform_statistical_tests_all_tasks()

# Save to single CSV
df_all.to_csv("statistical_tests_all.csv", index=False)
print("\nResults saved to statistical_tests_all.csv")

# Display results
print("\nAll Test Results:")
print(df_all.to_string(index=False))

# Generate comprehensive LaTeX table
print("\n" + "="*80)
print("COMPREHENSIVE LATEX TABLE")
print("="*80 + "\n")

latex_table = generate_comprehensive_latex_table(df_all)
print(latex_table)


