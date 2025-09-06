import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
import plot_sqlscripts as sqlscript

def plot_tradeoff_constr_equal():
    df = sqlscript.select_tradeoff_constr_equal()
    df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Filter data for red and blue points
    df_orig = df[df['rho_s'] == 0]  # Red points (constr_orig)
    df_orig_syn = df[(df['rho_s'] != 0) | ((df['rho_o'] == 0) & (df['rho_s'] == 0))]  # Blue points (constr_both)
    
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    
    x_ticks = [1, 11, 101, 1001, 10001, 100001, 1000001]
    x_tick_labels = ['0', '10¹', '10²', '10³', '10⁴', '10⁵', '10⁶']

    # Setting up the plot for Overall Accuracy, Coverage, and SP
    for ax, (title, ylabel, data_orig, data_syn, column, legend_loc) in zip(axs, [
        ('Acc', 'Overall Accuracy', df_orig, df_orig_syn, 'te_overall_acc', 'lower right'),
        ('Cov', 'Covariance', df_orig, df_orig_syn, 'te_cov', 'upper right'),
        ('SP', 'SP', df_orig, df_orig_syn, 'te_SP', 'upper right')
    ]):
        ax.scatter(data_orig['rho_o']+1, data_orig[column], color='red', s=50, label='constr_orig')
        ax.scatter(data_syn['rho_o']+1, data_syn[column], color='blue', s=20, label='constr_both')
        for i, txt in enumerate(data_orig[column]):
            fmt = "{:.2f}" if title != 'Cov' else "{:.3f}"  # Use three decimal places for Cov, two for others
            ax.annotate(fmt.format(txt), (data_orig['rho_o'].iloc[i]+1, data_orig[column].iloc[i]))
        for i, txt in enumerate(data_syn[column]):
            fmt = "{:.2f}" if title != 'Cov' else "{:.3f}"
            ax.annotate(fmt.format(txt), (data_syn['rho_o'].iloc[i]+1, data_syn[column].iloc[i]))
        ax.set_xlabel('$\\rho$')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xscale('log')
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_labels)
        ax.legend(loc=legend_loc)
        if title == 'SP':
            ax.axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SP=0

    plt.tight_layout()
    # plt.show()

    fig.savefig('plots\\tradeoff_constr_equal.png', dpi=300)


def plot_tradeoff_constr_equal_syn_test():
    df = sqlscript.select_tradeoff_constr_equal_syn_test()
    df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Filter data for red and blue points
    df_orig = df[df['rho_s'] == 0]  # Red points (constr_orig)
    df_orig_syn = df[(df['rho_s'] != 0) | ((df['rho_o'] == 0) & (df['rho_s'] == 0))]  # Blue points (constr_both)
    
    x_ticks = (df['rho_o']+1).tolist()
    x_tick_labels = df['rho_o'].tolist()

    fig, axs = plt.subplots(3, 1, figsize=(14, 40)) # , constrained_layout=True
    plt.subplots_adjust(hspace=0.5)
    
    # Setting up the plot for Overall Accuracy, Coverage, and SP
    for ax, (title, ylabel, data_orig, data_syn, column, legend_loc) in zip(axs, [
        ('Acc', 'Overall Accuracy', df_orig, df_orig_syn, 'te_overall_acc', 'lower right'),
        ('Cov', 'Covariance', df_orig, df_orig_syn, 'te_cov', 'upper right'),
        ('SP', 'SP', df_orig, df_orig_syn, 'te_SP', 'upper right')
    ]):
        ax.scatter(data_orig['rho_o']+1, data_orig[column], color='red', s=50, label='constr_orig')
        ax.scatter(data_syn['rho_o']+1, data_syn[column], color='blue', s=20, label='constr_both')
        for i, txt in enumerate(data_orig[column]):
            fmt = "{:.2f}" if title != 'Cov' else "{:.3f}"  # Use three decimal places for Cov, two for others
            ax.annotate(fmt.format(txt), (data_orig['rho_o'].iloc[i]+1, data_orig[column].iloc[i]))
        for i, txt in enumerate(data_syn[column]):
            fmt = "{:.2f}" if title != 'Cov' else "{:.3f}"
            ax.annotate(fmt.format(txt), (data_syn['rho_o'].iloc[i]+1, data_syn[column].iloc[i]))
        ax.set_xlabel('$\\rho_o = \\rho_s$')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xscale('log')
        ax.tick_params(axis='x', labelsize=8)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_labels, rotation=45)
        ax.legend(loc=legend_loc)
        if title == 'SP':
            ax.axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SP=0

    plt.tight_layout()
    plt.show()

    fig.savefig('plots\\tradeoff_constr_equal_syn_test.png', dpi=300)


def plot_tradeoff_lambda_i_syn_test():
    df = sqlscript.select_tradeoff_lambda_i_syn_test()
    df['lambda_i'] = pd.to_numeric(df['lambda_i'], errors='coerce')

    # Filter data for red and blue points
    df_syn = df  # Blue points (constr_both)
    
    x_ticks = (df['lambda_i']+1).tolist()
    x_tick_labels = ['10⁻³', '10⁻⁴', '10⁻⁵', '10⁻⁶', '10⁻⁸']

    fig, axs = plt.subplots(3, 1, figsize=(14, 40)) # , constrained_layout=True
    plt.subplots_adjust(hspace=0.5)
    
    # Setting up the plot for Overall Accuracy, Coverage, and SP
    for ax, (title, ylabel, data_syn, column, legend_loc) in zip(axs, [
        ('Acc', 'Overall Accuracy', df_syn, 'te_overall_acc', 'lower right'),
        ('Cov', 'Covariance', df_syn, 'te_cov', 'upper right'),
        ('SP', 'SP', df_syn, 'te_SP', 'upper right')
    ]):
        ax.scatter(data_syn['lambda_i']+1, data_syn[column], color='blue', s=20, label='constr_both')
        for i, txt in enumerate(data_syn[column]):
            fmt = "{:.2f}" if title != 'Cov' else "{:.3f}"
            ax.annotate(fmt.format(txt), (data_syn['lambda_i'].iloc[i]+1, data_syn[column].iloc[i]))
        ax.set_xlabel('$\\lambda_i$')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xscale('log')
        ax.tick_params(axis='x', labelsize=8)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_labels, rotation=45)
        ax.legend(loc=legend_loc)
        if title == 'SP':
            ax.axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SP=0

    plt.tight_layout()
    plt.show()

    fig.savefig('plots\\tradeoff_lambda_i_syn_test.png', dpi=300)


def plot_tradeoff_constr_comb():
    df = sqlscript.select_tradeoff_constr_comb()
    df['rho_o'] = pd.to_numeric(df['rho_o'])
    df['rho_s'] = pd.to_numeric(df['rho_s'])
    
    # Define metrics and their formatting
    metrics = {
        'te_overall_acc': ('Accuracy', ".2f"),
        'te_cov': ('Covariance', ".3f"),
        'te_SP': ('SP', ".2f")
    }
    
    # Create pivot tables for each metric
    pivots = {key: df.pivot(index='rho_s', columns='rho_o', values=key) for key in metrics}

    # Setup heatmap plotting
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Standard color map for Accuracy and Covariance
    standard_cmap = sns.cubehelix_palette(as_cmap=True)

    # Special color map for SP, darker at the extremes and lighter in the middle
    sp_cmap = sns.diverging_palette(240, 10, n=9, center='light', as_cmap=True)
    
    for ax, (key, (title, fmt)) in zip(axs, metrics.items()):
        pivot = pivots[key]
        cmap = sp_cmap if key == 'te_SP' else standard_cmap
        sns.heatmap(pivot, cmap=cmap, ax=ax, cbar_kws={'label': 'Intensity'})
        ax.set_title(title)
        ax.invert_yaxis()
        
        # Manually add annotations, skipping NaNs, with dynamic text coloring
        for (i, j), val in np.ndenumerate(pivot):
            if pd.notna(val):
                if key == 'te_SP':  # Special text color logic for SP
                    text_color = 'white' if abs(val) > 0.1 else 'black'
                else:  # General logic for other metrics
                    text_color = 'white' if val > pivot.mean().mean() else 'black'
                ax.text(j + 0.5, i + 0.5, format(val, fmt),
                        color=text_color, ha='center', va='center', fontsize=10)
        
        # Set x-tick labels upright
        ax.set_xticklabels(['0', '10¹', '10²', '10³', '10⁴', '10⁵', '10⁶'], rotation=0)
        # Set y-tick labels upright
        ax.set_yticklabels(['0', '10¹', '10²', '10³', '10⁴', '10⁵', '10⁶'], rotation=0)

        # Add border to each subplot
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)
            # spine.set_edgecolor('red')

    plt.tight_layout()
    # plt.show()
    fig.savefig('plots\\tradeoff_constr_comb.png', dpi=300)


def plot_tradeoff_constr_comb_full():
    df = sqlscript.select_tradeoff_constr_comb_full()
    df['rho_o'] = pd.to_numeric(df['rho_o'])
    df['rho_s'] = pd.to_numeric(df['rho_s'])
    
    # Define metrics and their formatting
    metrics = {
        'te_overall_acc': ('Accuracy (%)', ".2f"),
        'te_cov': ('Covariance', ".3f"),
        'te_SP': ('SPD', ".2f")
    }
    
    # Create pivot tables for each metric
    pivots = {key: df.pivot(index='rho_s', columns='rho_o', values=key) for key in metrics}

    # Setup heatmap plotting
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Standard color map for Accuracy and Covariance
    standard_cmap = sns.cubehelix_palette(as_cmap=True)

    # Special color map for SP, darker at the extremes and lighter in the middle
    sp_cmap = sns.diverging_palette(240, 10, n=9, center='light', as_cmap=True)
    
    for ax, (key, (title, fmt)) in zip(axs, metrics.items()):
        pivot = pivots[key]
        cmap = sp_cmap if key == 'te_SP' else standard_cmap
        if key == 'te_SP':
            sns.heatmap(pivot, cmap=cmap, ax=ax, annot=False, fmt=fmt, center=0, cbar_kws={'label': 'Intensity'})
        else:
            sns.heatmap(pivot, cmap=cmap, ax=ax, annot=False, fmt=fmt, cbar_kws={'label': 'Intensity'})
        # sns.heatmap(pivot, cmap=cmap, ax=ax, center=0, cbar_kws={'label': 'Intensity'})
        ax.set_title(title, fontsize=20)
        ax.set_xlabel('$\\rho_o$', fontsize=24)
        ax.set_ylabel('$\\rho_s$', fontsize=24)
        ax.invert_yaxis()

        colorbar = ax.collections[0].colorbar
        colorbar.set_label('Intensity', size=16)
        
        # Manually add annotations, skipping NaNs, with dynamic text coloring
        for (i, j), val in np.ndenumerate(pivot):
            if pd.notna(val):
                if key == 'te_SP':  # Special text color logic for SP
                    # text_color = 'white' if abs(val) > 0.1 else 'black'
                    text_color = 'black'
                elif key == 'te_cov':
                    text_color = 'black' if val < 0.2 else 'white'
                else:  # General logic for other metrics
                    text_color = 'white' if val > pivot.mean().mean() else 'black'
                ax.text(j + 0.5, i + 0.5, format(val, fmt),
                        color=text_color, ha='center', va='center', fontsize=14)
        
        # Set x-tick labels upright
        ax.set_xticklabels(['0', '10¹', '10²', '10³', '10⁴'], rotation=0, fontsize=16) # , '10⁵'
        # Set y-tick labels upright
        ax.set_yticklabels(['0', '10¹', '10²', '10³', '10⁴'], rotation=0, fontsize=16)

        # Add border to each subplot
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)
            # spine.set_edgecolor('red')

    plt.tight_layout()
    plt.show()
    fig.savefig('plots\\law_full_submit.png', dpi=300)

def plot_max_min_gap_comb_full():
    df = sqlscript.select_max_min_gap_comb_full()
    df['rho_o'] = pd.to_numeric(df['rho_o'])
    df['rho_s'] = pd.to_numeric(df['rho_s'])

    clients = df['client_id'].unique()
    metrics = ['max_diff', 'min_diff']

    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    # create a white color palette
    white_cmap = mcolors.ListedColormap(['#ffffff'])

    for i, client_id in enumerate(clients):
        client_data = df[df['client_id'] == client_id]
        
        for j, metric in enumerate(metrics):
            pivot = client_data.pivot(index='rho_s', columns='rho_o', values=metric)
            
            ax = axs[i, j]
            # sns.heatmap(pivot, annot=True, fmt=".1e" if metric == 'min_diff' else ".1f", ax=ax, cbar=False, cmap="Greys", linewidths=0.5, linecolor='black', annot_kws={"color": "black"}, alpha=0)
            sns.heatmap(pivot, annot=False, ax=ax, cbar=False, cmap=white_cmap, linewidths=0.5, linecolor='black', alpha=1)

            if metric == 'max_diff':
                ax.set_title(f'Client {client_id} - Max Difference of $|x - \\hat{{x}}|$')
            else:
                ax.set_title(f'Client {client_id} - Min Difference of $|x - \\hat{{x}}|$')
            
            ax.set_xlabel('$\\rho_o$')
            ax.set_ylabel('$\\rho_s$')
            ax.invert_yaxis()

            # Set x-tick labels upright
            ax.set_xticklabels(['0', '10¹', '10²', '10³', '10⁴', '10⁵'], rotation=0)
            # Set y-tick labels upright
            ax.set_yticklabels(['0', '10¹', '10²', '10³', '10⁴', '10⁵'], rotation=0)

            # Adding manual annotations
            for (y, x), val in np.ndenumerate(pivot):
                if pd.notna(val):
                    text_color = 'black'
                    ax.text(x + 0.5, y + 0.5, f"{val:.1f}" if metric == 'max_diff' else f"{val:.1e}", 
                            ha='center', va='center', color=text_color, fontsize=10, zorder=1)

            # Add border to each subplot
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1)

            pass

    plt.tight_layout()
    plt.show()
    fig.savefig('plots\\20240728_max_min_gap_comb_full.png', dpi=300)

def plot_dataset_comb_Ns():
    df = sqlscript.select_dataset_comb_Ns()
    df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    fig, axs = plt.subplots(2, 1, figsize=(6, 12))
    # fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    
    x_ticks = [1, 10, 100, 1000, 10000]
    x_tick_labels = ['0', '10¹', '10²', '10³', '10⁴']

    # Define colors for each dataset
    colors = {'Law(race)': 'blue', 'Law(gender)': 'green', 'Dutch': 'red', 'Adult': 'orange'}
    
    # Setting up the plot for Overall Accuracy and SP
    for ax, (title, ylabel, column) in zip(axs, [
        ('Accuracy', 'Overall Accuracy (%)', 'te_overall_acc'),
        ('SPD', 'SPD', 'te_SP')
    ]):
        lines = []  # Store line objects
        labels = []  # Store label strings
        for dataset, group in df.groupby('dataset'):
            color = colors[dataset]
            for ns, ns_group in group.groupby('N_s'):
                linestyle = '-' if ns == '100%' else ':'
                str_legend = '$N^{train}$' if ns == '100%' else '$N^{train, small}$'
                line, = ax.plot(ns_group['rho_o'] + 1, ns_group[column], label=f'{dataset}, $N_s$ = {str_legend}', color=color, linestyle=linestyle)
                lines.append(line)
                labels.append(f'{dataset}, $N_s$ = {str_legend}')
        ax.set_xlabel('$\\rho_o$', fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.set_xscale('log')
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_labels)

        if title == 'SPD':
            ax.axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SP=0

    # Sort the legend handles and labels
    sorted_lines_and_labels = sorted(zip(lines, labels), key=lambda x: (x[1].split(',')[0],'-' not in x[0].get_linestyle()), reverse=True)
    sorted_lines_and_labels = list(reversed(sorted_lines_and_labels))
    sorted_lines, sorted_labels = zip(*sorted_lines_and_labels)
    # ax.legend(sorted_lines, sorted_labels, prop={'size': 12})

    # Add a single legend at the bottom of the second subplot
    axs[-1].legend(sorted_lines, sorted_labels, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, prop={'size': 12})
    # axs[0].legend(sorted_lines, sorted_labels, loc='upper center', bbox_to_anchor=(1, -0.15), ncol=3, prop={'size': 12})
    # plt.subplots_adjust(bottom=0.3) 

    # Adjust the layout and display the plot
    plt.tight_layout()
    plt.show()

    fig.savefig('plots\\dataset_comb_Ns_test.png', dpi=300)


def plot_linechart_client_hetero():
    df = sqlscript.select_linechart_client_hetero()
    df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x2 subplot for te_overall_acc and te_SP
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Plot for te_overall_acc on the first axis
    for ds_no in df['ds_no'].unique():
        subset = df[df['ds_no'] == ds_no]
        axes[0].plot(subset['rho_o'].astype(str), subset['te_overall_acc'], marker='o', label=f'ds_no={ds_no}')

    axes[0].set_xlabel('$\\rho_o$')
    axes[0].set_ylabel('Overall Accuracy (%)')
    axes[0].set_title('Accuracy')
    axes[0].legend(title='ds_no')
    axes[0].grid(True)
    axes[0].set_xticks(subset['rho_o'].astype(str))
    axes[0].tick_params(axis='x', rotation=45)

    # Plot for te_SP on the second axis
    for ds_no in df['ds_no'].unique():
        subset = df[df['ds_no'] == ds_no]
        axes[1].plot(subset['rho_o'].astype(str), subset['te_SP'], marker='o', label=f'ds_no={ds_no}')

    axes[1].set_xlabel('$\\rho_o$')
    axes[1].set_ylabel('SPD')
    axes[1].set_title('SPD')
    axes[1].legend(title='ds_no')
    axes[1].grid(True)
    axes[1].set_xticks(subset['rho_o'].astype(str))
    axes[1].tick_params(axis='x', rotation=45)

    # Adjust layout
    plt.tight_layout()

    # Show the combined plot
    plt.show()

    fig.savefig('plots\\linechart_client_hetero.png', dpi=300)


def plot_linechart_var_rho_o():
    # Retrieve data and convert columns to numeric where applicable
    df = sqlscript.select_linechart_var_rho_o()
    df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Set x-axis data for all plots
    x_data = df['rho_o'].astype(str)  # Convert rho_o to string for cleaner x-axis labels

    # Plot for Overall Accuracy
    axes[0].plot(x_data, df['te_overall_acc'], marker='o', color='b')
    axes[0].set_xlabel('$\\rho_o$')
    axes[0].set_ylabel('Overall Accuracy (%)')
    axes[0].set_title('Accuracy')
    # axes[0].grid(True)
    axes[0].set_xticks(x_data)
    axes[0].tick_params(axis='x', rotation=45)

    # Plot for Covariance
    axes[1].plot(x_data, df['te_cov'], marker='o', color='g')
    axes[1].set_xlabel('$\\rho_o$')
    axes[1].set_ylabel('Covariance')
    axes[1].set_title('Covariance')
    # axes[1].grid(True)
    axes[1].set_xticks(x_data)
    axes[1].tick_params(axis='x', rotation=45)

    # Plot for SPD
    axes[2].plot(x_data, df['te_SP'], marker='o', color='r')
    axes[2].set_xlabel('$\\rho_o$')
    axes[2].set_ylabel('SPD')
    axes[2].set_title('SPD')
    # axes[2].grid(True)
    axes[2].set_xticks(x_data)
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SPD=0

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig('plots\\linechart_var_rho_o_186_187.png', dpi=300)


def plot_linechart_var_rho_o_comp_real_syn1_syn2():
    fair_constr = 'SP' # 'SP' or 'EO'
    dataset = 'Law' # 'Law' or 'Dutch'
    alpha = 2 # 5 or 2

    # Retrieve data and convert columns to numeric where applicable
    df = sqlscript.select_linechart_var_rho_o_comp_real_syn1_syn2()
    
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Set x-axis data for all plots (rho_o as string for labels)
    x_data = df['rho_o'].astype(str).unique()

    # Plot for Overall Accuracy
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        syn_str = 'Synthetic Data 1' if syn_type == 'syn_1' else 'Synthetic Data 2'
        label = f'{syn_str} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        if syn_type == 'real':
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='s', color='black', linestyle='--', linewidth=2, label='Baseline')
        else:
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='o', label=label)
    axes[0].set_xlabel('$\\rho$', fontsize=18)
    axes[0].set_ylabel('Accuracy (%)', fontsize=18)
    # axes[0].set_title('Accuracy', fontsize=18)
    axes[0].set_xticks(x_data)
    axes[0].tick_params(axis='x', rotation=45, labelsize=16)
    axes[0].tick_params(axis='y', labelsize=16) 
    axes[0].set_ylim(0, 100)

    # Plot for Covariance
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        syn_str = 'Synthetic Data 1' if syn_type == 'syn_1' else 'Synthetic Data 2'
        label = f'{syn_str} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        if syn_type == 'real':
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='s', color='black', linestyle='--', linewidth=2, label='Baseline')
        else:
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='o', label=label)
    axes[1].set_xlabel('$\\rho$', fontsize=18)
    axes[1].set_ylabel(f'Covariance({fair_constr})', fontsize=18)
    # axes[1].set_title('Covariance', fontsize=18)
    axes[1].set_xticks(x_data)
    axes[1].tick_params(axis='x', rotation=45, labelsize=16)
    axes[1].tick_params(axis='y', labelsize=16)  
    axes[1].set_ylim(0, 0.5)

    # Plot for SPD
    if fair_constr == 'SP':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            syn_str = 'Synthetic Data 1' if syn_type == 'syn_1' else 'Synthetic Data 2'
            label = f'{syn_str} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            if syn_type == 'real':
                axes[2].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='s', color='black', linestyle='--', linewidth=2, label='Baseline')
            else:
                axes[2].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='o', label=label)
        axes[2].set_xlabel('$\\rho$', fontsize=18)
        axes[2].set_ylabel('|SPD|', fontsize=18)
        # axes[2].set_title('SPD', fontsize=18)
        axes[2].set_xticks(x_data)
        axes[2].tick_params(axis='x', rotation=45, labelsize=16)
        # axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SPD=0
        axes[2].tick_params(axis='y', labelsize=16) 
        axes[2].set_ylim(0, 1)

    # Plot for EO
    if fair_constr == 'EO':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            syn_str = 'Synthetic Data 1' if syn_type == 'syn_1' else 'Synthetic Data 2'
            label = f'{syn_str} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            if syn_type == 'real':
                axes[2].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='s', color='black', linestyle='--', linewidth=2, label='Baseline')
            else:
                axes[2].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='o', label=label)
        axes[2].set_xlabel('$\\rho$', fontsize=18)
        axes[2].set_ylabel('|EOD|', fontsize=18)
        # axes[2].set_title('EOD', fontsize=18)
        axes[2].set_xticks(x_data)
        axes[2].tick_params(axis='x', rotation=45, labelsize=16)
        # axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at EOD=0
        axes[2].tick_params(axis='y', labelsize=16) 
        axes[2].set_ylim(0, 1)

    # Custom legend order
    handles, labels = axes[0].get_legend_handles_labels()
    custom_order = ['Baseline', 'Synthetic Data 1 (100%)', 'Synthetic Data 2 (100%)', 'Synthetic Data 2 (10%)'] # , 'syn_2 (10%)'
    sorted_handles_labels = sorted(zip(handles, labels), key=lambda x: custom_order.index(x[1]))
    sorted_handles, sorted_labels = zip(*sorted_handles_labels)

    # Add a single legend at the bottom of the figure
    plt.subplots_adjust(bottom=0.2)
    fig.legend(sorted_handles, sorted_labels, loc='upper center', bbox_to_anchor=(0.5, 0.1), ncol=4, fontsize=16) # , frameon=False

    # Adjust layout and show the plot
    # plt.tight_layout()
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.show()

    # Save the figure
    # fig.savefig(f'plots\\linechart_new_real_syn1_syn2_{dataset}_{fair_constr}.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'plots\\DP-CTGAN_real_syn1_syn2_{dataset}_{fair_constr}_homo.png', dpi=300, bbox_inches='tight')
    # fig.savefig(f'plots\\DP-CTGAN_real_syn1_syn2_{dataset}_{fair_constr}_hetero_a{alpha}.png', dpi=300, bbox_inches='tight')


def plot_linechart_var_rho_o_comp_real_syn1_syn2_corr():
    fair_constr = 'SP' # 'SP' or 'EO'
    dataset = 'Dutch' # 'Law' or 'Dutch'

    # Retrieve data and convert columns to numeric where applicable
    df = sqlscript.select_linechart_var_rho_o_comp_real_syn1_syn2_corr()
    # df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # Set x-axis data for all plots (rho_o as string for labels)
    x_data = df['rho_o'].astype(str).unique()

    # Plot for Overall Accuracy
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        if syn_type == 'real':
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='o', label=label)
    axes[0].set_xlabel('$\\rho_o$', fontsize=14)
    axes[0].set_ylabel('Overall Accuracy (%)', fontsize=14)
    axes[0].set_title('Accuracy', fontsize=16)
    axes[0].set_xticks(x_data)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylim(0, 100)

    # Plot for Covariance
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        if syn_type == 'real':
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='o', label=label)
    axes[1].set_xlabel('$\\rho_o$', fontsize=14)
    axes[1].set_ylabel('Covariance', fontsize=14)
    axes[1].set_title('Covariance', fontsize=16)
    axes[1].set_xticks(x_data)
    axes[1].tick_params(axis='x', rotation=45)

    # Plot for Correlation
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        if syn_type == 'real':
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_corr'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_corr'], marker='o', label=label)
    axes[2].set_xlabel('$\\rho_o$', fontsize=14)
    axes[2].set_ylabel('Correlation', fontsize=14)
    axes[2].set_title('Correlation', fontsize=16)
    axes[2].set_xticks(x_data)
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at Corr=0
    axes[2].set_ylim(-1, 1)

    # Plot for SPD
    if fair_constr == 'SP':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            if syn_type == 'real':
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
            else:
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='o', label=label)
        axes[3].set_xlabel('$\\rho_o$', fontsize=14)
        axes[3].set_ylabel('SPD', fontsize=14)
        axes[3].set_title('SPD', fontsize=16)
        axes[3].set_xticks(x_data)
        axes[3].tick_params(axis='x', rotation=45)
        # axes[3].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SPD=0
        axes[3].set_ylim(0, 1)

    # Plot for EO
    if fair_constr == 'EO':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            if syn_type == 'real':
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
            else:
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='o', label=label)
        axes[3].set_xlabel('$\\rho_o$', fontsize=14)
        axes[3].set_ylabel('EOD', fontsize=14)
        axes[3].set_title('EOD', fontsize=16)
        axes[3].set_xticks(x_data)
        axes[3].tick_params(axis='x', rotation=45)
        axes[3].set_ylim(0, 1)

    # Custom legend order
    handles, labels = axes[0].get_legend_handles_labels()
    custom_order = ['real', 'syn_1 (100%)', 'syn_2 (100%)', 'syn_2 (10%)']
    sorted_handles_labels = sorted(zip(handles, labels), key=lambda x: custom_order.index(x[1]))
    sorted_handles, sorted_labels = zip(*sorted_handles_labels)

    # Add legend
    for ax in axes:
        # ax.legend(title='dataset_type')
        ax.legend(sorted_handles, sorted_labels, title='dataset_type')

    fig.suptitle(f'{dataset}, {fair_constr}', fontsize=18)

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(f'plots\\linechart_new_real_syn1_syn2_corr_{dataset}_{fair_constr}.png', dpi=300)

def plot_linechart_var_rho_o_comp_real_syn1_syn2_corr_10():
    fair_constr = 'SP' # 'SP' or 'EO'
    dataset = 'Law' # 'Law' or 'Dutch'

    # Retrieve data and convert columns to numeric where applicable
    df = sqlscript.select_linechart_var_rho_o_comp_real_syn1_syn2_corr_10()
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # Set x-axis data for all plots (rho_o as string for labels)
    x_data = df['rho_o'].astype(str).unique()
    color_map = {'real': 'black', 'syn_1 (100%)': 'orange', 'syn_1 (10%)': 'red', 'syn_2 (10%)': 'tab:blue'}

    # Plot for Overall Accuracy
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        line_color = color_map[label]
        if syn_type == 'real':
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='o', color=line_color, label=label)
    axes[0].set_xlabel('$\\rho_o$', fontsize=14)
    axes[0].set_ylabel('Overall Accuracy (%)', fontsize=14)
    axes[0].set_title('Accuracy', fontsize=16)
    axes[0].set_xticks(x_data)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylim(0, 100)

    # Plot for Covariance
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        line_color = color_map[label]
        if syn_type == 'real':
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='o', color=line_color, label=label)
    axes[1].set_xlabel('$\\rho_o$', fontsize=14)
    axes[1].set_ylabel('Covariance', fontsize=14)
    axes[1].set_title('Covariance', fontsize=16)
    axes[1].set_xticks(x_data)
    axes[1].tick_params(axis='x', rotation=45)

    # Plot for Correlation
    for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
        label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
        line_color = color_map[label]
        if syn_type == 'real':
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_corr'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
        else:
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_corr'], marker='o', color=line_color, label=label)
    axes[2].set_xlabel('$\\rho_o$', fontsize=14)
    axes[2].set_ylabel('Correlation', fontsize=14)
    axes[2].set_title('Correlation', fontsize=16)
    axes[2].set_xticks(x_data)
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at Corr=0
    axes[2].set_ylim(-1, 1)

    # Plot for SPD
    if fair_constr == 'SP':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            line_color = color_map[label]
            if syn_type == 'real':
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
            else:
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='o', color=line_color, label=label)
        axes[3].set_xlabel('$\\rho_o$', fontsize=14)
        axes[3].set_ylabel('SPD', fontsize=14)
        axes[3].set_title('SPD', fontsize=16)
        axes[3].set_xticks(x_data)
        axes[3].tick_params(axis='x', rotation=45)
        # axes[3].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SPD=0
        axes[3].set_ylim(0, 1)

    # Plot for EO
    if fair_constr == 'EO':
        for (ptg, syn_type), group_data in df.groupby(['ptg', 'ds_training_type']):
            label = f'{syn_type} ({ptg})' if syn_type != 'real' else f'{syn_type}'
            line_color = color_map[label]
            if syn_type == 'real':
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='s', color='black', linestyle='--', linewidth=2, label=label)
            else:
                axes[3].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='o', color=line_color, label=label)
        axes[3].set_xlabel('$\\rho_o$', fontsize=14)
        axes[3].set_ylabel('EOD', fontsize=14)
        axes[3].set_title('EOD', fontsize=16)
        axes[3].set_xticks(x_data)
        axes[3].tick_params(axis='x', rotation=45)
        # axes[3].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at EOD=0
        axes[3].set_ylim(0, 1)

    # Custom legend order
    handles, labels = axes[0].get_legend_handles_labels()
    custom_order = ['real', 'syn_1 (100%)', 'syn_1 (10%)', 'syn_2 (10%)']
    sorted_handles_labels = sorted(zip(handles, labels), key=lambda x: custom_order.index(x[1]))
    sorted_handles, sorted_labels = zip(*sorted_handles_labels)

    # Add legend
    for ax in axes:
        ax.legend(sorted_handles, sorted_labels, title='dataset_type')

    fig.suptitle(f'{dataset}, {fair_constr}, syn_1(10%)', fontsize=18)

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(f'plots\\linechart_new_real_syn1_syn2_corr_10%_{dataset}_{fair_constr}.png', dpi=300)


def plot_linechart_var_rho_o_comp_real_syn1():
    fair_constr = 'EO' # 'SP' or 'EO'
    dataset = 'Dutch' # 'Law' or 'Dutch'
    size = 'full(100%)' # 'full(100%)' or 'small(10%)'

    # Retrieve data and convert columns to numeric where applicable
    df = sqlscript.select_linechart_var_rho_o_comp_real_syn1()
    # df['rho_s'] = pd.to_numeric(df['rho_s'], errors='coerce')
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Set x-axis data for all plots (rho_o as string for labels)
    x_data = df['rho_o'].astype(str).unique()

    # Plot for Overall Accuracy
    for syn_type, group_data in df.groupby('ds_training_type'):
        axes[0].plot(group_data['rho_o'].astype(str), group_data['te_overall_acc'], marker='o', label=f'{syn_type}')
    axes[0].set_xlabel('$\\rho_o$', fontsize=14)
    axes[0].set_ylabel('Overall Accuracy (%)', fontsize=14)
    axes[0].set_title('Accuracy', fontsize=16)
    axes[0].set_xticks(x_data)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylim(0, 100)

    # Plot for Covariance
    for syn_type, group_data in df.groupby('ds_training_type'):
        axes[1].plot(group_data['rho_o'].astype(str), group_data['te_cov'], marker='o', label=f'{syn_type}')
    axes[1].set_xlabel('$\\rho_o$', fontsize=14)
    axes[1].set_ylabel('Covariance', fontsize=14)
    axes[1].set_title('Covariance', fontsize=16)
    axes[1].set_xticks(x_data)
    axes[1].tick_params(axis='x', rotation=45)

    # Plot for SPD
    if fair_constr == 'SP':
        for syn_type, group_data in df.groupby('ds_training_type'):
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_SP'], marker='o', label=f'{syn_type}')
        axes[2].set_xlabel('$\\rho_o$', fontsize=14)
        axes[2].set_ylabel('SPD', fontsize=14)
        axes[2].set_title('SPD', fontsize=16)
        axes[2].set_xticks(x_data)
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at SPD=0

    # Plot for EO
    if fair_constr == 'EO':
        for syn_type, group_data in df.groupby('ds_training_type'):
            axes[2].plot(group_data['rho_o'].astype(str), group_data['te_EO'], marker='o', label=f'{syn_type}')
        axes[2].set_xlabel('$\\rho_o$', fontsize=14)
        axes[2].set_ylabel('EOD', fontsize=14)
        axes[2].set_title('EOD', fontsize=16)
        axes[2].set_xticks(x_data)
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].axhline(0, color='gray', linestyle='--')  # Add a gray horizontal line at EOD=0

    # Add legend
    for ax in axes:
        ax.legend(title='ds_type')

    fig.suptitle(f'{dataset}, {fair_constr}, {size}', fontsize=18)

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(f'plots\\linechart_real_syn1_{dataset}_{fair_constr}_{size}.png', dpi=300)


def plot_linechart_var_rho_o_comp_syn_2():
    
    df = sqlscript.select_linechart_var_rho_o_comp_syn_2()
    df['rho_o'] = pd.to_numeric(df['rho_o'], errors='coerce')  # Ensure rho_o is numeric

    # Create a 1x3 subplot layout for Accuracy, Covariance, and SPD
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Convert rho_o to string for cleaner x-axis labels in plots
    x_data = df['rho_o'].astype(str).unique()  # Unique rho_o values for x-axis

    # Define line plotting function for reusability
    def plot_lines(ax, y_column, title, ylabel):
        # Plot line for syn_1
        syn1_data = df[df['ds_training_type'] == 'syn_1']
        ax.plot(syn1_data['rho_o'].astype(str), syn1_data[y_column], marker='s', color='black', linestyle='--', linewidth=2, label='baseline (syn_1)')

        # Plot lines for syn_2 with different epochs
        for epoch in df[df['ds_training_type'] == 'syn_2']['epoch'].unique():
            syn2_data = df[(df['ds_training_type'] == 'syn_2') & (df['epoch'] == epoch)]
            ax.plot(syn2_data['rho_o'].astype(str), syn2_data[y_column], marker='o', label=f'syn_2; epoch={epoch}')

        # Set labels and title
        ax.set_xlabel('$\\rho_o$')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend() # title='ds_training_type'
        # ax.grid(True)
        ax.set_xticks(x_data)
        ax.tick_params(axis='x', rotation=45)

    # Plot each subplot for te_overall_acc, te_cov, and te_SP
    plot_lines(axes[0], 'te_overall_acc', 'Accuracy', 'Overall Accuracy (%)')
    plot_lines(axes[1], 'te_cov', 'Covariance', 'Covariance')
    plot_lines(axes[2], 'te_SP', 'SPD', 'SPD')

    # Add a horizontal line at 0 for SPD as in previous example
    axes[2].axhline(0, color='gray', linestyle='--')

    batch_size = 1024
    fig.suptitle(f'CTGAN (batch_size = {batch_size})', fontsize=16)

    # Adjust layout and display the plot
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(f'plots/linechart_var_rho_o_comp_syn_2_CTGAN_bs_{batch_size}.png', dpi=300)



def main():
    plot_linechart_var_rho_o_comp_real_syn1_syn2()
    # plot_linechart_var_rho_o_comp_real_syn1_syn2_corr()
    # plot_linechart_var_rho_o_comp_real_syn1_syn2_corr_10()


    # plot_tradeoff_constr_equal()
    # plot_tradeoff_constr_equal_syn_test()
    # plot_tradeoff_lambda_i_syn_test()
    # plot_tradeoff_constr_comb()
    # plot_tradeoff_constr_comb_full() # common used
    # plot_max_min_gap_comb_full()
    # plot_dataset_comb_Ns()
    # plot_linechart_client_hetero()
    # plot_linechart_var_rho_o()
    # plot_linechart_var_rho_o_comp_real_syn1_syn2()
    # plot_linechart_var_rho_o_comp_real_syn1()
    # plot_linechart_var_rho_o_comp_syn_2()
    

if __name__ == '__main__':
    main()



