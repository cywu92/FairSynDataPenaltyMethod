import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import time
from utils import loggingConfig, utils
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def get_column_plot_matplotlib(real_data, synthetic_data_1, synthetic_data_2, metadata, column_name, plot_type=None):
    """
    Create distribution plot comparing three datasets
    """
    # Check data type and set plot type
    sdtype = metadata.columns.get(column_name)['sdtype']
    if plot_type is None:
        if sdtype in ['datetime', 'numerical']:
            plot_type = 'distplot'
        elif sdtype in ['categorical', 'boolean']:
            plot_type = 'bar'
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Set background colors
    ax.set_facecolor('#f0f0f0')
    fig.patch.set_facecolor('white')
    
    if plot_type == 'distplot':
        # Get data
        real_column = real_data[column_name].dropna()
        synth1_column = synthetic_data_1[column_name].dropna()
        synth2_column = synthetic_data_2[column_name].dropna()
        
        # Calculate range
        min_val = min(real_column.min(), synth1_column.min(), synth2_column.min())
        max_val = max(real_column.max(), synth1_column.max(), synth2_column.max())
        x_range = np.linspace(min_val, max_val, 200)
        
        try:
            # Estimate density using KDE
            real_kde = stats.gaussian_kde(real_column, bw_method='scott')
            synth1_kde = stats.gaussian_kde(synth1_column, bw_method='scott')
            synth2_kde = stats.gaussian_kde(synth2_column, bw_method='scott')
            
            real_density = real_kde(x_range)
            synth1_density = synth1_kde(x_range)
            synth2_density = synth2_kde(x_range)
            
            # Plot filled areas with different colors
            ax.fill_between(x_range, real_density, alpha=0.4,
                        color='#FFD700', label='Real')

            ax.fill_between(x_range, synth1_density, alpha=0.4,
                        color='#87CEEB', label='Synthetic 1')
            
            ax.fill_between(x_range, synth2_density, alpha=0.3,
                        color='#FF69B4', label='Synthetic 2')
            
            # Calculate statistics
            real_mean = real_column.mean()
            synth1_mean = synth1_column.mean()
            synth2_mean = synth2_column.mean()
            
            # Add legend with mean values
            legend_text = [
                f'Real: μ={real_mean:.2f}',
                f'Synthetic 1: μ={synth1_mean:.2f}',
                f'Synthetic 2: μ={synth2_mean:.2f}'
            ]
            ax.legend(title='\n'.join(legend_text), 
                     loc='upper right',
                     bbox_to_anchor=(1, 1),
                     bbox_transform=ax.transAxes,
                     frameon=True,
                     fancybox=True)
            
        except Exception as e:
            print(f"KDE estimation failed: {str(e)}")
            # Fallback to histogram if KDE fails
            ax.hist(real_column, bins=50, alpha=0.4, density=True,
                color='#FFD700', label='Real')
            ax.hist(synth1_column, bins=50, alpha=0.4, density=True,
                color='#87CEEB', label='Synthetic 1')
            ax.hist(synth2_column, bins=50, alpha=0.3, density=True,
                color='#FF69B4', label='Synthetic 2')
    
    elif plot_type == 'bar':
        # Calculate frequencies
        real_counts = real_data[column_name].value_counts(normalize=True)
        synth1_counts = synthetic_data_1[column_name].value_counts(normalize=True)
        synth2_counts = synthetic_data_2[column_name].value_counts(normalize=True)
        
        # Get all unique categories
        all_categories = sorted(set(real_counts.index) | 
                              set(synth1_counts.index) | 
                              set(synth2_counts.index))
        x = np.arange(len(all_categories))
        width = 0.25  # Reduced width to accommodate three bars
        
        # Create bars with hatching for better visibility
        ax.bar(x - width, 
            [real_counts.get(cat, 0) for cat in all_categories],
            width, 
            label='Real',
            color='#FFD700',
            alpha=0.8)
        ax.bar(x, 
            [synth1_counts.get(cat, 0) for cat in all_categories],
            width,
            label='Synthetic 1',
            color='#87CEEB',
            alpha=0.8,
            hatch='//')
        ax.bar(x + width,
            [synth2_counts.get(cat, 0) for cat in all_categories],
            width,
            label='Synthetic 2',
            color='#FF69B4',
            alpha=0.8,
            hatch='\\\\')
        
        # Customize x-axis
        ax.set_xticks(x)
        ax.set_xticklabels(all_categories, rotation=0)
        
        # Add percentage labels on top of bars
        def add_value_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height,
                       f'{height:.1%}',
                       ha='center', va='bottom')
        
        # Get bar containers and add labels
        bars = ax.containers
        for bar_container in bars:
            add_value_labels(bar_container)
        
        # Add legend
        ax.legend(loc='upper right')

    # Common settings
    ax.set_title(f'Column: \'{column_name}\'',
                pad=20, fontsize=20)
    ax.set_xlabel('Value', fontsize=14)
    ax.set_ylabel('Frequency', fontsize=14)
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    return fig


def plot_all_columns_fig(mainid, init_num, client_id, image_files, dir_name, alg_params):
    """
    Create full figure with single main title
    """
    y_subplots = 3
    x_subplots = 4
    
    # Create main figure
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    fig = plt.figure(figsize=(24, 24), facecolor='white')

    # Remove outer frame
    # fig.patch.set_visible(False)
    fig.patch.set_facecolor('white')
    fig.patch.set_alpha(1.0)
    
    # Add title inside the figure area
    fig.suptitle(f'Real vs Synthetic 1 & 2 Data Distribution Comparison - Client {client_id}, $\\rho_o$ = {alg_params.rho_o}',
                fontsize=20,
                # fontweight='bold',
                y=0.95)
    
    gs = fig.add_gridspec(y_subplots, x_subplots)
    # Force white background on the outer plot area
    rect = fig.patch
    rect.set_facecolor('white')
    rect.set_alpha(1.0)
    
    # Make sure we don't exceed the subplot grid
    if len(image_files) > x_subplots * y_subplots:
        image_files = image_files[:x_subplots * y_subplots]

    # Plot images
    for idx, image_file in enumerate(image_files):
        row = idx // x_subplots
        col = idx % x_subplots
        
        ax = fig.add_subplot(gs[row, col])
        img = mpimg.imread(image_file)
        ax.imshow(img)
        ax.axis('off')

    # Adjust layout
    plt.tight_layout()

    # Adjust layout with space for title
    plt.subplots_adjust(
        left=0.02,      
        right=0.98,     
        top=0.92,       
        bottom=0.02,    
        wspace=0.05,    
        hspace=0.15     
    )

    # Save the figure
    plt.show(block=False)
    time.sleep(1)
    plt.draw()
    plt.savefig(
        f'{dir_name}/cols_plot_mainid_{mainid}_num_{init_num}_c_{client_id}.png',
        dpi=300,
        bbox_inches='tight',
        pad_inches=0.1, # 0.5
        facecolor='white', 
        edgecolor='white', 
        transparent=False  
    )
    
    plt.close(fig)

def plot_column_figs(mainid, init_num, client_id, real_data, synthetic_data_1, synthetic_data_2, metadata, alg_params):

    dir_name = f'ctgan_col_plots/mainid_{mainid}_num_{init_num}'
    utils.mkdir(dir_name)
    sub_dir_name = f'{dir_name}/mainid_{mainid}_num_{init_num}_c_{client_id}'
    utils.mkdir(sub_dir_name)

    image_files  = []
    for col_idx, column_name in enumerate(synthetic_data_1.columns, 1):

        plot_name = f'{col_idx}_{column_name}_mainid_{mainid}_num_{init_num}_c_{client_id}.png'
        plot_full_dir = f'{sub_dir_name}/{plot_name}'
        image_files.append(plot_full_dir)

        # CTGAN built-in plot (too slow when save to static images)
        # fig = get_column_plot(
        #     real_data=synthetic_data_1,
        #     synthetic_data=synthetic_data_2,
        #     metadata=metadata,
        #     column_name=column_name,
        #     # plot_type='displot' # 'displot', 'bar'
        # )
        # fig.show()
        # fig.write_image(plot_full_dir)

        # use matplotlib to save the figure
        fig = get_column_plot_matplotlib(
            real_data=real_data,
            synthetic_data_1=synthetic_data_1,
            synthetic_data_2=synthetic_data_2,
            metadata=metadata,
            column_name=column_name,
            # plot_type='displot' # 'displot', 'bar'
        )

        # Save the figure
        fig.savefig(plot_full_dir, bbox_inches='tight', dpi=300)
        plt.close(fig) 

    # Arrange all column plots in a single image
    plot_all_columns_fig(mainid, init_num, client_id, image_files, dir_name, alg_params)