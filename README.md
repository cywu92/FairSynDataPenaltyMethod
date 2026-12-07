# A Bilevel Optimization Approach for Computing Synthetic Data to Mitigate Unfairness in Collaborative Machine Learning

This repo provides an implementation of the algorithm proposed in ***"A Bilevel Optimization Approach for Computing Synthetic Data to Mitigate Unfairness in Collaborative Machine Learning"***, published in *INFORMS Journal on Optimization*, 8(3), 2026. DOI: [10.1287/ijoo.2025.0091](https://doi.org/10.1287/ijoo.2025.0091).

In this implementation, all experimental results are recorded and stored in a MySQL database. Users who wish to run this program must have MySQL installed locally and import the necessary table schemas. Please refer to the `DB_tableschema` directory for the table schemas needed to record experimental details. Additionally, you can configure the database connection by modifying the settings in `utils/db.py`. Below is an example of the MySQL database configuration:

```python
# MySQL database configuration in utils/db.py
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'fairfl',
}
```

## Codebase Structure

The codebase is organized as follows to support the development and evaluation of our method:

```
root
│
├── datasets
│ └── (Pre-split client-specific training data for use in our experiments)
├── DB_tableschema
│ └── (Contains database table schemas for recording experimental details)
├── mycodes
│ └── (Custom scripts and modules)
├── mydatasets
│ └── (Scripts and modules for dataset handling)
├── plots
│ └── (Contains images of the experimental results)
├── rawdata
│ └── (raw dataset files)
├── sdv-dev/
│   └── (Development folder for SDV-based synthetic data generation)
├── utils
│ └── (utility scripts and helper functions)
├── environment.yml
│ └── (conda environment specification)
├── generate_datasets.py
│ └── (Reads raw data, splits it per client requirements, and stores it in datasets for experiments)
├── main_FL.py
│   └── (Main execution script for federated learning experiments)
├── main.py
│ └── (main execution script)
├── plot_sqlscripts.py
│ └── (SQL scripts for plotting)
├── plot.py
│ └── (plot generation script)
├── README.md
│ └── (overview and instructions)
├── run_expts_FL.bat
│   └── (Batch file to run federated learning experiments on Windows)
└── run_expts.bat
    └── (Batch file to run standard experiments on Windows)
```

## Environment Setup

To set up the project environment with Conda, please follow these steps:

```
conda env create -f environment.yml
```

## Run Scripts

To execute the program, you can start it either from `main.py` (resp., `main_FL.py`) or use the `run_expts.bat` (resp., `run_expts_FL.bat`) batch file for Windows environments. The experiment parameters or settings can be modified in `mycodes/myParams.py`.

### Execution:

```
python main.py
```
or
```
./run_expts.bat
```

All parameters are adjusted in:
```
mycodes/myParams.py
```

### Output:
Upon execution, a log file will be generated in the `logs` directory. Additionally, experiment details are recorded in the corresponding MySQL tables.

Ensure your MySQL server is running and properly configured to receive data from the experiment.

## Experimental Results

Due to the extensive detail of our experimental processes, we provide only summarized results in the `plots` folder. These plots help readers quickly and clearly understand the outcomes of our experiments.

## Credits
This codebase incorporates elements inspired by and, in some cases, directly sourced from external projects. Specifically, we have used code snippets primarily for dataset processing from the following GitHub repository:

- **FairFate**: https://github.com/teresalazar13/FAIR-FATE

In addition, we adapted and fine-tuned the full algorithm implementations from:
- **CTGAN**: https://github.com/DAI-Lab/CTGAN
- **DP-CTGAN**: https://github.com/juliecious/CTGAN/tree/DP

We gratefully acknowledge the authors for making their processing tool available.
