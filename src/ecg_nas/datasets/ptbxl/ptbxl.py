# Create a dataset from the PTB-XL dataset.
import pandas as pd
import numpy as np
import wfdb
import ast
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import seaborn as sns


def load_raw_data(df, sampling_rate, path):
    """
    Load raw data from PTB-XL dataset."""
    if sampling_rate == 100:
        data = [wfdb.rdsamp(path+f) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(path+f) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data

def aggregate_diagnostic(y_dic, agg_df):
    """Aggregates data with diagnostic superclasses"""
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            tmp.append(agg_df.loc[key].diagnostic_class)
    return list(set(tmp))

def aggregate_diagnostic_multi_class(y_dic, agg_df):
    """Aggregates data with highest confidence superclass"""
    max_confidence = 0
    best_class = None
    for key, value in y_dic.items():
        if key in agg_df.index:
            if value > max_confidence:
                max_confidence = value
                best_class = agg_df.loc[key].diagnostic_class
    return best_class

def filter_nones(config, X, Y):
    """
    For multi-class, there are samples with None as a label.
    None indicates that the ECG sample is for form/rhythm and not scp codes.
    This function filters out samples where 'diagnostic_superclass' is None,
    applies an optional sex filter, and filters out samples with BMI of 30 or higher.
    
    The BMI is computed using:
        BMI = weight / ((height / 100) ** 2)
    where height is in centimeters and weight is in kilograms.
    
    Returns the filtered X and Y along with a mapping from new indices to old indices.
    """
    # Filter based on diagnostic_superclass presence.
    base_mask = Y['diagnostic_superclass'].apply(lambda classification: classification is not None)
    
    # Apply sex-based filtering based on the config.
    if config["sex"] == "both":
        mask = base_mask
    elif config["sex"] == "male":
        mask = base_mask & (Y["sex"] == 0)
    elif config["sex"] == "female":
        mask = base_mask & (Y["sex"] == 1)
    else:
        mask = base_mask  # If sex is not specified properly, just use base_mask.
    
    # Compute the BMI for each sample.
    bmi = Y["weight"] / ((Y["height"] / 100) ** 2)
    
    
    
    # Update mask to include only samples with BMI below 30 based on config.
    if config["bmi"] == "all":
        mask = mask
    elif config["bmi"] == "underweight":
        mask = mask & bmi.notnull()
        mask = mask & (bmi < 18)
    elif config["bmi"] == "normal":
        mask = mask & bmi.notnull()
        mask = mask & (bmi >= 18) & (bmi < 30)
    elif config["bmi"] == "overweight":
        mask = mask & bmi.notnull()
        mask = mask & (bmi >= 30)
    else:
        print("Not valid BMI")
        return
    
    # Filter X and Y based on the final mask.
    filtered_X = X[mask.values]  # ensure mask is a boolean array
    filtered_Y = Y.iloc[np.where(mask)[0]]
    
    # Create a mapping from original indices to new indices.
    old_positions = np.where(mask)[0]
    new_positions = range(len(old_positions))
    old_to_new_mapping = {old: new for old, new in zip(old_positions, new_positions)}
    
    return filtered_X, filtered_Y, old_to_new_mapping
    

def plot(x, y, x_index, ecg_id, save_path="ecg_plot_check.png", lead= 10):
    """
    Plot the given sample from ecg_id
    """
    ncols = 1
    nrows = 1
    fig = Figure(figsize=(18, nrows * 3))
    canvas = FigureCanvas(fig)

    ax = fig.add_subplot(nrows, ncols, 1)

    if x.ndim == 2:
        ecg_signal = x[x_index, :]
    elif x.ndim == 3:
        ecg_signal = x[x_index, :, lead]
    else:
        raise ValueError("Unexpected shape for x. Expected 2D or 3D array.")
    
    ax.plot(ecg_signal)
    try:
        label = y.loc[ecg_id, "diagnostic_superclass"]
    except KeyError:
        label = "Unknown"
        
    ax.set_title(f"ID: {ecg_id} || Class: {label} || IDX: {x_index}", fontsize=12)
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Amplitude", fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=8)

    fig.tight_layout()

    canvas.print_png(save_path)
    print("Plot saved as", save_path)

def ecg_to_x(x,y):
    x_index = [y.index.get_loc(ecg_id) for ecg_id in y.index if ecg_id in y.index]
    ecg_ids = [ecg_id for ecg_id in y.index]
    ecg_to_x = dict(zip(ecg_ids, x_index))
    return ecg_to_x


def load_ptbxl_data(config, classification = "multi-class", path="/home/cahoimes/Projects/ecg_nas/data/ptbxl/", sampling_rate=100, test_fold=[10]):

    # Load and convert annotation data
    Y = pd.read_csv(path + 'ptbxl_database.csv', index_col = 'ecg_id')
    Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

    # Load raw signal data
    X = load_raw_data(Y, sampling_rate, path)

    # Load scp_statements.csv for diagnostic aggregation:
    agg_df = pd.read_csv(path+'scp_statements.csv', index_col = 0)
    agg_df = agg_df[agg_df.diagnostic == 1]

        
    # Apply diagnostic superclass  (multi-class)
    if classification == "multi-class" or classification == "notvnormal":
        Y['diagnostic_superclass'] = Y.scp_codes.apply(lambda codes: aggregate_diagnostic_multi_class(codes, agg_df))
    elif classification == "multi-label":
        Y['diagnostic_superclass'] = Y.scp_codes.apply(lambda codes: aggregate_diagnostic(codes, agg_df))
        # Y['diagnostic_superclass_len'] = Y['diagnostic_superclass'].apply(len)
    else:
        print("Classification type not supported")

    print("\n\n------------------ORIGINAL DATA------------------\n")
    print(f"X shape: {X.shape}") 
    print(f"Y Shape: {Y.shape}")
    print("\n---------------------------------------------------\n\n")

    to_x = ecg_to_x(X, Y)
    # TODO: Filtering out NONES for now
    # X_filtered, Y_filtered = filter_nones(X, Y)
    # X_filtered, Y_filtered, index_mapping = filter_nones(X, Y)

    # TODO: LATER TURN INTO A TEST TO ENSURE PLOTS ARE ALIGNED
    # plot(X_filtered, Y_filtered, 16558, 16589)
    
    return X, Y, to_x


def kfold_cross(X, Y, kval: list, ktest: list = [10], classification: str = "multi-class", diagnostic_class: str = "diagnostic_superclass"):
    """
    X = X raw data
    Y = Y labels
    kval is the list of validation, directly related to diagnostic superclass. Should include 9, and potentially one other
    ktest is the list of test folds, ALWAYS 10 as recommended by paper"""
    not_in_train = kval + ktest
    X_train = X[np.where(~Y.strat_fold.isin(not_in_train))]
    y_train = Y[~Y.strat_fold.isin(not_in_train)].diagnostic_superclass

    X_val = X[np.where(Y.strat_fold.isin(kval))]
    y_val = Y[Y.strat_fold.isin(kval)].diagnostic_superclass

    X_test = X[np.where(Y.strat_fold.isin(ktest))]
    y_test = Y[Y.strat_fold.isin(ktest)].diagnostic_superclass
    print("\n\n ----------------\n")
    print("Original lengths:")
    print("X_train:", len(X_train))
    print("y_train:", len(y_train))
    print("X_val:", len(X_val))
    print("y_val:", len(y_val))
    print("X_test:", len(X_test))
    print("y_test:", len(y_test))
    print("----------------\n\n")

    # TODO: Add implementation for filtering, and be sure to add nones
    # x_train_filtered, y_train_filtered = filter_nones(X_train, y_train)
    # x_test_filtered, y_test_filtered = filter_nones(X_test, y_test)
    # x_val_filtered, y_val_filtered = filter_nones(X_val, y_val)

    # print("Filtered lengths:")
    # print("x_train_filtered:", len(x_train_filtered))
    # print("y_train_filtered:", len(y_train_filtered))
    # print("x_val_filtered:", len(x_val_filtered))
    # print("y_val_filtered:", len(y_val_filtered))
    # print("x_test_filtered:", len(x_test_filtered))
    # print("y_test_filtered:", len(y_test_filtered))

    if classification == "multi-label":
        arr_train, arr_val, arr_test = [], [], []
        for list_one in X_train:
            for classif in list_one:
                arr_train.append(str(classif))
        for list_one in y_val:
            for classif in list_one:
                arr_val.append(str(classif))
        for list_one in y_test:
            for classif in list_one:
                arr_test.append(str(classif))
        y_train_series = pd.Series(arr_train)
        y_val_series = pd.Series(arr_val)
        y_test_series = pd.Series(arr_test)
    elif classification == "multi-class":
        y_train_series = pd.Series(y_train)
        y_val_series = pd.Series(y_val)
        y_test_series = pd.Series(y_test)
    else:
        print("Classification type not supported")
        return

    # Compute counts and percentages
    train_counts = y_train_series.value_counts()
    val_counts = y_val_series.value_counts()
    test_counts = y_test_series.value_counts()

    train_perc = train_counts / train_counts.sum() * 100
    val_perc = val_counts / val_counts.sum() * 100
    test_perc = test_counts / test_counts.sum() * 100

    # Create a Figure with 1 row and 3 columns for train, validation, and test distributions.
    fig = Figure(figsize=(18, 6))
    canvas = FigureCanvas(fig)

    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)

    # Plot the training distribution as a bar chart.
    bars_train = ax1.bar(train_perc.index, train_perc.values)
    ax1.set_title('Percentage Distribution in y_train')
    ax1.set_xlabel('Diagnostic Superclass')
    ax1.set_ylabel('Percentage (%)')
    ax1.tick_params(axis='x', rotation=45)
    for bar in bars_train:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height, f'{height:.1f}%', 
                 ha='center', va='bottom', fontsize=9)

    # Plot the validation distribution as a bar chart.
    bars_val = ax2.bar(val_perc.index, val_perc.values)
    ax2.set_title('Percentage Distribution in y_val')
    ax2.set_xlabel('Diagnostic Superclass')
    ax2.set_ylabel('Percentage (%)')
    ax2.tick_params(axis='x', rotation=45)
    for bar in bars_val:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height, f'{height:.1f}%', 
                 ha='center', va='bottom', fontsize=9)

    # Plot the test distribution as a bar chart.
    bars_test = ax3.bar(test_perc.index, test_perc.values)
    ax3.set_title('Percentage Distribution in y_test')
    ax3.set_xlabel('Diagnostic Superclass')
    ax3.set_ylabel('Percentage (%)')
    ax3.tick_params(axis='x', rotation=45)
    for bar in bars_test:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, height, f'{height:.1f}%', 
                 ha='center', va='bottom', fontsize=9)

    # Save the figure to a file with a filename that includes the classification type.
    canvas.print_png(f"distribution_{classification}.png")
    print(f"Plot saved to 'distribution_{classification}.png'.")

    # TODO: include filter implementation, only nones for now.
    return X_train, y_train, X_val, y_val, X_test, y_test

if __name__ == "__main__":
    load_ptbxl_data()
    