import numpy as np
import torch
import copy
from itertools import chain
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as pl
import torch
import torch
import logging
from venv import create
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from time import perf_counter
import torch.nn as nn
import torch.nn.functional as F
from functorch import make_functional_with_buffers, vmap, grad
from dataclasses import dataclass, field
from typing import List, Optional
import torch.optim as optim
from torch.utils.data import DataLoader
from ecg_nas.datasets.datasets import get_ptbxl_data
from ecg_nas.datasets.ptbxl.ptbxl import kfold_cross, ecg_to_x, filter_nones
from ecg_nas.models.simple_cnn import LitSimple1DCNN, Simple1DCNN
from ecg_nas.models.baseline import MobileNetV2
from ecg_nas.loss.focal_loss import FocalLoss
from ecg_nas.loss.focal_loss_a_g import FocalLossAdaptive
from ecg_nas.loss.class_balanced import ClassBalancedLoss
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.utils import shuffle
print("GPU Available", torch.cuda.is_available())
print("Current Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

# Mostly normals, abnormals, general trend that look bad.
# Try normalizing layers in baseline
# Try normalizing entire dataset, mean and standard deviation for whole training fold, model gradients stay in bound
# With 50% accuracy, likely the data
# Try multi label, using confidence from scores in n by 5. Use nn.CrossEntropyLoss
# BMIs would be good, LOOK at below and above 30 or 35. A BMI over may have bad electrical conduction, look at this population seperately 18-30 good sensitivity and specificty
# non linear decrease in amplitude
# look at those under 18

def fold_class_weights(train_loader, labels, counts_per_label):
    """Get class weights"""
    n_samples = len(train_loader)
    n_classes = len(labels)
    counts =  counts_per_label # number of examples per class
    class_weights = [
        n_samples / (n_classes * counts[l]) if counts[l] > 0 else 1 for l in labels
    ]
    return class_weights


def create_loss_function(model, loss_function, loss_params):
    """Load/create loss function"""
    if model == "Simple1DCNN" or model == "baseline":
        if loss_function == "bce":
            return nn.BCEWithLogitsLoss(**loss_params)  # Pass class weights here
        elif loss_function == "focal_loss":
            return FocalLoss(**loss_params)  # Pass class weights if supported
        elif loss_function == "focal_loss_adaptive":
            return FocalLossAdaptive(**loss_params)
        elif loss_function == "class_balanced":
            return ClassBalancedLoss(**loss_params)  # Pass class weights here
        elif loss_function == "cross_entropy":
            return nn.CrossEntropyLoss(**loss_params)
        else:
            raise ValueError(f"Unknown loss function: {loss_function}")
    else:
        raise ValueError("Invalid model name provided.")
    

def create_model(config, model, model_params):
    """Load/create model"""
    if model == "Simple1DCNN":
        if model_params:
            return Simple1DCNN(**model_params)
        else:
            return Simple1DCNN()
    elif model == "baseline":
        if (model_params) and (config["gsnr"] is True):
            return MobileNetV2(**model_params, track_running_stats = False)
        elif model_params:
            return MobileNetV2(**model_params, track_running_stats = True)
        else:
            return MobileNetV2()
    # elif training_params.model == "ConvNext":
    #    return ConvNext(training_params.model_params)
    else:
        raise ValueError("Invalid model name provided.")
    
def create_optimizer(model, optimizer, optimizer_params):
    """load/create optimizer"""
    if optimizer == "adam":
        if optimizer_params:
            return optim.Adam(model.parameters(), **optimizer_params)
        else:
            return optim.Adam(model.parameters())
    elif optimizer == "sgd":
        if optimizer_params:
            return optim.SGD(model.parameters(), **optimizer_params)
        else:
            return optim.SGD(model.parameters())
    else:
        raise ValueError("Invalid optimizer name provided.")

# TODO: Add a test to ensure metrics are correct
def calculate_metrics(y_pred, y_true):
    # generally add validation and training metrics accuracies are close, typically good at generalizing
    """
    Compute metrics: TO COMPLETE
    """
    if y_true.dim() > 1:
        y_true = y_true.view(-1)
    
    # Get predicted class labels (by taking the argmax)
    y_pred_labels = y_pred.argmax(dim=1)
    
    # Convert torch tensors to numpy arrays for scikit-learn.
    y_true_np = y_true.cpu().numpy()
    y_pred_labels_np = y_pred_labels.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()  # predicted probabilities
    
    # Compute classification metrics.
    accuracy = accuracy_score(y_true_np, y_pred_labels_np)
    precision = precision_score(y_true_np, y_pred_labels_np, average='macro', zero_division=0)
    recall = recall_score(y_true_np, y_pred_labels_np, average='macro', zero_division=0)
    f1 = f1_score(y_true_np, y_pred_labels_np, average='macro', zero_division=0)
    
    # Compute ROC AUC. For multi-class, we use "ovr" (one-vs-rest) strategy.
    try:
        if len(set(y_true_np)) > 2:
            auc = roc_auc_score(y_true_np, y_pred_np, multi_class='ovr', average='macro')
        else:
            # For binary classification, assume positive class is index 1.
            auc = roc_auc_score(y_true_np, y_pred_np[:, 1])
    except Exception as e:
        # If there is an error (e.g., not all classes are present), we set AUC to None.
        auc = None
        
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "auc": auc
    }
    
    return metrics


def compute_gradient_snr(model, inputs, labels, criterion, epsilon=1e-10):
    fmodel, params, buffers = make_functional_with_buffers(model)
    def model_loss(params, buffers, single_input, single_label):
  
        out = fmodel(params, buffers, single_input.unsqueeze(0))
        # If the model returns a tuple, assume the first element is what we need.
        if isinstance(out, tuple):
            out = out[0]
        return criterion(out, single_label.unsqueeze(0))
    per_sample_grad_fn = vmap(grad(model_loss), in_dims=(None, None, 0, 0))
    per_sample_grads = per_sample_grad_fn(params, buffers, inputs, labels)
    
    flat_grads = []
    batch_size = inputs.shape[0]
    for g in per_sample_grads:
        
        flat_grads.append(g.reshape(batch_size, -1))
    
    per_sample_gradients = torch.cat(flat_grads, dim=1)  # shape: (batch_size, total_parameters)
    avg_grad = per_sample_gradients.mean(dim=0)  # shape: (total_parameters,)
    signal = torch.norm(avg_grad)**2  # squared norm
    noise = per_sample_gradients.var(dim=0).sum()
    
    gsnr = signal / (noise + epsilon)
    return gsnr.item()





# Create custom dataloader
class ECGDataset(torch.utils.data.Dataset):
    """Save Dataset for X and Y."""
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
def train_model_on_fold(config, fold, fold_class_weights, model, train_loader,
                        val_loader, criterion, optimizer, logger, early_stopping,
                        early_stopping_patience, num_epochs):
    """Train model on a fold and return the best model."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = model.to(device)
    t1_start = perf_counter()
    class_weights_tensor = torch.tensor(fold_class_weights, dtype=torch.float32).to(device)
    criterion.weight = class_weights_tensor
   
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    gsnr_values = []  # to store gradient SNR for each epoch (or selected epochs)
    patience_epochs = 0
    prev_epoch_accuracy = -1
    
    best_model_state = None
    best_val_accuracy = -float("inf")
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_y_pred, train_y_true = [], []
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            if config["model"] == "Simple1DCNN":
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            elif config["model"] == "baseline":
                logits, _ = model(inputs)  # outputs softmax
                loss = criterion(logits, labels)
                outputs = logits
            else:
                raise ValueError("Invalid model name provided.")
            loss.backward()
            # Compute GSNR for the first batch of each epoch
            if config.get("gsnr", False) is True and i == 0:
                current_gsnr = compute_gradient_snr(model, inputs, labels, criterion)
                gsnr_values.append(current_gsnr)
                
            optimizer.step()
            running_loss += loss.item()
            train_y_pred.append(outputs.detach().cpu())
            train_y_true.append(labels.cpu())
            
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        
        train_logits = torch.cat(train_y_pred)
        epoch_train_pred = F.softmax(train_logits, dim=1)
        epoch_train_true = torch.cat([t.unsqueeze(0) if t.dim() == 0 else t for t in train_y_true])
        train_metrics = calculate_metrics(epoch_train_pred, epoch_train_true)
        train_accuracies.append(train_metrics["accuracy"])
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_metrics['accuracy']:.4f}, "
              f"Precision: {train_metrics['precision']}, "
              f"Recall: {train_metrics['recall']}, "
              f"F1 Score: {train_metrics['f1_score']}, "
              f"AUC: {train_metrics['auc']}")
        
        model.eval()
        val_loss = 0.0
        val_y_pred, val_y_true = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if config["model"] == "Simple1DCNN":
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    val_y_pred.append(outputs.detach().cpu())
                elif config["model"] == "baseline":
                    logits, _ = model(inputs)
                    loss = criterion(logits, labels)
                    val_loss += loss.item()
                    val_y_pred.append(logits.detach().cpu())
                else:
                    raise ValueError("Invalid model name provided.")
                val_y_true.append(labels.cpu())
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        val_logits = torch.cat(val_y_pred)
        epoch_val_pred = F.softmax(val_logits, dim=1)
        epoch_val_true = torch.cat([t.unsqueeze(0) if t.dim() == 0 else t for t in val_y_true])
        val_metrics = calculate_metrics(epoch_val_pred, epoch_val_true)
        val_accuracies.append(val_metrics["accuracy"])

        print(f"Epoch {epoch+1}/{num_epochs} - Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}, "
              f"Precision: {val_metrics['precision']}, "
              f"Recall: {val_metrics['recall']}, "
              f"F1 Score: {val_metrics['f1_score']}, "
              f"AUC: {val_metrics['auc']}")
        print("-" * 90)
        
        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_model_state = copy.deepcopy(model.state_dict())
            patience_epochs = 0
        else:
            patience_epochs += 1
            if early_stopping and patience_epochs >= early_stopping_patience:
                print("Early Stopping Threshold Crossed. Stopping.")
                break

    t1_stop = perf_counter()
    print(f"Fold {fold+1}, Epoch {epoch+1}/{num_epochs}, Elapsed time (secs): {t1_stop - t1_start}")
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model based on validation accuracy.")
    else:
        print("No improvement observed; returning last model state.")
    
    # Plotting Accuracy and Loss.
    epochs_range = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.plot(epochs_range, train_accuracies, label="Training Accuracy", marker="o")
    ax1.plot(epochs_range, val_accuracies, label="Validation Accuracy", marker="o")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Training vs. Validation Accuracy")
    ax1.legend()
    
    ax2.plot(epochs_range, train_losses, label="Training Loss", marker="o")
    ax2.plot(epochs_range, val_losses, label="Validation Loss", marker="o")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training vs. Validation Loss")
    ax2.legend()
    
    fig.tight_layout()
    canvas = FigureCanvas(fig)
    metrics_save_path = f"fold{fold+1}_metrics.png"
    canvas.print_png(metrics_save_path)
    print("\nAccuracy and Loss plot saved as", metrics_save_path)
    
    # If GSNR has been computed, plot it.
    if (config["gsnr"] is True) and (len(gsnr_values) > 0):
        fig_gsnr, ax_gsnr = plt.subplots(figsize=(7, 5))
        epochs_range_gsnr = range(1, len(gsnr_values) + 1)
        ax_gsnr.plot(epochs_range_gsnr, gsnr_values, label="Gradient SNR", marker="o")
        ax_gsnr.set_xlabel("Epoch")
        ax_gsnr.set_ylabel("GSNR")
        ax_gsnr.set_title("Gradient Signal-to-Noise Ratio Over Epochs")
        ax_gsnr.legend()
        fig_gsnr.tight_layout()
        canvas_gsnr = FigureCanvas(fig_gsnr)
        gsnr_save_path = f"fold{fold+1}_gsnr.png"
        canvas_gsnr.print_png(gsnr_save_path)
        print("GSNR plot saved as", gsnr_save_path)
    
    if config.get("gsnr", False):
        return model, train_losses, val_losses, gsnr_values
    else:
        return model, train_losses, val_losses

def lead_correlation(normalized, x, y, to_x, old_to_new, ecg_id, save_path="lead_plot.png"):
    """Visualize the difference between leads"""
    num_plots = 12
    ncols = 1
    nrows = num_plots
    fig = Figure(figsize=(24, nrows * 3))
    canvas = FigureCanvas(fig)

    # Loop over 12 leads: using range(12), but we shift the subplot number by 1
    for lead in range(12):
        ax = fig.add_subplot(nrows, ncols, lead + 1)
        x_original = to_x[ecg_id]  # get the old x_index
        x_index = old_to_new[x_original]
        if x.ndim == 2:
            ecg_signal = x[x_index, :]
        elif x.ndim == 3:
            ecg_signal = x[x_index, :, lead]
        else:
            raise ValueError("Unexpected shape for x. Expected 2D or 3D array.")
        ax.plot(ecg_signal)
        
        if normalized == "yes":
            ax.set_ylim(-10, 10)
        elif normalized == "no":
            ax.set_ylim(-3, 3)
        else:
            print("Invalid normalization flag. Please use 'yes' or 'no'.")
        
        signal_mean = np.mean(ecg_signal)
        signal_std = np.std(ecg_signal)
        
        ax.text(0.02, 0.95, f"Mean: {signal_mean:.2f}\nStd: {signal_std:.2f}", 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.6))

        ax.set_title(f"ID: {ecg_id} | Class: {y.diagnostic_superclass[ecg_id]} | IDX: {x_index} | LEAD: {lead+1}", fontsize=12)
        ax.set_xlabel("Time", fontsize=12)
        ax.set_ylabel("Amplitude", fontsize=12)
        ax.tick_params(axis='both', which='major', labelsize=10)

    fig.tight_layout()
    canvas.print_png(save_path)
    print("\n\nPlot saved as", save_path)



def save_plot(normalized, x, y, to_x, old_to_new, lead, ecg_ids, save_path="ecg_plot.png"):
    """
    Save sample plot for ECG signals, proof of concept"""
    ecg_ids = np.sort(np.array(ecg_ids))
    
    if len(ecg_ids) >= 5:
        sampled_ids = ecg_ids[:5]
    else:
        sampled_ids = ecg_ids
        print("Warning: Less than 5 ECG IDs provided; plotting all available signals.")

    num_plots = len(sampled_ids)
    ncols = 1
    nrows = num_plots
    fig = Figure(figsize=(18, nrows * 3))
    canvas = FigureCanvas(fig)

    for idx, ecg_id in enumerate(sampled_ids):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        x_original = to_x[ecg_id] # get the old x_index
        x_index = old_to_new[x_original]
        if x.ndim == 2:
            ecg_signal = x[x_index, :]
        elif x.ndim == 3:
            ecg_signal = x[x_index, :, lead]
        else:
            raise ValueError("Unexpected shape for x. Expected 2D or 3D array.")
        ax.plot(ecg_signal)
        
        if normalized == "yes":
            ax.set_ylim(-10, 10)
        elif normalized == "no":
            ax.set_ylim(-3, 3)
        else:
            print("Invalid normalization flag. Please use 'yes' or 'no'.")
        
        signal_mean = np.mean(ecg_signal)
        signal_std = np.std(ecg_signal)
        
    
        ax.text(0.02, 0.95, f"Mean: {signal_mean:.2f}\nStd: {signal_std:.2f}", 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.6))
        

        ax.set_title(f"ID: {ecg_id} | Class: {y.diagnostic_superclass[ecg_id]} | IDX: {x_index} | XORIGIN: {x_original}", fontsize=12)
        ax.set_xlabel("Time", fontsize=12)
        ax.set_ylabel("Amplitude", fontsize=12)
        ax.tick_params(axis='both', which='major', labelsize=10)

    fig.tight_layout()
    canvas.print_png(save_path)
    print("\n\nPlot saved as", save_path)

    lead_correlation(normalized, x, y, to_x, old_to_new, 20812, save_path="lead_plot.png")



def run_train(config):
    """Main loop for training. Pulls dataset, filters"""
    plotting_ecg_ids = [19129, 19063, 12724, 20812, 21837]
    if config['dataset'] == "ptbxl":

        print("\n\nLoading PTBXL dataset...\n\n")
        original_x, original_y, to_x = get_ptbxl_data(config=config, classification=config["label_type"])
        print("Loaded PTBXL dataset")

        if config["label_type"] == "multi-class" or config["label_type"] == "notvnormal":

            # Assuming y_train_string contains string labels like ['CD', 'HYP', 'MI', 'NORM', 'STTC']
            labels = ['CD', 'HYP', 'MI', 'NORM', 'STTC']  # Prescribed order: 0 -> 'CD', 1 -> 'HYP', etc.
            print(f"\n\nClassifications To be Used: {labels}")
            print(" --------------Num Labels: {}----------\n\n".format(len(labels)))

            # remove nones from Y and X
            # Use the mapping. Old represents the old indecies with Nones removed, new represents the new index (1 -> 21375)
            x, y, old_to_new = filter_nones(config, original_x, original_y)
        else:

            print("Not implemented another type yet")
            return
        
        normalized = "no"
        if (config["sample"] is True) and (config["sex"] == "both"):

            # Y indexed by ecg_id, x indexed by index. 
            print("\n\nRandomly sampling data visuals...\n\n")
            save_plot(normalized, x, y, to_x, old_to_new, 10, plotting_ecg_ids, save_path="train_ecg_plot.png")

        else:
            print("Not randomly sampling train data")
        # -----------------------------------------------------------------------------

    else:
        print("Not implemented dataset yet")
        return

    epsilon = 1e-10

    if config["normalize"] == "sample":
        print("\n\n----------------Normalizing data (sample-wise)...----------")
        normalized = "yes"
        # Compute mean and std per sample (axis 1)
        mean = np.mean(x, axis=1, keepdims=True)
        std = np.std(x, axis=1, keepdims=True)
        std_safe = np.where(std < epsilon, epsilon, std)
        x = (x - mean) / std_safe
        print("MEAN per sample, first sample:", np.mean(x[0], axis=0))
        # Optionally, save a plot
        if config["sex"] == "both":
            save_plot(normalized, x, y, to_x, old_to_new, 10, plotting_ecg_ids, save_path="train_ecg_plot_normalized.png")
        else:
            print("Not saving plot for sex specifics right now")
        print("\n\n-------------------------------------------\n\n")

    elif config["normalize"] == "none":
        print("\n\n-------------Not NORMALIZING---------------\n")
        print("MEAN of first sample (raw):", np.mean(x[0], axis=0))
        print("\n-------------------------------------------\n\n")

    elif config["normalize"] == "global":
        print("\n\n----------------Global Normalizing data...----------")
        normalized = "yes"
        global_mean = np.mean(x)  # Scalar mean
        global_std = np.std(x)    # Scalar std
        global_std_safe = global_std if global_std >= epsilon else epsilon
        
        x = (x - global_mean) / global_std_safe
        print("Global Mean (raw):", global_mean)
        print("Global Std (raw):", global_std)
        print("MEAN of first sample after global normalization:", np.mean(x[0], axis=0))
        # Optionally, save a plot if needed
        if config["sex"] == "both":
            save_plot(normalized, x, y, to_x, old_to_new, 10, plotting_ecg_ids, save_path="train_ecg_plot_global_normalized.png")
        else:
            print("Not saving plot for sex specifics right now")
        print("\n\n-------------------------------------------\n\n")
    else:
        print("Invalid normalization option provided. Use 'sample', 'global', or 'none'.")
            



    # Reshape for input into a Conv1d layer expecting 12 channels with 1000 samples each.
    x = np.transpose(x, (0, 2, 1))
    print(f"Recognigure X shape for 12 channels, 1000 inputs each: {x.shape}\n\n")

    print(f"\n---------Load data to only use the proper number of leads for classification---------\n")
    if len(config["leads"]) == 1:
        x = x[:, config["leads"][0], :]
        print(f"X shape after lead config: {x.shape}")
    elif len(config["leads"]) >= 2 and len(config["leads"]) <= 12:
        x = x[:, config["leads"], :] 
        print(f"X shape after lead config (multiple): {x.shape}")   
    else:
        print("Invalid number of leads. Must be between 1 and 12.")
        return
    print("\n\n------------------------------------\n")

    
    gsnr_values = []
    # Convert to PyTorch tensors
    if config["label_type"] == "multi-class":
        convert_dict = {
            'CD': 0,
            'HYP': 1,
            'MI': 2,
            'NORM': 3,
            'STTC': 4
            # None: 5 # Temporary removed in kfold
        }
        y_mapped = [convert_dict[label] for label in y.diagnostic_superclass]
    elif config["label_type"] == "notvnormal":
        convert_dict = {
            'NORM': 0,
            'NOT': 1
        }
        y_mapped = []
        for label in y.diagnostic_superclass:
            if (label == "CD") or (label == "HYP") or (label == "MI") or (label == "STTC"):
                y_mapped.append(1)
            elif (label == "NORM"):
                y_mapped.append(0)
            else:
                print("Invalid label in y.diagnostic_superclass")
    elif config["label_type"] == "multi-label":
        print("Not implemented yet")
        return
 
    # -------------- CREATE TENSORS -----------------
    X_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y_mapped, dtype=torch.int64)

    print(f"X Tensor Shape:{X_tensor.shape}")
    print(f"Y Tensor Shape:{y_tensor.shape}")


    # XXX: Start K-Fold Cross: CURRENTLY FILTERS OUT NONES
    num_folds = config["num_folds"]

    for i in range(1, num_folds+1):
        if num_folds == 1:
            print(f"\n\n---------------Fold {i}:-----------------")
            train_ecg_ids = y[~y.strat_fold.isin([9, 10])].index
            val_ecg_ids = y[y.strat_fold.isin([9])].index
            test_ecg_ids = y[y.strat_fold.isin([10])].index    
            train_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in train_ecg_ids]
            print(f"Train Indicies: {len(train_indicies)}")
            val_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in val_ecg_ids]
            print(f"Val Indicies: {len(val_indicies)}")
            test_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in test_ecg_ids]
            print(f"Test Indicies: {len(test_indicies)}")
            print("-------------------------------------------\n\n")
        elif num_folds > 1 and num_folds <= 8:
            print(f"\n\n---------------Fold {i}:-----------------")
            train_ecg_ids = y[~y.strat_fold.isin([i, 9, 10])].index
            val_ecg_ids = y[y.strat_fold.isin([i, 9])].index
            test_ecg_ids = y[y.strat_fold.isin([10])].index
            train_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in train_ecg_ids]
            print(f"Train Indicies: {len(train_indicies)}")
            val_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in val_ecg_ids]
            print(f"Val Indicies: {len(val_indicies)}")
            test_indicies = [old_to_new[to_x[ecg_id]] for ecg_id in test_ecg_ids]
            print(f"Test Indicies: {len(test_indicies)}")
            print("-------------------------------------------\n\n")
        else:
            print("Invalid number of folds. Must be between 1 and 8.")
            return
        

        train_set = set(train_ecg_ids)
        val_set = set(val_ecg_ids)
        test_set = set(test_ecg_ids)

        assert train_set.isdisjoint(val_set), "Training and validation sets overlap!"
        assert train_set.isdisjoint(test_set), "Training and test sets overlap!"
        assert val_set.isdisjoint(test_set), "Validation and test sets overlap!" 

        X_train_tensor = X_tensor[train_indicies]
        y_train_tensor = y_tensor[train_indicies]
        train_dataset = ECGDataset(X_train_tensor, y_train_tensor)

        

        print("\n\n------------------Train Dataset-----------------")
        print(f"train x shape: {train_dataset.X.shape}")
        print(f"train y shape: {train_dataset.y.shape}")
        print("--------------------------------------------------\n\n")
        
        X_val_tensor = X_tensor[val_indicies]
        y_val_tensor = y_tensor[val_indicies]
        val_dataset = ECGDataset(X_val_tensor, y_val_tensor)

        print("\n\n------------------Validation Dataset-----------------")
        print(f"train x shape: {val_dataset.X.shape}")
        print(f"train y shape: {val_dataset.y.shape}")
        print("--------------------------------------------------\n\n")

        X_test_tensor = X_tensor[test_indicies]
        y_test_tensor = y_tensor[test_indicies]
        test_dataset = ECGDataset(X_test_tensor, y_test_tensor)

        print("\n\n------------------Test Dataset-----------------")
        print(f"train x shape: {test_dataset.X.shape}")
        print(f"train y shape: {test_dataset.y.shape}")
        print("--------------------------------------------------\n\n")


        train_set = set(train_indicies)
        val_set = set(val_indicies)
        test_set = set(test_indicies)

        assert train_set.isdisjoint(val_set), "Training and validation indices overlap!"
        assert train_set.isdisjoint(test_set), "Training and test indices overlap!"
        assert val_set.isdisjoint(test_set), "Validation and test indices overlap!"
        print("All index sets are disjoint.")

        print("\n\n--------------------UNIQUE LABELS --------------------")
        train_unique, train_counts = torch.unique(train_dataset.y, return_counts=True)
        print("Unique labels in training set:", dict(zip(train_unique.tolist(), train_counts.tolist())))
        val_unique, val_counts = torch.unique(val_dataset.y, return_counts=True)
        print("Unique labels in validation set:", dict(zip(val_unique.tolist(), val_counts.tolist())))
        test_unique, test_counts = torch.unique(test_dataset.y, return_counts=True)
        print("Unique labels in test set:", dict(zip(test_unique.tolist(), test_counts.tolist())))
        print("--------------------------------------------------\n\n")

        print("\n\n--------------------CLASS WEIGHTS --------------------")
        # Use scaled dot product attention
        class_weights = fold_class_weights(train_dataset, train_unique, train_counts)
        print(class_weights)
        print("--------------------------------------------------\n\n")

        print("\n\n--------------------DATALOADERS --------------------")

        if config["shuffle"] is True:
            train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
        elif config["shuffle"] is False:
            train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=False)
        else:
            print("Shuffle must be True or False")
            return
        
        print(f"Train Loader: {train_loader}")
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
        print(f"Validation Loader: {val_loader}")
        test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
        print(f"Test Loader: {test_loader}")
        print("--------------------------------------------------\n\n")

        print('\n\n--------------------MODEL --------------------')
        if config["model_params"] is not None:
            model = create_model(config, config["model"], config["model_params"])
            print(f"Model: {model}")
            print(f"Model params: {config['model_params']}")
        else:
            model = create_model(config["model"], None)
            print(model)
        print("--------------------------------------------------\n\n")

        # TODO: END of Dataset configurations, check to make sure everthing is correct

    
        print("\n\n--------------------OPTIMIZER --------------------")
        optimizer = create_optimizer(model, config["optimizer"], config["optimizer_params"])
        # optimizer = optimizer.to(config["device"])
        print(f"Optimizer: {optimizer}")
        print(f"Optimizer params: {config['optimizer_params']}")
        print("--------------------------------------------------\n\n")


        print("\n\n--------------------LOSS FUNCTION --------------------")
        loss_params = {"weight": torch.tensor([class_weights])}
        criterion = create_loss_function(config["model"], config["loss_function"], loss_params)
        if criterion is not None and hasattr(criterion, "to"):
            criterion = criterion.to(config["device"])
        print(f"Loss Function: {criterion}")
        print(f"Loss Function params: {config['loss_params']}")
        print("--------------------------------------------------\n\n")
    
        if config["gsnr"] is True:
            best_model, fold_tloss, fold_vloss, gsnr = train_model_on_fold(config, i, class_weights, model, train_loader,
                                                val_loader, criterion, optimizer, config["logger"],
                                                config["early_stopping"], config["early_stopping_patience"],
                                                config["epochs"])
            return gsnr
        if config["gsnr"] is False:
            best_model, fold_tloss, fold_vloss = train_model_on_fold(config, i, class_weights, model, train_loader,
                                                val_loader, criterion, optimizer, config["logger"],
                                                config["early_stopping"], config["early_stopping_patience"],
                                                config["epochs"])
        
        print("\n\n----------------------Best Model----------------------")
        print(f"Best Model: {best_model}")
        print(f"Fold Training Loss: {fold_tloss}")
        print(f"Fold Validation Loss: {fold_vloss}")
        print("--------------------------------------------------\n\n")



                
        # Set the best model to evaluation mode and move it to the correct device.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_model = best_model.to(device)
        best_model.eval()

        # Create the test loader.
        test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
        test_y_pred, test_y_true = [], []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if config["model"] == "Simple1DCNN":
                    outputs = best_model(inputs)
                elif config["model"] == "baseline":
                    logits, _ = best_model(inputs)
                    outputs = logits
                else:
                    raise ValueError("Invalid model name provided.")
                
                test_y_pred.append(outputs.detach().cpu())
                test_y_true.append(labels.cpu())

        # Concatenate predictions and true labels.
        test_logits = torch.cat(test_y_pred)
        epoch_test_pred = F.softmax(test_logits, dim=1)
        epoch_test_true = torch.cat([t.unsqueeze(0) if t.dim() == 0 else t for t in test_y_true])

        # Calculate test metrics.
        test_metrics = calculate_metrics(epoch_test_pred, epoch_test_true)
        print("Test Metrics:")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Precision: {test_metrics['precision']}")
        print(f"Test Recall: {test_metrics['recall']}")
        print(f"Test F1 Score: {test_metrics['f1_score']}")
        print(f"Test AUC: {test_metrics['auc']}")

        # Optionally: Save a confusion matrix for the test data.
        y_test_true_np = epoch_test_true.cpu().numpy()
        y_test_pred_labels_np = epoch_test_pred.argmax(dim=1).cpu().numpy()
        cm_test = confusion_matrix(y_test_true_np, y_test_pred_labels_np)

        fig_test_cm, ax_test_cm = plt.subplots(figsize=(6, 6))
        cax = ax_test_cm.matshow(cm_test, cmap='Blues')
        fig_test_cm.colorbar(cax)
        ax_test_cm.set_xlabel("Predicted Label")
        ax_test_cm.set_ylabel("True Label")
        ax_test_cm.set_title("Test Data Confusion Matrix")
        for i in range(cm_test.shape[0]):
            for j in range(cm_test.shape[1]):
                ax_test_cm.text(j, i, str(cm_test[i, j]), va='center', ha='center', color='red')
        fig_test_cm.tight_layout()
        canvas_test_cm = FigureCanvas(fig_test_cm)
        test_cm_save_path = "test_confusion_matrix.png"
        canvas_test_cm.print_png(test_cm_save_path)
        print("Test Confusion Matrix saved as", test_cm_save_path)
    



if __name__ == "__main__":
    # Example configuration
    config = {
        "dataset": "ptbxl",
        "label_type": "multi-class",
        "num_folds": 8,
        "shuffle": False,
        "normalize": "sample",
        "model": "Simple1DCNN",
        "model_params": {
            "conv1_in": 12,
            "conv1_out": 32,
            "conv1_ks": 6,
            "conv1_padding": 2
        },
        "optimizer": "adam",
        "optimizer_params": {
            "lr": 0.01
        },
        "loss_params": {},
        "loss_function": "cross_entropy",
        "learning_rate": 0.01,
        "batch_size": 32,
        "epochs": 10,
        "early_stopping": False,
        "early_stopping_patience": 5,
        "logger": "tensorboard",
        "sample": True,
        "device": "cuda",
        "sample": True,
        "metrics": ["accuracy", "precision", "recall", "f1_score", "auc"],
        "checkpointing": False,
        "checkpoint_path": None
    }

    logger = "tensorboard"
    if logger == "tensorboard":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler()]
        )
        logger_instance = logging.getLogger("TensorboardLogger")
    elif logger == "wandb":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler()]
        )
        logger_instance = logging.getLogger("WandbLogger")
    else:
        raise ValueError(f"Unsupported logger: {logger}")
    
    run_train(config)




        

        


