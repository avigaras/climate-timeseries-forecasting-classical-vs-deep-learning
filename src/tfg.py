import numpy as np
import pandas as pd
import math

import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from scipy.stats import pearsonr, kendalltau, spearmanr

## Global variables
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

## Helper Functions for Data Analysis

# Creates heatmaps
# Creates heatmaps of the correlations between variables
def generate_heatmaps(dataset, correlations, decimals=2, color_map="seismic", text_color="black", size=20, text_size=10, focus_variable=None):
    """
    Parameters
        - dataset - Dataset with the variables to be analyzed
        - correlations - Correlation matrix of the variables
        - decimals - Number of decimal places desired on the map
        - color_map - Colormap to use on the map https://matplotlib.org/stable/users/explain/colors/colormaps.html
        - text_color - Color of the numbers represented on the heatmap
        - size - Size of the plots
        - text_size - Size of the text in the plots
        - focus_variable - Makes the heatmap focus on a single variable
    Returns
        - Plot of the 3 maps created for each index
    """

    # Get the variables from the dataset
    var_labels = dataset.columns

    # Get the results of the correlations
    results = correlations.reshape(correlations.shape[0]*correlations.shape[1], correlations.shape[2])

    map_pearson = np.empty((len(var_labels), len(var_labels)))
    map_kendall = np.empty((len(var_labels), len(var_labels)))
    map_spearman = np.empty((len(var_labels), len(var_labels)))

    for var1, var2, p, k, s in results:
        var1 = int(var1)
        var2 = int(var2)
        
        map_pearson[var1, var2] = p
        map_kendall[var1, var2] = k
        map_spearman[var1, var2] = s

    # We remove the variables that are not to be displayed and get the focused variable
    if focus_variable:
        focus_var_pos = var_labels.get_loc(focus_variable)
        var_labels = var_labels.drop(focus_variable)
        map_pearson = np.delete(map_pearson[focus_var_pos,:], focus_var_pos).reshape(1, len(var_labels))
        map_kendall = np.delete(map_kendall[focus_var_pos,:], focus_var_pos).reshape(1, len(var_labels))
        map_spearman = np.delete(map_spearman[focus_var_pos,:], focus_var_pos).reshape(1, len(var_labels))

    pearson_fig, pearson_ax = plt.subplots(figsize=(size, size))
    kendall_fig, kendall_ax = plt.subplots(figsize=(size, size))
    spearman_fig, spearman_ax = plt.subplots(figsize=(size, size))

    # We create tuples to eliminate redundancies in the code
    figures = (pearson_fig, kendall_fig, spearman_fig)
    ax = (pearson_ax, kendall_ax, spearman_ax)
    names = ("Pearson Heatmap", "Kendall Heatmap", "Spearman Heatmap")
    maps = [map_pearson, map_kendall, map_spearman]

    if focus_variable:

        for i in range(3):
            # Sort the maps and labels
            var_labels_sorted = var_labels[np.argsort(maps[i][0])]
            maps[i] = np.sort(maps[i][0]).reshape(1, len(var_labels))
            # Display the array as an image
            ax[i].imshow(maps[i], cmap=color_map, vmax=1, vmin=-1)
            # Specify the names of the rows and columns
            ax[i].set_xticks(np.arange(len(var_labels)), labels = var_labels_sorted, fontsize=text_size)
            ax[i].set_yticks(np.arange(1), labels = [focus_variable], fontsize=text_size)
            # Add the numbers to the heatmap and rotate the x-axis
            plt.setp(ax[i].get_xticklabels(), rotation = 40, ha = "right", rotation_mode = "anchor")
            for j in range(len(var_labels)):
                text = ax[i].text(j, 0, round(maps[i][0, j], decimals),
                            ha = "center", va = "center", color = text_color, fontsize=text_size)
            # Title of the plot
            ax[i].set_title(names[i], fontsize=text_size)
            
    else:
        for i in range(3):
            ax[i].imshow(maps[i], cmap=color_map, vmax=1, vmin=-1)
            ax[i].set_xticks(np.arange(len(var_labels)), labels = var_labels, fontsize=text_size)
            ax[i].set_yticks(np.arange(len(var_labels)), labels = var_labels, fontsize=text_size)
            plt.setp(ax[i].get_xticklabels(), rotation = 40, ha = "right", rotation_mode = "anchor")
            for k in range(len(var_labels)):
                for j in range(len(var_labels)):
                    text = ax[i].text(j, k, round(maps[i][k, j], decimals),
                                ha = "center", va = "center", color = text_color, fontsize=text_size)
            ax[i].set_title(names[i], fontsize=text_size)
        
    return figures
    
    
def calculate_correlations(dataset, umbral_sup_pearson=1, umbral_inf_pearson=0, umbral_sup_kendall=1, umbral_inf_kendall=0, umbral_sup_spearman=1, umbral_inf_spearman=0):
    results = np.empty((len(dataset.columns),len(dataset.columns),5))

    # We combine all variables with each other and filter according to their factors
    for var1 in dataset.columns:
        # Load var1
        var1_data = dataset[var1]

        for var2 in dataset.columns:
            # Load var2
            var2_data = dataset[var2]
            # Calculate the factors
            pearson = pearsonr(var1_data, var2_data).correlation
            kendall = kendalltau(var1_data, var2_data).correlation
            spearman = spearmanr(var1_data, var2_data).correlation

            # If it's not defined, it's assigned as 0 to make it appear
            if (np.isnan(pearson)):
                pearson = 0
            if (np.isnan(kendall)):
                kendall = 0
            if (np.isnan(spearman)):
                spearman = 0

            # Upper thresholds    [+]*-->-----0-----<--*[-]
            if not (umbral_sup_pearson >= pearson >= -umbral_sup_pearson): continue
            if not (umbral_sup_kendall >= kendall >= -umbral_sup_kendall): continue
            if not (umbral_sup_spearman >= spearman >= -umbral_sup_spearman): continue

            # Lower thresholds    [+]*-----<--0-->-----*[-]
            if not (pearson >= umbral_inf_pearson  or -umbral_inf_pearson >= pearson): continue
            if not (kendall >= umbral_inf_kendall or -umbral_inf_kendall >= kendall): continue
            if not (spearman >= umbral_inf_spearman or -umbral_inf_spearman >= spearman): continue

            # The indices of the dataset columns are saved
            var1_index = dataset.columns.get_loc(var1)
            var2_index = dataset.columns.get_loc(var2)
            results[var1_index, var2_index] = np.array([var1_index, var2_index, pearson, kendall, spearman])
    return results

def correlations_heat_map(dataframe, decimals=2, color_map="seismic", text_color="black", size=20, focus_variable=None, text_size=10):
    correlations = calculate_correlations(dataframe)
    return generate_heatmaps(dataframe, correlations, decimals, color_map, text_color, size, text_size, focus_variable)

## AI Helper Functions

def preprocess_dataframe(scaler, dataframe):
    """
    Args:
        scaler - Scaler class to use
        dataframe - Dataframe of data. Processes all data. If a column is not processable, it is skipped.

    Returns:
        scalers - dictionary with the scalers used for each variable. Key is the variable name.
        dataframe - processed dataframe
    """
    preprocessed_df = pd.DataFrame()
    scalers = dict()
    # The rest of the columns are scaled and added to the new dataframe
    for var in dataframe.columns:
        scalers[var] = scaler()
        preprocessed_df[var] = scalers[var].fit_transform(dataframe[[var]]).reshape(-1)

    return scalers, preprocessed_df


def train_val_test_split(df, train_test_ratio=0.75, train_val_ratio=0.75):
    """
    This function divides the data into a train, test, and validation set. It does NOT create X_train, y_train.

    Args:
        df - Data to be processed
        train_test_ratio - Ratio between train and test. 0.75 translates to 75% train+validation, 25% test
        train_val_ratio - Ratio between train and validation. 0.75 translates to 75% train, 25% validation

    Returns
        train - Training data
        val - Validation data
        test - Test data
    """
    train_test_split_index = math.ceil(len(df) * train_test_ratio)
    train_temp = df[:train_test_split_index]
    test = df[train_test_split_index:]

    train_val_split_index = math.ceil(len(train_temp) * train_val_ratio)
    train = train_temp[:train_val_split_index]
    val = train_temp[train_val_split_index:]
    
    return train, val, test

def dataframe_to_tensor(dataframe):
    """
    Args:
        dataframe - Dataframe to be transformed into a tensor

    Returns:
        tensors_dict - Dictionary with the dataset columns converted to tensors
    """
    tensors_dict = dict()
    for var in dataframe.columns:
        tensors_dict[var] = torch.FloatTensor(dataframe[var].to_numpy(np.float32))

    return tensors_dict


def seq_to_input(sequence, n_vars=1):
    """
    This function converts a data sequence into an input tensor for the model
    """
    return torch.FloatTensor(np.array(sequence).reshape((1,-1,n_vars)))


def train_model(model, train_loader, validation_loader, loss_function, optimizer, lr_scheduler=None, epochs=10, early_stopping=False, patience=3, no_overfit=False):
    """
    
    Args:
        model - Model to be trained
        train_loader - Training data loader
        validation_loader - Validation data loader
        loss_function - Loss function to use
        optimizer - Optimizer to use
        lr_scheduler - Scheduler for the learning rate
        epochs - Number of epochs to train for
        early_stopping - True if early stopping is desired
        patience - Number of epochs without improvement to stop
        no_overfit - Forces training to stop if the training loss is less than the validation loss
    """

    # Early stopping
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    train_loss_list = []
    val_loss_list = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        # Train for one epoch
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            # Outputs has the output for each input in the sequence.
            # We are only interested in the last one.
            train_loss = loss_function(outputs[-1], labels)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
        
        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels in validation_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_loss = loss_function(outputs[-1], labels)
    
        if lr_scheduler is not None:
            lr_scheduler.step(val_loss)

        # Early stopping
        if early_stopping:
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                epochs_no_improve = 0
                best_model_state = model.state_dict()
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print('Early stopping!')
                    model.load_state_dict(best_model_state)
                    break
        
        if no_overfit:
            if train_loss.item() < val_loss.item():
                break
        
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {train_loss.item():.4f}, Val Loss: {val_loss.item():.4f}')
        train_loss_list.append(train_loss.item())
        val_loss_list.append(val_loss.item())

    if early_stopping:
        model.load_state_dict(best_model_state)
    return model, train_loss_list, val_loss_list


def eval_model(model, test_loader, only_last=False):
    """
    Evaluates the model with the given data and provides the outputs and the expected results.

    Args:
        model - Model to use
        test_loader - Test data loader similar to the one used for training
        only_last - True if only the last output is desired
    """
    model.eval()

    out_res = []
    test_res = []

    for input_data, test_data in test_loader:
        input_data, test_data = input_data.to(device), test_data.to(device)

        if only_last:
            out_res.append(model(input_data).reshape(-1).to("cpu").detach().numpy()[-1])
        else:
            out_res.append(model(input_data).reshape(-1).to("cpu").detach().numpy())

        test_res.append(test_data.reshape(-1).to("cpu").detach().numpy())

    return out_res, test_res

## Dataset

class WindowedDataset(torch.utils.data.TensorDataset):
    """
    This class creates a dataset with data windows. It is passed a dictionary 
    with tensors of different variables and a window size to generate data windows.
    """
    def __init__(self, tensors, window_size):
        # Tensors is a dictionary with tensors of different variables to process
        # THE VARIABLE TO PREDICT MUST BE THE FIRST COLUMN
        self.data = tensors
        self.window = window_size

    # This is necessary so that the dataloader knows when it has finished