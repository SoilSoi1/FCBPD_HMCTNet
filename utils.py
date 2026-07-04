import os
import torch

def accuracy(outputs, labels):
    """
    Computes the accuracy of predictions.

    Args:
        outputs (torch.Tensor): The model outputs (logits or probabilities).
        labels (torch.Tensor): The true labels.

    Returns:
        float: The accuracy as a percentage.
    """
    _, preds = torch.max(outputs, 1)
    return (preds == labels).sum().item() / labels.size(0)

def create_exp_folder(base_dir):
    """
    Creates a new experiment folder in the specified base directory.
    The folder is named "exp_n" where n is the next available integer.

    Args:
        base_dir (str): The base directory where the experiment folder will be created.
    """
    os.makedirs(base_dir, exist_ok=True)

    # Check existing exp_n folders
    existing = [d for d in os.listdir(base_dir) if d.startswith("exp_")]
    numbers = []
    for d in existing:
        try:
            numbers.append(int(d.split("_")[1]))
        except (IndexError, ValueError):
            continue
    
    next_num = max(numbers, default=0) + 1
    exp_name = f"exp_{next_num}"
    exp_path = os.path.join(base_dir, exp_name)

    # Create the new experiment folder
    os.makedirs(exp_path, exist_ok=True)

    print(f"Created folder: {exp_path}")
    return exp_path

def save_checkpoint(model, optimizer, epoch, filepath):
    """
    Saves the model and optimizer state to a checkpoint file.

    Args:
        model (torch.nn.Module): The model to save.
        optimizer (torch.optim.Optimizer): The optimizer to save.
        epoch (int): The current epoch number.
        filepath (str): The path to save the checkpoint file.
    """
    raise NotImplementedError("This function is not yet implemented.")

def load_checkpoint(model, optimizer, filepath):
    """
    Loads the model and optimizer state from a checkpoint file.

    Args:
        model (torch.nn.Module): The model to load.
        optimizer (torch.optim.Optimizer): The optimizer to load.
        filepath (str): The path to the checkpoint file.
    """
    raise NotImplementedError("This function is not yet implemented.")
