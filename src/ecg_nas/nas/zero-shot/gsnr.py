import torch
import torch.nn as nn
import numpy as np

# Adapted from https://github.com/Sunzh1996/Xi-GSNR/blob/main/Xi_GSNR_Consistency
def get_grad_all(model:torch.nn.Module, grad_dict:dict):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv1d) or isinstance(mod, nn.Linear):
            if mod.weight.grad is not None:
                if grad_dict.get(name) is None:
                    grad_dict[name] = [mod.weight.grad.data.cpu().reshape( -1).numpy()]
                else:
                    grad_dict[name].append(mod.weight.grad.data.cpu().reshape( -1).numpy())
    return grad_dict

def calculate_gradsq_gradvar(grad_dict):

    for modname in grad_dict.keys():
        grad_dict[modname]= np.array(grad_dict[modname])

    grad_square_var = 0
    for modname in grad_dict.keys():
        grad_var = np.var(grad_dict[modname], axis=0)
        grad_square = np.mean(grad_dict[modname], axis=0)**2

        if grad_var.any() != 0:
            grad_square_var += np.sum(grad_square/(grad_var + 5e-08)) #B64N4=1e-08

    return grad_square_var
