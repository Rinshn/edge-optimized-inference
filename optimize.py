# Model optimization demo:
# - Simple global unstructured pruning example (using torch.nn.utils.prune)
# - Dynamic quantization example for fully connected layers
# Usage:
# python optimize.py --model-path models/cnn.pth --out-path models/cnn_optimized.pth

import argparse, torch
import torch.nn.utils.prune as prune
from utils import SmallCNN

def apply_pruning(model, amount=0.3):
    # Apply global unstructured pruning to conv and fc layers
    parameters_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            parameters_to_prune.append((module, 'weight'))
    # global pruning
    prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=amount)
    # remove re-parametrization to make pruning permanent (optional)
    for module, _ in parameters_to_prune:
        prune.remove(module, 'weight')
    return model

def apply_dynamic_quantization(model):
    # dynamic quantization is effective for CPU inference on linear layers
    model_quant = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return model_quant

def load_model(path, device):
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--out-path', type=str, required=True)
    parser.add_argument('--prune-amount', type=float, default=0.3)
    args = parser.parse_args()

    device = torch.device('cpu')
    model = load_model(args.model_path, device)
    print('Applying pruning (amount=%.2f)' % args.prune_amount)
    model = apply_pruning(model, amount=args.prune_amount)
    print('Applying dynamic quantization')
    model_q = apply_dynamic_quantization(model)
    torch.save(model_q.state_dict(), args.out_path)
    print('Saved optimized model to', args.out_path)
