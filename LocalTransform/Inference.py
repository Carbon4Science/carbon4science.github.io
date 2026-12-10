"""
LocalTransform forward reaction prediction inference.

Reference: Chen & Jung, "A Generalized-Template-Based Graph Neural Network
for Accurate Organic Reactivity Prediction", Nat. Mach. Intell., 2022.

GitHub: https://github.com/kaist-amsg/LocalTransform

Implements the uniform inference interface for the benchmark runner.
Expects the LocalTransform repo to be cloned into this directory.
"""

import os
import sys
import signal
from typing import List, Dict, Union


class _Timeout:
    """Context manager for per-molecule timeout."""
    def __init__(self, seconds):
        self.seconds = seconds
    def __enter__(self):
        signal.signal(signal.SIGALRM, self._handler)
        signal.alarm(self.seconds)
        return self
    def __exit__(self, *args):
        signal.alarm(0)
    @staticmethod
    def _handler(signum, frame):
        raise TimeoutError("Molecule prediction timed out")

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

_REPO_DIR = os.path.join(_ROOT_DIR, 'repo')

_DATASET = 'USPTO_480k'
_DEVICE = 'cuda:0'
_CHECKPOINT = os.path.join(_REPO_DIR, 'models', 'LocalTransform_USPTO_480k.pth')

_model = None


def _get_model():
    """Lazy-load the LocalTransform model on first use."""
    global _model
    if _model is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                'LocalTransform requires CUDA. Set CUDA_VISIBLE_DEVICES to an available GPU.'
            )
        if not os.path.isfile(_CHECKPOINT):
            raise FileNotFoundError(
                f'LocalTransform checkpoint is missing: {_CHECKPOINT}'
            )

        _SCRIPTS_DIR = os.path.join(_REPO_DIR, 'scripts')
        if _REPO_DIR not in sys.path:
            sys.path.insert(0, _REPO_DIR)
        if _SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, _SCRIPTS_DIR)

        # Synthesis.py uses repository-relative data and checkpoint paths.
        prev_dir = os.getcwd()
        try:
            os.chdir(_REPO_DIR)
            from Synthesis import localtransform
            _model = localtransform(_DATASET, device=_DEVICE)
        finally:
            os.chdir(prev_dir)
    return _model


def run(smiles: Union[str, List[str]], top_k: int = 5) -> List[Dict]:
    """
    Predict products from reactants using LocalTransform.

    Args:
        smiles: Reactant SMILES string or list of SMILES strings
        top_k: Number of top predictions to return

    Returns:
        [{'input': '...', 'predictions': [{'smiles': '...', 'score': 0.95}, ...]}]
    """
    model = _get_model()

    if isinstance(smiles, str):
        smiles_list = [smiles]
    else:
        smiles_list = list(smiles)

    results = []
    for smi in smiles_list:
        formatted_preds = []
        try:
            from rdkit import Chem
            with _Timeout(30):  # 30s per molecule
                _, results_dict = model.predict_product(smi, topk=top_k)
            if smi in results_dict:
                input_mol = Chem.MolFromSmiles(smi)
                input_canonical = Chem.MolToSmiles(input_mol) if input_mol else smi

                for k in range(1, top_k + 1):
                    key = f'Top-{k}'
                    if key not in results_dict[smi]:
                        break
                    pred_info = results_dict[smi][key]
                    pred_smiles = pred_info.get('product', '')
                    score = float(pred_info.get('score', 0.0))
                    if not pred_smiles or score != score:  # NaN check
                        continue
                    # Skip self-predictions (no reaction)
                    pred_mol = Chem.MolFromSmiles(pred_smiles)
                    if pred_mol and Chem.MolToSmiles(pred_mol) == input_canonical:
                        continue
                    formatted_preds.append({
                        'smiles': pred_smiles,
                        'score': score
                    })
        except Exception as exc:
            print(f'LocalTransform prediction failed for {smi!r}: {exc}', file=sys.stderr)

        results.append({
            'input': smi,
            'predictions': formatted_preds
        })

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python Inference.py <SMILES> [top_k]")
        sys.exit(1)
    smiles = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    results = run(smiles, top_k=top_k)
    for r in results:
        print(f"Input: {r['input']}")
        for i, p in enumerate(r['predictions'], 1):
            print(f"  {i}. {p['smiles']} (score: {p['score']:.4f})")
