from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rac_network import (  # noqa: E402
    RAC_ARCHITECTURE_FIELDS,
    count_parameters,
    load_rac_checkpoint,
)


EXPECTED_PARAMETERS = 3_865_908
EXPECTED_STATE_TENSORS = 80
CHECKPOINTS = {
    "rac_lsui_test400.pth": 0.30,
    "rac_uieb_test90.pth": 0.70,
    "rac_random_init_seed20260627.pth": 0.30,
}


def main() -> None:
    for name, expected_residual_scale in CHECKPOINTS.items():
        path = ROOT / "checkpoints" / name
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if set(payload) != {"state_dict", "architecture"}:
            raise RuntimeError(f"{name}: invalid top-level schema {sorted(payload)}")
        if set(payload["architecture"]) != set(RAC_ARCHITECTURE_FIELDS):
            raise RuntimeError(f"{name}: invalid architecture field set")
        if len(payload["state_dict"]) != EXPECTED_STATE_TENSORS:
            raise RuntimeError(
                f"{name}: checkpoint state tensors={len(payload['state_dict'])}"
            )
        if float(payload["architecture"]["residual_scale"]) != expected_residual_scale:
            raise RuntimeError(
                f"{name}: residual_scale={payload['architecture']['residual_scale']}"
            )

        model = load_rac_checkpoint(path).eval()
        parameters = count_parameters(model)
        state_tensors = len(model.state_dict())
        if parameters != EXPECTED_PARAMETERS or state_tensors != EXPECTED_STATE_TENSORS:
            raise RuntimeError(
                f"{name}: parameters={parameters}, state_tensors={state_tensors}"
            )
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 64, 64), torch.zeros(1, 3, 64, 64))["output"]
        if output.shape != (1, 3, 64, 64) or not torch.isfinite(output).all():
            raise RuntimeError(f"{name}: invalid output {tuple(output.shape)}")
        print(
            {
                "checkpoint": name,
                "parameters": parameters,
                "state_tensors": state_tensors,
                "output_shape": list(output.shape),
                "output_min": float(output.min()),
                "output_max": float(output.max()),
                "weights_only": True,
                "strict_load": True,
            }
        )


if __name__ == "__main__":
    main()
