"""Replace only the federation release in the archived market simulator."""

import math

import torch

from governor_model import Governor, _avg_state_dict


class AccountedGovernor(Governor):
    def initialize_privacy(self, insurers, generator):
        """Capture a data-independent reference before training, without broadcasting it."""
        self._roster = tuple(insurer.id for insurer in insurers)
        self._privacy_noise = generator
        self._release_count = 0
        self.global_risk_weights = {
            key: tensor.detach().cpu().clone()
            for key, tensor in insurers[0].get_risk_weights().items()
        }

    @property
    def release_count(self):
        return self._release_count

    @torch.no_grad()
    def federated_round_risk(self, insurers, client_sizes, dp_sigma=0.0, clip_C=1.0):
        if tuple(insurer.id for insurer in insurers) != self._roster:
            raise ValueError("The release roster must match the initial roster")
        if not math.isfinite(clip_C) or clip_C <= 0:
            raise ValueError("The clipping norm must be positive and finite")
        if not math.isfinite(dp_sigma) or dp_sigma < 0:
            raise ValueError("The noise standard deviation must be nonnegative and finite")

        base = self.global_risk_weights
        counts = [max(1, int(client_sizes.get(insurer.id, 0))) for insurer in insurers]
        total = sum(counts)
        weights = [count / total for count in counts]
        deltas = []
        for insurer in insurers:
            local = insurer.get_risk_weights()
            delta = {key: local[key].double() - value for key, value in base.items()}
            norm = torch.linalg.vector_norm(torch.cat([value.flatten() for value in delta.values()])).item()
            if math.isfinite(norm):
                scale = clip_C / max(clip_C, norm)
                deltas.append({key: scale * value for key, value in delta.items()})
            else:
                deltas.append({key: torch.zeros_like(value) for key, value in delta.items()})
        aggregate = _avg_state_dict(deltas, weights=weights)
        if dp_sigma:
            for key, value in aggregate.items():
                value.add_(torch.randn(value.shape, dtype=value.dtype, generator=self._privacy_noise), alpha=dp_sigma)
        self.global_risk_weights = {
            key: (value + aggregate[key]).to(value.dtype) for key, value in base.items()
        }
        for insurer in insurers:
            insurer.set_risk_weights(self.global_risk_weights)
        self._release_count += 1
