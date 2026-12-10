"""Split-invariant micro-batch cooling gradient accumulation, norm clipping, and LR decay."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Mapping

from diecast_cavity_align.die_zone_reducer.models import ZoneThermalSummary

from .models import (
    CoolingLoopRule,
    CoolingScheduleState,
    LoopGradientStep,
    SchedulerRuleMismatchError,
)

_SCHED_PREC = 40
_QUANT_18 = Decimal("1e-18")


def _dec(val: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = _SCHED_PREC
        return Decimal(repr(float(val))).quantize(_QUANT_18, rounding=ROUND_HALF_EVEN)


class CoolingGradientScheduler:
    """Accumulates micro-batch cooling loop gradients with split-invariant norm clipping."""

    def __init__(
        self,
        rule: CoolingLoopRule | None = None,
        initial_flows: Mapping[str, float] | None = None,
        default_flow_lpm: float = 18.0,
    ) -> None:
        self._rule = rule or CoolingLoopRule()
        self._default_flow = float(default_flow_lpm)
        self._global_step = 0
        self._total_clipped_steps = 0
        self._purged_buffer_events = 0
        self._zone_flows: dict[str, Decimal] = {
            zone_id: _dec(flow) for zone_id, flow in (initial_flows or {}).items()
        }
        # Exact Decimal pending buffers: weighted gradient sum and sample weight sum per zone
        self._pending_weighted_grad: dict[str, Decimal] = {}
        self._pending_weight: dict[str, int] = {}

    @property
    def rule(self) -> CoolingLoopRule:
        return self._rule

    @property
    def global_step(self) -> int:
        return self._global_step

    def current_learning_rate(self, step: int | None = None) -> float:
        """Deterministic exponential learning-rate schedule keyed by global update step."""
        s = self._global_step if step is None else int(step)
        return self._rule.base_lr * (self._rule.decay_rate ** max(0, s))

    def switch_rule_version(
        self,
        new_rule: CoolingLoopRule,
        restore_flows: Mapping[str, float] | None = None,
        restore_step: int | None = None,
        restore_total_clipped_steps: int | None = None,
    ) -> int:
        """Switch or roll back rule version and purge any stale un-flushed micro-batch gradients."""
        purged_samples = sum(self._pending_weight.values())
        if purged_samples > 0:
            self._purged_buffer_events += 1
        self._pending_weighted_grad.clear()
        self._pending_weight.clear()
        self._rule = new_rule
        if restore_flows is not None:
            self._zone_flows = {z: _dec(v) for z, v in restore_flows.items()}
        if restore_step is not None:
            self._global_step = max(0, int(restore_step))
        if restore_total_clipped_steps is not None:
            self._total_clipped_steps = max(0, int(restore_total_clipped_steps))
        return purged_samples

    def accumulate_micro_batch(
        self,
        zone_summaries: Mapping[str, ZoneThermalSummary],
    ) -> dict[str, int]:
        """Accumulate sample-weighted thermal gradients from a micro-batch without stepping yet."""
        with localcontext() as ctx:
            ctx.prec = _SCHED_PREC
            target_flux = _dec(self._rule.target_flux_kw_m2)
            target_temp = _dec(self._rule.target_temp_c)
            k_flux = _dec(self._rule.flux_gain)
            k_temp = _dec(self._rule.temp_gain)

            for zone_id in sorted(zone_summaries):
                summary = zone_summaries[zone_id]
                if summary.rule_version != self._rule.rule_version:
                    raise SchedulerRuleMismatchError(
                        f"Zone {zone_id} summary rule_version={summary.rule_version} "
                        f"does not match scheduler rule_version={self._rule.rule_version}"
                    )
                if summary.count <= 0:
                    continue
                if zone_id not in self._zone_flows:
                    self._zone_flows[zone_id] = _dec(self._default_flow)

                # Linear gradient in (mean_flux, mean_temp_c): weight-multiplying makes micro-batch sums exact
                grad_unit = (
                    k_flux * (_dec(summary.mean_flux) - target_flux)
                    + k_temp * (_dec(summary.mean_temp_c) - target_temp)
                )
                weighted = grad_unit * Decimal(summary.count)
                self._pending_weighted_grad[zone_id] = (
                    self._pending_weighted_grad.get(zone_id, Decimal(0)) + weighted
                )
                self._pending_weight[zone_id] = self._pending_weight.get(zone_id, 0) + summary.count

        return dict(sorted(self._pending_weight.items()))

    def apply_accumulated_step(self) -> dict[str, LoopGradientStep]:
        """Normalize accumulated gradients, apply global L2 norm clipping, and update valve flows."""
        active_zones = sorted(z for z, w in self._pending_weight.items() if w > 0)
        if not active_zones:
            return {}

        lr = self.current_learning_rate()
        max_norm = max(0.0, float(self._rule.max_grad_norm))
        min_flow = _dec(self._rule.min_flow_lpm)
        max_flow = _dec(self._rule.max_flow_lpm)

        with localcontext() as ctx:
            ctx.prec = _SCHED_PREC
            mean_grads: dict[str, Decimal] = {}
            sq_norm_dec = Decimal(0)
            for zone_id in active_zones:
                w = Decimal(self._pending_weight[zone_id])
                g = self._pending_weighted_grad[zone_id] / w
                mean_grads[zone_id] = g
                sq_norm_dec += g * g

            raw_norm = math.sqrt(float(sq_norm_dec)) if sq_norm_dec > Decimal(0) else 0.0
            was_clipped = max_norm > 0.0 and raw_norm > max_norm
            scale_dec = (
                _dec(max_norm) / _dec(raw_norm)
                if was_clipped and raw_norm > 0.0
                else Decimal(1)
            )
            clipped_norm = min(raw_norm, max_norm) if was_clipped else raw_norm
            lr_dec = _dec(lr)

            steps: dict[str, LoopGradientStep] = {}
            next_step_idx = self._global_step + 1
            for zone_id in active_zones:
                raw_g = mean_grads[zone_id]
                clipped_g = raw_g * scale_dec
                delta_flow = lr_dec * clipped_g
                current_flow = self._zone_flows.get(zone_id, _dec(self._default_flow))
                updated_flow = current_flow + delta_flow
                if updated_flow < min_flow:
                    updated_flow = min_flow
                elif updated_flow > max_flow:
                    updated_flow = max_flow
                self._zone_flows[zone_id] = updated_flow

                steps[zone_id] = LoopGradientStep(
                    zone_id=zone_id,
                    step_index=next_step_idx,
                    rule_version=self._rule.rule_version,
                    effective_samples=self._pending_weight[zone_id],
                    raw_grad=float(raw_g),
                    clipped_grad=float(clipped_g),
                    global_raw_norm=raw_norm,
                    global_clipped_norm=clipped_norm,
                    applied_lr=lr,
                    delta_flow_lpm=float(updated_flow - current_flow),
                    recommended_flow_lpm=float(updated_flow),
                    was_clipped=was_clipped,
                )

        self._global_step += 1
        if was_clipped:
            self._total_clipped_steps += 1
        self._pending_weighted_grad.clear()
        self._pending_weight.clear()
        return steps

    def step_once(
        self,
        zone_summaries: Mapping[str, ZoneThermalSummary],
    ) -> dict[str, LoopGradientStep]:
        """Convenience helper for single full-batch accumulation followed immediately by step."""
        self.accumulate_micro_batch(zone_summaries)
        return self.apply_accumulated_step()

    def snapshot_state(self) -> CoolingScheduleState:
        return CoolingScheduleState(
            rule_version=self._rule.rule_version,
            global_step=self._global_step,
            zone_flows={z: float(v) for z, v in sorted(self._zone_flows.items())},
            pending_samples=dict(sorted(self._pending_weight.items())),
            total_clipped_steps=self._total_clipped_steps,
            purged_buffer_events=self._purged_buffer_events,
        )
