from dataclasses import dataclass


@dataclass(frozen=True)
class AccumulationSchedule:
    raw_micro_batches: int
    grad_accum_steps: int
    usable_micro_batches: int
    optimizer_steps: int

    def _validate_micro_batch_number(self, micro_batch_number: int) -> None:
        if not isinstance(micro_batch_number, int) or isinstance(
                micro_batch_number, bool):
            raise ValueError("micro_batch_number must be an integer")
        if not 1 <= micro_batch_number <= self.usable_micro_batches:
            raise ValueError(
                "micro_batch_number must be between 1 and "
                f"{self.usable_micro_batches}"
            )

    def is_window_start(self, micro_batch_number: int) -> bool:
        self._validate_micro_batch_number(micro_batch_number)
        return (micro_batch_number - 1) % self.grad_accum_steps == 0

    def is_update_boundary(self, micro_batch_number: int) -> bool:
        self._validate_micro_batch_number(micro_batch_number)
        return micro_batch_number % self.grad_accum_steps == 0


def build_accumulation_schedule(
        raw_micro_batches: int,
        grad_accum_steps: int,
) -> AccumulationSchedule:
    if (not isinstance(raw_micro_batches, int)
            or isinstance(raw_micro_batches, bool)
            or raw_micro_batches < 1):
        raise ValueError("raw_micro_batches must be a positive integer")
    if (not isinstance(grad_accum_steps, int)
            or isinstance(grad_accum_steps, bool)
            or grad_accum_steps < 1):
        raise ValueError("grad_accum_steps must be a positive integer")

    usable_micro_batches = (
        raw_micro_batches
        - raw_micro_batches % grad_accum_steps
    )
    if usable_micro_batches == 0:
        raise ValueError(
            "dataloader does not contain one complete optimizer update"
        )

    return AccumulationSchedule(
        raw_micro_batches=raw_micro_batches,
        grad_accum_steps=grad_accum_steps,
        usable_micro_batches=usable_micro_batches,
        optimizer_steps=usable_micro_batches // grad_accum_steps,
    )
