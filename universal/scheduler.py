import asyncio
import logging
import shutil
import time
from dataclasses import dataclass

import psutil

from .config import cpu_runtime
from .media import blocking, command
from .queue import CPU, GPU
from .lifecycle import State

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Resources:
    total: int
    used: int
    free: int
    utilization: int
    ram_free: int
    ram_used: int
    disk_free: int
    cpu: float


def sample(directory):
    if cpu_runtime():
        ram = psutil.virtual_memory()
        return Resources(0, 0, 0, 0, ram.available, ram.used,
                         shutil.disk_usage(directory).free, psutil.cpu_percent())
    data = command(["nvidia-smi", "--id=0",
                    "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits"], capture=True, timeout=5)
    total, used, free, utilization = map(int, data.decode().strip().split(","))
    ram = psutil.virtual_memory()
    return Resources(total, used, free, utilization, ram.available, ram.used,
                     shutil.disk_usage(directory).free, psutil.cpu_percent())


class BatchController:
    def __init__(self, limits, adaptive):
        self.maximum = limits
        self.size = {kind: 1 if adaptive else value for kind, value in limits.items()}
        self.adaptive = adaptive
        self.streak = dict.fromkeys(limits, 0)

    def oom(self, kind):
        self.size[kind] = max(1, self.size[kind] // 2)
        self.streak[kind] = 0

    def success(self, kind, headroom):
        if self.adaptive and headroom:
            self.streak[kind] += 1
            if self.streak[kind] >= 8:
                self.size[kind] = min(self.maximum[kind], self.size[kind] + 1)
                self.streak[kind] = 0


class Scheduler:
    def __init__(self, mode, models, batches, peaks, pair, directory, *, margin=0.15,
                 quantum=60, max_wait=120, minimum_ram=1<<30, minimum_disk=2<<30, gpu_limit=3):
        self.mode, self.models, self.batches = mode, models, batches
        self.peaks, self.pair, self.directory = peaks, pair, directory
        self.margin, self.quantum, self.max_wait = margin, quantum, max_wait
        self.minimum_ram, self.minimum_disk = minimum_ram, minimum_disk
        self.phase, self.phase_since, self.sequential_job = None, 0, None
        self.resources, self.sampled_at = None, 0
        self.cooldown_until = 0
        self.gpu_limit = gpu_limit
        # TTS and voice enrollment share one process, including the merged voice.
        self.replicas = {f"{kind}:{index}": model.replica()
                         for kind, model in models.items() for index in range(2, gpu_limit + 1)
                         if mode == "parallel" and kind != "tts"}
        self.phase_rates = {}
        self.concurrent_rates = {}

    @property
    def gpu_slots(self):
        return {**self.models, **self.replicas}

    @property
    def parallel_limit(self):
        return 1 if time.monotonic() < self.cooldown_until else self.gpu_limit

    async def refresh(self):
        now = time.monotonic()
        if now - self.sampled_at >= 2:
            self.resources = await blocking(sample, self.directory)
            self.sampled_at = now
        return self.resources

    def select(self, candidates, busy):
        age = time.time() * 1000
        ordered = sorted(candidates, key=lambda c: (c.queued_at - 5000*c.priority, c.kind, c.job_id))
        cpu = [c for c in ordered if c.kind in CPU and c.kind not in busy]
        gpu = [c for c in ordered if c.kind in self.models and (self.mode == "parallel" or c.kind not in busy)]
        if self.mode == "sequential":
            if busy:
                return []
            all_ready = [c for c in ordered if c in cpu or c in gpu]
            if not all_ready:
                return []
            chosen = next((c for c in all_ready if c.job_id == self.sequential_job), all_ready[0])
            self.sequential_job = chosen.job_id
            return [chosen]
        selected_cpu = []
        for kinds in ({"prepare", "render"}, {"join", "translate"}):
            if not set(busy).intersection(kinds):
                selected_cpu.extend([c for c in cpu if c.kind in kinds][:1])
        if self.mode == "parallel":
            active = self.gpu_slots.keys() & busy.keys()
            return selected_cpu + (gpu if len(active) < self.parallel_limit else [])
        active_gpu = set(busy).intersection(GPU)
        pair_enabled = bool(self.pair and time.monotonic() >= self.cooldown_until)
        if active_gpu:
            if pair_enabled and len(active_gpu) == 1 and active_gpu <= set(self.pair):
                gpu = [c for c in gpu if c.kind in self.pair]
            else:
                gpu = []
        if not gpu:
            return selected_cpu
        oldest = gpu[0]
        same_phase = next((c for c in gpu if c.kind == self.phase), None)
        if (same_phase and age - oldest.queued_at < self.max_wait * 1000
                and time.monotonic() - self.phase_since < self.quantum):
            oldest = same_phase
        return [*selected_cpu, oldest]

    async def assign(self, kind, busy, *, primary_only=False):
        if self.mode != "parallel" or kind not in self.models:
            return kind if await self.reserve(kind, busy) else None

        slots = self.gpu_slots
        active = slots.keys() & busy.keys()
        limit = self.parallel_limit
        if len(active) >= limit:
            return None

        def peak(slot):
            return self.peaks[slots[slot].kind]

        def ready(slot):
            model = slots[slot]
            return (model.state in {State.READY, State.IDLE, State.RUNNING}
                    and (model.process is None or model.process.returncode is None))

        available = [slot for slot, model in slots.items() if slot not in active and model.kind == kind
                     and (not primary_only or slot == kind)]
        if not available:
            return None
        chosen = next((slot for slot in available if ready(slot)), available[0])
        # A single cold start at a time bounds the host RAM spike and serializes cache writes.
        if not ready(chosen) and any(not ready(slot) for slot in active):
            return None

        stats = await self.refresh()
        if stats.disk_free < self.minimum_disk:
            return None
        safety = stats.total * self.margin
        if sum(map(peak, active | {chosen})) + safety > stats.total:
            return None
        # A sample taken before warm-up may omit some or all of a child's allocation.
        active_reserve = sum(peak(slot) for slot in active if not ready(slot)
                             or slots[slot].loaded_at >= self.sampled_at)
        needed = safety + active_reserve + (0 if ready(chosen) else peak(chosen))

        idle = [slot for slot, model in slots.items()
                if slot not in active and slot != chosen and model.process is not None]
        for slot in idle:
            if limit != 1 and stats.free >= needed and stats.ram_free >= self.minimum_ram:
                break
            await slots[slot].close()
            self.sampled_at = 0
            stats = await self.refresh()
        if (len(active) >= self.parallel_limit or stats.free < needed
                or stats.ram_free < self.minimum_ram or stats.disk_free < self.minimum_disk):
            return None
        return chosen

    async def reserve(self, kind, busy):
        if cpu_runtime():
            if busy:
                return False
            # Free the previous engine before checking RAM for the next cold start.
            for other, model in self.models.items():
                if other != kind and model.process is not None:
                    await model.close()
                    self.sampled_at = 0
            stats = await self.refresh()
            needed = self.minimum_ram
            if kind in self.models and self.models[kind].process is None:
                needed += self.peaks[kind] * 1024**2
            return stats.disk_free >= self.minimum_disk and stats.ram_free >= needed
        stats = await self.refresh()
        if stats.disk_free < self.minimum_disk or stats.ram_free < self.minimum_ram:
            return False
        if kind not in self.models:
            return True
        active = set(busy).intersection(GPU)
        keep = set(self.pair) if active or self.pair and kind in self.pair and time.monotonic() >= self.cooldown_until else {kind}
        evicted = False
        for other, model in self.models.items():
            if other not in keep and other not in active and model.process is not None:
                await model.close()
                evicted = True
        if evicted:
            self.sampled_at = 0
            stats = await self.refresh()
        wanted = self.models[kind]
        resident = wanted.state in {State.READY, State.IDLE}
        safety = stats.total * self.margin
        additional = 0 if resident else self.peaks[kind]
        # On a stale sample, reserve the configured peaks of GPU children still starting.
        reserved = sum(self.peaks[other] for other in active if self.models[other].state == State.LOADING)
        if active and sum(self.peaks[other] for other in active | {kind}) + safety > stats.total:
            return False
        if stats.free < additional + safety + reserved:
            for other in keep - active - {kind}:
                model = self.models[other]
                if model.process is not None:
                    await model.close()
                    self.sampled_at = 0
            stats = await self.refresh()
            if stats.free < additional + safety + reserved:
                return False
        if kind != self.phase and not active:
            self.phase, self.phase_since = kind, time.monotonic()
        return True

    def oom(self, kind):
        self.batches.oom(kind)
        if self.mode in {"adaptive", "parallel"}:
            self.cooldown_until = time.monotonic() + 300
        self.sampled_at = 0

    def observe(self, kind, units, elapsed, overlapping):
        if self.mode != "adaptive" or kind not in self.pair or units < 1 or elapsed <= 0:
            return
        rates = self.concurrent_rates if overlapping else self.phase_rates
        rates.setdefault(kind, []).append(units / elapsed)
        rates[kind] = rates[kind][-8:]
        if all(len(self.phase_rates.get(engine, ())) >= 4 and len(self.concurrent_rates.get(engine, ())) >= 4
               for engine in self.pair):
            def throughput(observations):
                return sum(sum(observations[engine])/len(observations[engine]) for engine in self.pair)
            if throughput(self.concurrent_rates) < 0.90 * throughput(self.phase_rates):
                self.cooldown_until = time.monotonic() + 300
                self.concurrent_rates.clear()
                LOG.info("adaptive_phase_fallback reason=throughput")

    def batch(self, kind):
        return 1 if self.mode == "sequential" else self.batches.size.get(kind, 1)

    async def success(self, kind):
        if kind in self.models and self.resources:
            stats = self.resources
            self.batches.success(kind, stats.free > (self.margin + 0.15) * stats.total)

    async def close(self):
        await asyncio.gather(*(model.close() for model in self.gpu_slots.values()))
