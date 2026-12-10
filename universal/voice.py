from shared.voices import VoiceRef
from worker.model import EngineUnavailable
from worker.profile_cache import (MANIFEST_MAX_BYTES, PROFILE_MAX_BYTES, ProfileCache,
                                  deserialize_profile, profile_manifest, serialize_profile, verify_profile)

from .lifecycle import ModelError
from .media import blocking


async def enroll_with_model(model, timeout, reference, denoise, renew, lost):
    try:
        await model.load()
        if lost.is_set() or not await renew():
            return None
        destination = reference.with_name("profile.npz")
        await model.run({"enroll": {"reference": str(reference), "denoise": denoise,
                                    "destination": str(destination)}}, timeout=timeout)
    except (ModelError, TimeoutError) as error:
        raise EngineUnavailable("Enrollment engine unavailable") from error
    return await blocking(lambda: deserialize_profile(destination.read_bytes()))


class Voices:
    def __init__(self, redis, store, settings):
        self.redis = redis
        self.store, self.settings = store, settings
        self.cache = ProfileCache(settings.profile_cache_max_entries, settings.profile_cache_max_bytes)

    async def check(self, claim):
        tenant = claim.job["tenant"]
        voice = claim.job["spec"]["voice"]
        if "registry_key" not in voice:
            return None, {}
        registry_key = f"{self.settings.namespace}:voices:{tenant}:{voice['id']}"
        if registry_key != voice["registry_key"]:
            raise ValueError("voice_changed")
        record = await self.redis.hgetall(registry_key)
        if record.get("status") != "ready":
            raise ValueError("voice_changed")
        ref = VoiceRef.from_record(tenant, record)
        if (ref.voice_id != voice["id"] or ref.revision != voice["revision"]
                or ref.profile_sha256 != voice["sha256"] or ref.compatibility != voice["compatibility"]):
            self.cache.forget_voice(tenant, voice["id"])
            raise ValueError("voice_changed")
        return ref, record

    async def materialize(self, claim, directory):
        voice = claim.job["spec"]["voice"]
        ref, record = await self.check(claim)
        if ref is None:
            return voice["id"], None
        key = (ref.tenant, ref.voice_id, ref.revision, ref.profile_sha256)
        self.cache.forget_voice(ref.tenant, ref.voice_id, keep=key)
        profile = self.cache.get(key)
        if profile is None:
            blob = await blocking(self.store.get_private, ref.profile_key, PROFILE_MAX_BYTES)
            manifest = await blocking(self.store.get_private, ref.manifest_key, MANIFEST_MAX_BYTES)
            expected = profile_manifest(self.settings, record, ref.profile_sha256)
            profile = verify_profile(blob, manifest, ref.profile_sha256, expected)
            self.cache.put(key, profile)
        await self.check(claim)
        path = directory / "profile.npz"
        path.write_bytes(serialize_profile(profile))
        return voice["id"], str(path)
