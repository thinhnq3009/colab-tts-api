from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from redis.exceptions import NoPermissionError

from deploy.init_runtime import redis_acl
from shared.queue import Queue
from shared.voice_registry import VoiceRegistry
from shared.voices import attempt_prefix, clone_playback_namespace


@pytest.mark.asyncio
async def test_deployment_roles_can_enroll_and_serve_clone(redis_url):
    ns, compat, tenant = uuid4().hex, "0" * 64, "default"
    passwords = {"dispatcher": "dispatcher-test", "worker": "worker-test", "health": "health-test"}
    async with Redis.from_url(redis_url, decode_responses=True) as admin:
        names = {}
        for rule in redis_acl(ns, *passwords.values()).splitlines()[1:]:
            _, role, *permissions = rule.split()
            names[role] = ns + role
            await admin.execute_command("ACL", "SETUSER", names[role], *permissions)
        try:
            def connection(role):
                address = urlsplit(redis_url)
                return Redis(host=address.hostname, port=address.port, username=names[role],
                             password=passwords[role], decode_responses=True)

            async with connection("dispatcher") as api, connection("worker") as gpu:
                dispatch, worker = VoiceRegistry(api, ns), VoiceRegistry(gpu, ns)
                voice = "clone-" + str(uuid4())
                ref = f"voices/{tenant}/{voice}/upload/nonce/reference"
                metadata = {"reference_key": ref, "compatibility": compat, "name": "Fixture"}
                assert (await dispatch.create(tenant, voice, "idem", "body", metadata,
                                              60000, 8, 600000, 100))[0] == "created"
                await worker.setup(compat)
                assert (await dispatch.complete(tenant, voice, "", "etag", 60000, 4, 4))[1]["status"] == "queued"
                claim = await worker.claim("a", compat, 1000, 2, 1)
                assert await worker.renew(claim, 1000)
                prefix = attempt_prefix(ref, 1, claim.token)
                assert await worker.finish(claim, prefix + "/profile.npz", "a" * 64, prefix + "/manifest.json")
                assert (await dispatch.list_ready(tenant, compat))[0]["slug"] == voice
                assert (await worker.get(tenant, voice))["status"] == "ready"
                lane = clone_playback_namespace(ns, compat)
                sender, consumer = Queue(api, lane), Queue(gpu, lane)
                await consumer.setup()
                await consumer.heartbeat("b", 10000)
                assert (await sender.submit("digest", {}, 5000, 2))[0] == "queued"
                delivery = await consumer.claim("b", 2000, 2, 1)
                assert await consumer.finish(delivery, "audio/result", 30000)
                assert await sender.cached("digest") == "audio/result"
                assert await dispatch.delete(tenant, voice)
                await worker.sweep()
                tasks = await worker.cleanup_due()
                assert {task.key for task in tasks} == {prefix + "/profile.npz", prefix + "/manifest.json"}
                for task in tasks:
                    await worker.finish_cleanup(task)
                with pytest.raises(NoPermissionError):
                    await gpu.get("another-deployment:voices:default")
        finally:
            await admin.execute_command("ACL", "DELUSER", *names.values())
