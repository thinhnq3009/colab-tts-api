-- Registry and enrollment transitions run atomically on the existing Redis primary.
local ns = KEYS[1]
local op = ARGV[1]
local group = 'voice-enrollers'
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local pending = ns .. 'voice-clone:pending'
local active = ns .. 'voice-clone:active'
local cleanup = ns .. 'voice-clone:cleanup'
local cleanup_items = cleanup .. ':items'
local function voice(member) return ns .. 'voices:' .. member end
local function key(tenant, suffix) return ns .. 'voices:' .. tenant .. ':' .. suffix end
local function stream(compat) return ns .. 'voice-clone:jobs:' .. compat end
local function record(j)
    local fields = redis.call('HGETALL', j)
    local result = {}
    for i = 1, #fields, 2 do result[fields[i]] = fields[i + 1] end
    return result
end

local function schedule(id, object_key, at, all_versions)
    if object_key and object_key ~= '' then
        redis.call('HSET', cleanup_items, id, cjson.encode({key = object_key, all_versions = all_versions}))
        redis.call('ZADD', cleanup, at, id)
    end
end

local function remove_cleanup(id)
    redis.call('ZREM', cleanup, id)
    redis.call('HDEL', cleanup_items, id)
end

local function schedule_reference(j, member)
    local ref, expires = unpack(redis.call('HMGET', j, 'reference_key', 'upload_deadline_ms'))
    -- The upload form remains writable until it expires. Delete all versions after that.
    schedule('reference:' .. member, ref, math.max(now, tonumber(expires)) + 60000, true)
end

local function stop_job(j, member, tenant, entry, compatibility)
    if entry then
        redis.call('XACK', stream(compatibility), group, entry)
        redis.call('XDEL', stream(compatibility), entry)
    end
    redis.call('ZREM', active, member)
    redis.call('ZREM', key(tenant, 'active'), member)
    redis.call('HDEL', j, 'token', 'lease', 'worker', 'entry')
end

local function check_expiry(member)
    local j = voice(member)
    local status, upload_deadline, job_deadline, tenant, entry, compat = unpack(
        redis.call('HMGET', j, 'status', 'upload_deadline_ms', 'deadline_ms', 'tenant', 'entry', 'compatibility')
    )
    if status == 'upload_pending' and tonumber(upload_deadline) <= now then
        local retention = redis.call('HGET', j, 'upload_record_retention_ms')
        redis.call('HSET', j, 'status', 'expired', 'updated_at_ms', now)
        redis.call('ZREM', pending, member)
        schedule_reference(j, member)
        redis.call('SREM', key(tenant, 'resources'), member)
        if retention then redis.call('PEXPIRE', j, retention) end
    elseif (status == 'queued' or status == 'cloning') and tonumber(job_deadline) <= now then
        redis.call('HSET', j, 'status', 'failed', 'error_code', 'enrollment_expired', 'updated_at_ms', now)
        stop_job(j, member, tenant, entry, compat)
        schedule_reference(j, member)
    end
end

local function sweep()
    for _, member in ipairs(redis.call('ZRANGEBYSCORE', pending, '-inf', now, 'LIMIT', 0, 32)) do
        check_expiry(member)
    end
    for _, member in ipairs(redis.call('ZRANGEBYSCORE', active, '-inf', now, 'LIMIT', 0, 32)) do
        check_expiry(member)
    end
end

if op == 'sweep' then
    sweep()
    return 1
elseif op == 'cleanup_due' then
    local items = {}
    for _, id in ipairs(redis.call('ZRANGEBYSCORE', cleanup, '-inf', now, 'LIMIT', 0, ARGV[2])) do
        table.insert(items, {id, redis.call('HGET', cleanup_items, id)})
    end
    return items
elseif op == 'finish_cleanup' then
    remove_cleanup(ARGV[2])
    return 1
elseif op == 'list' then
    local tenant, compat = ARGV[2], ARGV[3]
    local result = {}
    for _, member in ipairs(redis.call('ZRANGE', key(tenant, 'ready'), 0, -1)) do
        local j = voice(member)
        local id, name, status, profile_compat = unpack(redis.call('HMGET', j, 'id', 'name', 'status', 'compatibility'))
        if status == 'ready' and profile_compat == compat then table.insert(result, {id, name}) end
    end
    return result
end

local tenant, id = ARGV[2], ARGV[3]
local member = tenant .. ':' .. id
local j = voice(member)

if op == 'create' then
    local idem = ns .. 'voice-clone:idem:' .. tenant .. ':' .. ARGV[4]
    local previous_digest, previous_member = unpack(redis.call('HMGET', idem, 'digest', 'member'))
    if previous_member then
        if previous_digest ~= ARGV[5] then return {'conflict'} end
        check_expiry(previous_member)
        return {'replay', cjson.encode(record(voice(previous_member))), now}
    end
    sweep()
    if redis.call('SCARD', key(tenant, 'resources')) >= tonumber(ARGV[8]) then return {'full'} end
    local rate = ns .. 'voice-clone:rate:' .. tenant .. ':' .. math.floor(now / 60000)
    if redis.call('INCR', rate) == 1 then redis.call('PEXPIRE', rate, 60000) end
    if tonumber(redis.call('GET', rate)) > tonumber(ARGV[10]) then return {'full'} end
    redis.call('HSET', idem, 'digest', ARGV[5], 'member', member)
    redis.call('PEXPIRE', idem, ARGV[9])
    local upload_deadline = now + tonumber(ARGV[7])
    redis.call('HSET', j, 'tenant', tenant, 'id', id, 'status', 'upload_pending', 'revision', 1,
               'created_at_ms', now, 'updated_at_ms', now, 'upload_deadline_ms', upload_deadline,
               'upload_record_retention_ms', ARGV[9], 'attempt', 0)
    for field, value in pairs(cjson.decode(ARGV[6])) do redis.call('HSET', j, field, value) end
    redis.call('ZADD', pending, upload_deadline, member)
    redis.call('SADD', key(tenant, 'resources'), member)
    return {'created', cjson.encode(record(j)), now}
end

check_expiry(member)
local state, deadline, lease, token, entry, compat = unpack(
    redis.call('HMGET', j, 'status', 'deadline_ms', 'lease', 'token', 'entry', 'compatibility')
)

if op == 'get' then return redis.call('HGETALL', j) end
if op == 'complete' then
    if not state then return {'missing'} end
    if state ~= 'upload_pending' then return {'current', cjson.encode(record(j))} end
    sweep()
    if redis.call('ZCARD', active) >= tonumber(ARGV[7])
       or redis.call('ZCARD', key(tenant, 'active')) >= tonumber(ARGV[8]) then return {'full'} end
    local sid = redis.call('XADD', stream(compat), '*', 'voice_id', id, 'tenant', tenant)
    deadline = now + tonumber(ARGV[6])
    redis.call('HSET', j, 'status', 'queued', 'updated_at_ms', now, 'queued_at_ms', now, 'deadline_ms', deadline, 'entry', sid,
               'reference_version', ARGV[4], 'reference_etag', ARGV[5])
    redis.call('ZREM', pending, member)
    redis.call('ZADD', active, deadline, member)
    redis.call('ZADD', key(tenant, 'active'), deadline, member)
    return {'queued', cjson.encode(record(j))}
elseif op == 'delete' then
    if not state then return 0 end
    if state ~= 'deleted' then
        stop_job(j, member, tenant, entry, compat)
        redis.call('ZREM', pending, member)
        redis.call('SREM', key(tenant, 'resources'), member)
        redis.call('ZREM', key(tenant, 'ready'), member)
        schedule_reference(j, member)
        local profile_key, manifest_key = unpack(redis.call('HMGET', j, 'profile_key', 'manifest_key'))
        schedule('deleted-profile:' .. member, profile_key, now, true)
        schedule('deleted-manifest:' .. member, manifest_key, now, true)
        local created = redis.call('HGET', j, 'created_at_ms')
        redis.call('DEL', j)
        redis.call('HSET', j, 'id', id, 'tenant', tenant, 'status', 'deleted',
                   'created_at_ms', created, 'updated_at_ms', now)
        redis.call('PUBLISH', ns .. 'voice-clone:done', member)
    end
    return 1
end

if op == 'begin' then
    local claim_compat, stream_id, worker, fence = ARGV[4], ARGV[5], ARGV[6], ARGV[7]
    local lease_ms, max_attempts = tonumber(ARGV[8]), tonumber(ARGV[9])
    if (state ~= 'queued' and state ~= 'cloning') or entry ~= stream_id or claim_compat ~= compat then
        redis.call('XACK', stream(claim_compat), group, stream_id)
        redis.call('XDEL', stream(claim_compat), stream_id)
        return false
    end
    if lease and tonumber(lease) > now then return false end
    if redis.call('HINCRBY', j, 'attempt', 1) > max_attempts then
        stop_job(j, member, tenant, entry, compat)
        redis.call('HSET', j, 'status', 'failed', 'error_code', 'attempts_exhausted', 'updated_at_ms', now)
        schedule_reference(j, member)
        redis.call('PUBLISH', ns .. 'voice-clone:done', member)
        return false
    end
    local reference, revision = unpack(redis.call('HMGET', j, 'reference_key', 'revision'))
    local prefix = string.gsub(reference, '/upload/[^/]+/reference$', '/revisions/' .. revision .. '/attempts/' .. fence)
    -- Schedule any possible write before handing out the fence. Commit removes these tasks.
    schedule('attempt-profile:' .. fence, prefix .. '/profile.npz', tonumber(deadline) + 60000, true)
    schedule('attempt-manifest:' .. fence, prefix .. '/manifest.json', tonumber(deadline) + 60000, true)
    redis.call('HSET', j, 'status', 'cloning', 'updated_at_ms', now, 'worker', worker, 'token', fence,
               'lease', now + lease_ms)
    return {cjson.encode(record(j)), now}
end

if state ~= 'cloning' or token ~= ARGV[4] or tonumber(lease) <= now then return 0 end
if op == 'renew' then
    redis.call('HSET', j, 'lease', now + tonumber(ARGV[5]))
    redis.call('XCLAIM', stream(compat), group, 'replicas', 0, entry, 'JUSTID')
elseif op == 'finish' then
    local reference, revision = unpack(redis.call('HMGET', j, 'reference_key', 'revision'))
    local prefix = string.gsub(reference, '/upload/[^/]+/reference$', '/revisions/' .. revision .. '/attempts/' .. token)
    if ARGV[5] ~= prefix .. '/profile.npz' or ARGV[7] ~= prefix .. '/manifest.json' then return 0 end
    redis.call('HSET', j, 'status', 'ready', 'updated_at_ms', now, 'profile_key', ARGV[5],
               'profile_sha256', ARGV[6], 'manifest_key', ARGV[7])
    redis.call('ZADD', key(tenant, 'ready'), now, member)
    remove_cleanup('attempt-profile:' .. token)
    remove_cleanup('attempt-manifest:' .. token)
    stop_job(j, member, tenant, entry, compat)
    schedule_reference(j, member)
    redis.call('PUBLISH', ns .. 'voice-clone:done', member)
elseif op == 'fail' then
    if ARGV[6] == '1' and tonumber(redis.call('HGET', j, 'attempt')) < tonumber(ARGV[7]) then
        redis.call('HSET', j, 'status', 'queued', 'lease', 0, 'updated_at_ms', now, 'queued_at_ms', now)
        redis.call('HDEL', j, 'token', 'worker')
        redis.call('XCLAIM', stream(compat), group, 'replicas', 0, entry, 'TIME', 1, 'JUSTID')
    else
        redis.call('HSET', j, 'status', 'failed', 'error_code', ARGV[5], 'updated_at_ms', now)
        stop_job(j, member, tenant, entry, compat)
        schedule_reference(j, member)
        redis.call('PUBLISH', ns .. 'voice-clone:done', member)
    end
end
return 1
