-- All state transitions are atomic on a single Redis primary.
local ns = KEYS[1]
local op = ARGV[1]
local group = 'tts-workers'
local stream = ns .. 'live'
local active = ns .. 'active'
local entries = ns .. 'entries'
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local function job(id) return ns .. 'job:' .. id end

local function terminate(id, state)
    local j = job(id)
    local digest = redis.call('HGET', j, 'digest')
    -- The stream may outlive its expiring payload during a prolonged outage.
    local sid = redis.call('HGET', entries, id) or redis.call('HGET', j, 'entry')
    if sid then
        redis.call('XACK', stream, group, sid)
        redis.call('XDEL', stream, sid)
        redis.call('HDEL', entries, id)
    end
    if digest then
        local flight = ns .. 'flight:' .. digest
        if redis.call('GET', flight) == id then redis.call('DEL', flight) end
        redis.call('HSET', j, 'state', state)
        redis.call('HDEL', j, 'payload', 'token', 'worker', 'lease')
    end
    redis.call('ZREM', active, id)
    redis.call('PUBLISH', ns .. 'done', id)
end

if op == 'submit' then
    local digest, payload, timeout, cap, id, retention = unpack(ARGV, 2)
    local key = redis.call('GET', ns .. 'cache:' .. digest)
    if key then return {'hit', key} end
    -- The active set is bounded by admission capacity. Clean even with no workers.
    for _, old in ipairs(redis.call('ZRANGEBYSCORE', active, '-inf', now)) do
        terminate(old, 'expired')
    end
    local flight = ns .. 'flight:' .. digest
    local owner = redis.call('GET', flight)
    if owner then return {'joined', owner} end
    if redis.call('ZCOUNT', ns .. 'workers', '(' .. now, '+inf') == 0 then
        return {'offline', ''}
    end
    if redis.call('ZCARD', active) >= tonumber(cap) then return {'full', ''} end
    local sid = redis.call('XADD', stream, '*', 'job', id)
    redis.call('HSET', entries, id, sid)
    redis.call('HSET', job(id), 'digest', digest, 'payload', payload, 'deadline', now + timeout,
               'entry', sid, 'state', 'queued', 'attempt', 0)
    redis.call('PEXPIRE', job(id), tonumber(timeout) + tonumber(retention))
    redis.call('SET', flight, id, 'PX', timeout)
    redis.call('ZADD', active, now + timeout, id)
    return {'queued', id}
elseif op == 'heartbeat' or op == 'available' then
    local workers = ns .. 'workers'
    redis.call('ZREMRANGEBYSCORE', workers, '-inf', now)
    if op == 'heartbeat' then redis.call('ZADD', workers, now + ARGV[3], ARGV[2]) end
    return redis.call('ZCARD', workers)
end

local id = ARGV[2]
local j = job(id)
local state, deadline, lease, token = unpack(redis.call('HMGET', j, 'state', 'deadline', 'lease', 'token'))
if state ~= 'running' and state ~= 'queued' then
    if op == 'begin' then
        -- The job hash can expire while the entire deployment is offline.
        redis.call('XACK', stream, group, ARGV[7])
        redis.call('XDEL', stream, ARGV[7])
    end
    return false
end
if tonumber(deadline) <= now then
    terminate(id, 'expired')
    return false
end
if op == 'begin' then
    if lease and tonumber(lease) > now then return false end
    if redis.call('HINCRBY', j, 'attempt', 1) > tonumber(ARGV[6]) then
        terminate(id, 'failed')
        return false
    end
    redis.call('HSET', j, 'state', 'running', 'worker', ARGV[3], 'token', ARGV[4], 'lease', now + ARGV[5])
    return redis.call('HMGET', j, 'digest', 'payload', 'deadline')
end
if state ~= 'running' or token ~= ARGV[3] or tonumber(lease) <= now then return false end
if op == 'renew' then
    redis.call('HSET', j, 'lease', now + ARGV[4])
    redis.call('XCLAIM', stream, group, 'replicas', 0, redis.call('HGET', j, 'entry'), 'JUSTID')
elseif op == 'finish' then
    if ARGV[6] then
        local vstate, revision, checksum, compat = unpack(
            redis.call('HMGET', ARGV[6], 'status', 'revision', 'profile_sha256', 'compatibility')
        )
        if vstate ~= 'ready' or revision ~= ARGV[7] or checksum ~= ARGV[8] or compat ~= ARGV[9] then
            terminate(id, 'failed')
            return 0
        end
    end
    redis.call('SET', ns .. 'cache:' .. redis.call('HGET', j, 'digest'), ARGV[4], 'PX', ARGV[5])
    redis.call('HSET', j, 'object_key', ARGV[4])
    terminate(id, 'succeeded')
elseif op == 'fail' then
    if ARGV[4] == '1' and tonumber(redis.call('HGET', j, 'attempt')) < tonumber(ARGV[5]) then
        redis.call('HSET', j, 'state', 'queued', 'lease', 0)
        redis.call('HDEL', j, 'token', 'worker')
        redis.call('XCLAIM', stream, group, 'replicas', 0, redis.call('HGET', j, 'entry'), 'TIME', 1, 'JUSTID')
    else
        terminate(id, 'failed')
    end
end
return 1
